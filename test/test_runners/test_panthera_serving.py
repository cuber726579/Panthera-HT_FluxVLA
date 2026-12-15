"""Panthera wire compatibility, RTC state spaces and full-checkpoint CUDA parity."""
from contextlib import ExitStack, closing
import gc
import io
import json
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
import subprocess
import sys
import threading
from unittest.mock import Mock

import msgpack
import numpy as np
import pytest
import torch
import zmq
from PIL import Image

from deploy.panthera.config import PolicyEndpointConfig
from deploy.panthera.policy_client import PolicyClient, _array
from deploy.tests.loopback import inproc_transport, tcp_available

if not torch.cuda.is_available():
    from scripts.infer_arm_progress import _ensure_namespace_package, _install_lightweight_fluxvla_imports
    _install_lightweight_fluxvla_imports()
    _ensure_namespace_package('fluxvla.engines.runners', Path(__file__).resolve().parents[2] / 'fluxvla/engines/runners')

with pytest.MonkeyPatch.context() as _imports:
    if os.environ.get('CUDA_VISIBLE_DEVICES') == '':
        # Eagle probes compute capability at import, even for CPU-only serving tests.
        _imports.setattr(torch.cuda, 'get_device_capability', lambda *args, **kwargs: (0, 0))
    from fluxvla.engines.runners.serving import serializers
    from fluxvla.engines.runners.serving.serializers import (
        MsgSerializer, ObsSerializer, ObsSerializerProto, clear_shm_cache, decode_raw_ndarray,
        decode_shm_ndarray, encode_raw_ndarray)
from fluxvla.engines.runners.serving.zmq_server import create_server
from fluxvla.transforms.lingbot_robotwin import LingBotPantheraActions
from fluxvla.transforms.normalize import DenormalizeDeltaAction
from fluxvla.transforms.transform_images import (
    ResizeImagesWithPad, SimpleNormalizeImages, _resize_chw_with_pad_pil)


@pytest.fixture(autouse=True)
def local_transport():
    if tcp_available():
        yield
    else:
        with inproc_transport(remap=True):
            yield


def delta(norm_type='quantile'):
    stats = {'q01': [-.7]*7, 'q99': [1.1]*7, 'mean': [.2]*7, 'std': [.8]*7}
    return DenormalizeDeltaAction([True]*6 + [False], norm_stats={'private': {'action': stats}},
                                  action_dim=7, norm_type=norm_type)


def lingbot(tmp_path):
    stats = {prefix + key: dict(mean=[.2]*width, std=[.8]*width)
             for prefix in ('observation.state.', 'action.')
             for key, width in [('arm.position', 6), ('effector.position', 1)]}
    path = tmp_path/'stats.json'
    path.write_text(json.dumps({'norm_stats': stats}))
    return LingBotPantheraActions(path)


@pytest.mark.parametrize('method', ['quantile', 'mean_std', 'lingbot'])
def test_decoder_round_trip_with_padding(tmp_path, method):
    decoder = lingbot(tmp_path) if method == 'lingbot' else delta(method)
    state = np.linspace(.11, .89, 7, dtype=np.float32)
    targets = np.tile(state, (8, 1)) + .235
    if method == 'lingbot':
        rounded = torch.tensor(decoder.normalize_state(state), dtype=torch.bfloat16).float()
        packed = decoder.normalize_actions(targets, rounded.numpy())
        actual = decoder(dict(action=packed.numpy(), model_state=rounded[None]))
        assert packed.shape == (1, 8, 55)
        assert not packed[..., 6:28].any() and not packed[..., 29:].any()
    else:
        packed = decoder.normalize_actions(targets, state, max_action_dim=32)
        actual = decoder(dict(action=packed.numpy(), state=state))
        assert packed.shape == (1, 8, 32) and not packed[..., 7:].any()
    np.testing.assert_allclose(actual, targets, atol=2e-6, rtol=0)


class ActionProbe(torch.nn.Module):
    """Expose input state, prefix, noise and gradient context through the wire."""
    def __init__(self, width):
        super().__init__()
        self.max_action_dim = width
        self.register_parameter('flow', torch.nn.Parameter(torch.ones(1)))
        self.register_parameter('backbone', torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16)))

    def predict_action(self, states, noise=None, prev_actions=None, prefix_len=0, rtc_config=None):
        if noise is None:
            noise = torch.randn(1, 8, self.max_action_dim)
        if prev_actions is None:
            return noise
        if rtc_config['use_vjp']:
            with torch.enable_grad():
                x = noise.detach().requires_grad_()
                scalar = states.flatten()[0]
                gradient, = torch.autograd.grad((x.square()*scalar).sum(), x)
            torch.testing.assert_close(gradient, 2*noise*scalar)
        assert prefix_len == 3 and prev_actions.shape == noise.shape
        return prev_actions


@pytest.mark.parametrize('serializer', [MsgSerializer, ObsSerializer])
def test_raw_ndarray_wire_and_legacy_compatibility(serializer):
    options = {'compress': False} if serializer is ObsSerializer else {}
    values = np.arange(60, dtype='>i2').reshape(3, 4, 5)
    arrays = dict(contiguous=values, strided=values.transpose(2, 0, 1)[::-2, :, ::2],
                  scalar=np.array(1.5, np.float32), empty=np.empty((2, 0, 3), np.uint8),
                  dates=np.arange(5).astype('datetime64[D]'), empty_records=np.empty(3, dtype='V0'),
                  records=np.zeros(3, dtype=[(('reading', 'x'), '>f4'), ('pair', 'i2', (2,))]))
    payload = serializer.to_bytes(arrays, **options)
    wire = msgpack.unpackb(payload, raw=False)
    decoded = serializer.from_bytes(payload)
    for key, expected in arrays.items():
        assert wire[key]['__raw_ndarray__'] is True
        assert wire[key]['dtype'] == expected.dtype.str and wire[key]['shape'] == list(expected.shape)
        assert wire[key]['data'] == expected.tobytes(order='C')
        actual = decoded[key]
        assert actual.dtype == expected.dtype and not actual.flags.writeable
        np.testing.assert_array_equal(actual, expected)

    legacy = io.BytesIO()
    np.save(legacy, values, allow_pickle=False)
    payload = msgpack.packb({'qpos': {'__ndarray__': True, 'data': legacy.getvalue()}}, use_bin_type=True)
    np.testing.assert_array_equal(serializer.from_bytes(payload)['qpos'], values)

    with pytest.raises(ValueError, match='Object'):
        serializer.to_bytes({'qpos': np.array([object()])}, **options)
    object_wire = dict(__raw_ndarray__=True, dtype='O', shape=[1], data=b'')
    with pytest.raises(ValueError, match='Object'):
        serializer.from_bytes(msgpack.packb({'qpos': object_wire}, use_bin_type=True))


@pytest.mark.parametrize('encode', [encode_raw_ndarray, _array], ids=['server', 'client'])
def test_raw_ndarray_buffer_views(encode):
    source = np.arange(12, dtype=np.float32).reshape(3, 4)
    descriptor = encode(source)
    assert isinstance(descriptor['data'], memoryview)
    assert np.shares_memory(source, decode_raw_ndarray(descriptor))
    wire = msgpack.unpackb(msgpack.packb(descriptor, use_bin_type=True), raw=False)
    assert np.shares_memory(decode_raw_ndarray(wire), np.frombuffer(wire['data'], np.uint8))
    with pytest.raises(ValueError, match='Object'):
        encode(np.empty(1, dtype=[('field', object)]))


def test_compressed_observation_and_protobuf_array_formats():
    obs = dict(cam_high=np.full((16, 16, 3), 42, np.uint8), qpos=np.arange(7, dtype=np.float32))
    payload = ObsSerializer.to_bytes(obs, compress=True)
    wire = msgpack.unpackb(payload, raw=False)
    assert wire['cam_high']['__jpeg__'] and wire['qpos']['__raw_ndarray__']
    decoded = ObsSerializer.from_bytes(payload)
    proto = ObsSerializerProto.obs_to_proto(obs, compress=False)
    for key, expected in obs.items():
        np.testing.assert_array_equal(decoded[key], expected)
        assert proto.arrays[key].startswith(b'\x93NUMPY')
        np.testing.assert_array_equal(np.load(io.BytesIO(proto.arrays[key]), allow_pickle=False), expected)


@pytest.mark.parametrize('field', [None, 'actions', 'action_raw', 'untagged_action_raw'])
def test_client_raw_action_replies(field):
    actions = np.arange(21, dtype=np.float32).reshape(3, 7)
    descriptor = encode_raw_ndarray(actions)
    if field == 'untagged_action_raw':
        descriptor.pop('__raw_ndarray__')
        field = 'action_raw'
    wire = {field: descriptor, 'infer_time': .01} if field else descriptor
    client = PolicyClient.__new__(PolicyClient)
    client.pending, client.socket, client.poller = 23, Mock(), Mock()
    client.poller.poll.return_value = [(client.socket, zmq.POLLIN)]
    client.socket.recv.return_value = msgpack.packb(wire, use_bin_type=True)
    reply = client.poll()
    assert client.pending is None and reply['request_id'] == 23
    if field:
        assert reply['infer_time'] == .01
    np.testing.assert_array_equal(reply['actions'], actions)


@pytest.mark.parametrize('compress,transport', [(False, 'tcp'), (True, 'tcp'), (True, 'ipc')])
@pytest.mark.parametrize('model', ['pi05', 'lingbot'])
def test_client_policy_server_cpu(tmp_path, monkeypatch, model, compress, transport):
    decoder = delta() if model == 'pi05' else lingbot(tmp_path)
    width = 32 if model == 'pi05' else 55
    received, wire = [], {}
    decode = ObsSerializer.from_bytes

    def inspect_obs_data(payload):
        if not wire:
            wire.update(msgpack.unpackb(payload, raw=False))
        return decode(payload)

    monkeypatch.setattr(ObsSerializer, 'from_bytes', staticmethod(inspect_obs_data))

    def dataset(obs):
        received.append(obs)
        state = np.full(32, -9., np.float32) if model == 'pi05' else decoder.normalize_state(obs['qpos'])
        return {'states': torch.tensor(state).bfloat16()[None]}

    host = '127.0.0.1' if transport == 'tcp' else f'ipc://{tmp_path}/policy'
    server = create_server(ActionProbe(width), dataset=dataset, denormalize_action=decoder,
                           device='cpu', host=host, port=0,
                           metadata=dict(model=model, checkpoint_dir='/weights'))
    endpoint = server.socket.getsockopt_string(zmq.LAST_ENDPOINT)
    # External serving frameworks can wrap the entire handler in inference_mode.
    thread = threading.Thread(target=torch.inference_mode()(server.run))
    thread.start()
    client = PolicyClient(PolicyEndpointConfig(endpoint=endpoint, model=model,
                                               checkpoint='/weights', compress=compress))
    state = np.linspace(.11, .89, 7, dtype=np.float32)
    rng = np.random.default_rng(14)
    image = rng.integers(0, 256, (160, 320, 3), np.uint8)
    obs = dict(qpos=state, cam_high=image[:, ::2], cam_left_wrist=image[::-1, 1::2])
    targets = np.tile(state, (8, 1)) + .235
    try:
        assert client.status['parameter_dtypes'] == ['bfloat16', 'float32']
        def predict(seed, rtc=None):
            client.submit(obs, rtc=rtc, seed=seed)
            return client._wait()
        first = predict(41)
        assert (first['rtc_method'], first['rtc_prefix_len']) == ('none', 0)
        np.testing.assert_array_equal(first['actions'], predict(41)['actions'])
        assert not np.array_equal(first['actions'], predict(42)['actions'])
        for key, value in obs.items():
            if compress and key.startswith('cam_'):
                assert wire[key]['__jpeg__'] and not np.array_equal(received[0][key], value)
            else:
                assert wire[key]['__raw_ndarray__'] and wire[key]['data'] == value.tobytes()
                assert received[0][key].dtype == value.dtype
                np.testing.assert_array_equal(received[0][key], value)
        obs['noise'] = rng.normal(size=(1, 8, width)).astype('float32')
        np.testing.assert_array_equal(predict(11)['actions'], predict(12)['actions'])
        for method in ('prefix', 'guidance'):
            rtc = dict(actions=targets, prefix_len=3, config=dict(method=method, use_vjp=method == 'guidance'))
            reply = predict(42, rtc)
            assert (reply['rtc_method'], reply['rtc_prefix_len']) == (method, 3)
            np.testing.assert_allclose(reply['actions'], targets, rtol=0, atol=2e-6)
    finally:
        client.close()
        server.close()
        thread.join()


def test_ipc_frame_ring_and_cancelled_reader(tmp_path, monkeypatch):
    wire, received = [], []
    reading, release = threading.Event(), threading.Event()
    unpack = MsgSerializer.from_bytes

    def inspect_request(raw):
        request = msgpack.unpackb(raw, raw=False)
        if request['endpoint'] == 'predict_action':
            data = request['data']
            wire.append((msgpack.unpackb(data['obs_data'], raw=False), data['rtc']))
        return unpack(raw)

    def dataset(obs):
        received.append(obs)
        if obs['qpos'][0] == 3:
            reading.set()
            if not release.wait(5):
                raise TimeoutError('Test did not release the cancelled reader')
        return dict(states=torch.zeros(1, 32))

    def observation(i, height=480, width=640):
        pixels = np.random.default_rng(i).integers(0, 256, (height, width * 2, 3), np.uint8)
        return dict(cam_high=pixels[:, ::2], cam_left_wrist=pixels[::-1, 1::2],
                    qpos=np.full(7, i, np.float32))

    monkeypatch.setattr(MsgSerializer, 'from_bytes', staticmethod(inspect_request))
    endpoint = f'ipc://{tmp_path}/frames'
    server = create_server(ActionProbe(32), dataset=dataset, device='cpu', host=endpoint,
                           metadata=dict(model='probe', checkpoint_dir='/weights'))
    thread = threading.Thread(target=server.run)
    thread.start()
    cfg = PolicyEndpointConfig(endpoint=endpoint, model='probe', checkpoint='/weights', compress=False)
    rtc = dict(actions=np.zeros((5, 7), np.float32), prefix_len=0, config=dict(method='none'))
    names = set()
    try:
        with closing(PolicyClient(cfg)) as client:
            assert client._shm is None
            for i in (1, 2):
                obs = observation(i)
                ident = client.submit(obs, rtc=rtc)
                assert client._wait()['request_id'] == ident
                fields, rtc_wire = wire[-1]
                name = fields['cam_high']['name']
                names.add(name)
                handle = serializers._shm_cache[name][0]
                slot_offset = ident % 2 * (handle.size // 2)
                for j, key in enumerate(('cam_high', 'cam_left_wrist')):
                    frame = obs[key]
                    assert fields[key] == dict(__shm_ndarray__=True, name=name, dtype=frame.dtype.str,
                                               shape=list(frame.shape), nbytes=frame.nbytes,
                                               offset=slot_offset + j * frame.nbytes)
                    view = received[-1][key]
                    assert not frame.flags.c_contiguous and not view.flags.writeable
                    assert np.shares_memory(view, np.frombuffer(handle.buf, np.uint8))
                    np.testing.assert_array_equal(view, frame)
                assert fields['qpos']['__raw_ndarray__'] and rtc_wire['actions']['__raw_ndarray__']
                np.testing.assert_array_equal(received[-1]['qpos'], obs['qpos'])
            assert len(names) == 1

            late, recovery = observation(3), observation(4)
            client.submit(late)
            assert reading.wait(5)
            with pytest.raises(RuntimeError, match='already pending'):
                client.submit(recovery)
            client.cancel_pending()
            ident = client.submit(recovery)
            # REP is still processing the old frame on its discarded REQ connection.
            np.testing.assert_array_equal(received[-1]['cam_high'], late['cam_high'])
            release.set()
            assert client._wait()['request_id'] == ident
            np.testing.assert_array_equal(received[-1]['cam_high'], recovery['cam_high'])
            assert [w['cam_high']['offset'] for w, _ in wire] == [0, handle.size // 2] * 2

            client.compress = True
            client.submit(dict(recovery, extra=recovery['cam_high']))
            client._wait()
            assert wire[-1][0]['cam_high']['__jpeg__'] and wire[-1][0]['extra']['__raw_ndarray__']
            client.compress = False

            larger = observation(5, 481, 641)
            larger.update(at_limit=np.zeros(65536, np.uint8), small=np.zeros(65535, np.uint8),
                          record=np.zeros(65536, dtype=[('field', 'u1')]))
            client.submit(larger)
            client._wait()
            fields = wire[-1][0]
            new_name = fields['cam_high']['name']
            names.add(new_name)
            assert new_name != name and not (Path('/dev/shm') / name).exists()
            assert fields['small']['__raw_ndarray__'] and fields['record']['__raw_ndarray__']
            for key in ('cam_high', 'cam_left_wrist', 'at_limit'):
                assert fields[key]['__shm_ndarray__'] and fields[key]['offset'] % 64 == 0
                np.testing.assert_array_equal(received[-1][key], larger[key])
            with pytest.raises(ValueError, match='exceeds'):
                decode_shm_ndarray(dict(fields['cam_high'], offset=client._shm.size))

            # Reopening a reused POSIX name must not invalidate a still-live old view.
            with closing(SharedMemory(name=name, create=True, size=1)) as replacement:
                try:
                    replacement.buf[0] = 193
                    descriptor = dict(name=name, dtype='u1', shape=[1], offset=0, nbytes=1)
                    assert decode_shm_ndarray(descriptor).item() == 193
                    np.testing.assert_array_equal(received[2]['cam_high'], late['cam_high'])
                finally:
                    replacement.unlink()
    finally:
        release.set()
        server.close()
        thread.join()
        clear_shm_cache()
    assert all(not (Path('/dev/shm') / name).exists() for name in names)
    np.testing.assert_array_equal(received[-1]['cam_high'], larger['cam_high'])


def test_repeated_cancellation_and_client_arena_finalizer(tmp_path, monkeypatch):
    endpoint = f'ipc://{tmp_path}/held'
    cfg = PolicyEndpointConfig(endpoint=endpoint, model='probe', checkpoint='/weights', compress=False)
    monkeypatch.setattr(PolicyClient, 'get_status', lambda *_: dict(
        status='ready', model=cfg.model, checkpoint_dir=cfg.checkpoint))
    # Hold the first REP indefinitely while the client cancels two consecutive REQs.
    with zmq.Context() as context, context.socket(zmq.REP) as peer:
        peer.rcvtimeo = 3000
        peer.bind(endpoint)
        client = PolicyClient(cfg)
        try:
            frame = np.full(65536, 1, np.uint8)
            client.submit(dict(frame=frame))
            raw = msgpack.unpackb(peer.recv(), raw=False)['data']['obs_data']
            descriptor = msgpack.unpackb(raw, raw=False)['frame']
            first = decode_shm_ndarray(descriptor)
            client.cancel_pending()
            client.submit(dict(frame=frame + 1))
            assert client._shm.name == descriptor['name']
            client.cancel_pending()
            client.submit(dict(frame=frame + 2))
            new_name = client._shm.name
            assert new_name != descriptor['name']
            np.testing.assert_array_equal(first, frame)
        finally:
            # Dispose of the socket independently to exercise GC of the arena owner.
            client.socket.close()
            client.context.term()
            del client
            gc.collect()
            clear_shm_cache()
    for name in (descriptor['name'], new_name):
        with pytest.raises(FileNotFoundError):
            SharedMemory(name=name, create=False)


@pytest.mark.parametrize('change,error', [
    (dict(dtype='O'), 'Object arrays cannot be received over the wire'),
    (dict(offset=-1), 'byte range'), (dict(nbytes=-1), 'byte range'),
    (dict(shape=[-1, -4]), 'shape'), (dict(nbytes=3), 'shape'),
])
def test_invalid_shm_descriptor(change, error):
    descriptor = dict(__shm_ndarray__=True, name='unused', dtype='<i2', shape=[2], offset=0, nbytes=4)
    with pytest.raises(ValueError, match=error):
        MsgSerializer.from_bytes(msgpack.packb(dict(descriptor, **change)))


def test_independent_reader_lru_and_resource_tracker():
    # An independent interpreter has its own tracker, as in a real serving deployment.
    # Its shutdown must leave all names available to the still-running producer.
    reader = """
import runpy, sys
module = runpy.run_path(sys.argv[1])
cache = module['_shm_cache']
def read(name):
    return module['decode_shm_ndarray'](dict(name=name, shape=[1], dtype='u1', offset=0, nbytes=1))
for i, name in enumerate(sys.argv[2:]):
    view = read(name)
    assert view.item() == i
    if i == 0:
        first, handle = view, cache[name][0]
assert len(cache) == 16 and sys.argv[2] not in cache and first.item() == 0
assert read(sys.argv[3]).item() == 1 and read(sys.argv[2]).item() == 0
assert sys.argv[3] in cache and sys.argv[4] not in cache
module['clear_shm_cache']()
assert not cache and first.item() == 0 and view.item() == 16
del first
assert handle.buf is None
assert read(sys.argv[2]).item() == 0  # Leave a mapping for atexit cleanup.
"""
    with ExitStack() as stack:
        names = []
        for i in range(17):
            owner = stack.enter_context(closing(SharedMemory(create=True, size=1)))
            stack.callback(owner.unlink)
            owner.buf[0] = i
            names.append(owner.name)
        result = subprocess.run([sys.executable, '-Walways', '-c', reader, serializers.__file__, *names],
                                capture_output=True, text=True, timeout=30)
        assert result.returncode == 0 and not result.stderr, result.stderr
        for name in names:
            with closing(SharedMemory(name=name)) as check:
                assert check.size == 1


def test_protobuf_predict_options_and_response():
    from fluxvla.engines.runners.serving.serializers import (
        FORMAT_PROTOBUF, decode_predict_request, decode_predict_response, encode_predict_request,
        encode_predict_response)
    rtc = dict(actions=np.ones((7, 7)), prefix_len=4, config=dict(method='guidance'))
    raw = encode_predict_request({'qpos': np.arange(7)}, '', fmt='protobuf', rtc=rtc, seed=0)
    _, obs, _, actual, seed = decode_predict_request(raw, include_options=True)
    assert seed == 0 and actual['prefix_len'] == 4
    np.testing.assert_array_equal(actual['actions'], rtc['actions'])
    np.testing.assert_array_equal(obs['qpos'], np.arange(7))
    raw = encode_predict_response(b'bytes', .1, FORMAT_PROTOBUF, rtc_method='guidance', rtc_prefix_len=4)
    assert decode_predict_response(raw, FORMAT_PROTOBUF)['rtc_prefix_len'] == 4


def test_distributed_worker_rtc_and_optional_seed(monkeypatch, tmp_path):
    from fluxvla.engines.runners.serving import distributed_server as distributed
    from fluxvla.engines.runners.serving import policy
    from fluxvla.engines.runners.serving.zmq_protocol import (
        decode_frame, decode_header, encode_frame, encode_header)

    class Echo:
        metadata = {'model': 'test'}
        def predict_action(self, obs, *, seed, stateless, unnorm_key, rtc=None):
            assert stateless and unnorm_key == 'private' and 'qpos' in obs
            chunk = np.zeros((3, 7)) + (seed or 0)
            if rtc:
                chunk += rtc['actions']
            return chunk, .01

    monkeypatch.setattr(policy, 'build_policy', lambda *args: Echo())
    front, back = (f'ipc://{tmp_path}/{name}' for name in ('front', 'back'))
    from types import SimpleNamespace
    writer = SimpleNamespace(process_event=lambda **kw: {'accepted': True})
    service = distributed.FluxVLAInferenceServer(front, back, deployment_id='test',
                                                 evaluation_report_writer=writer)
    server = threading.Thread(target=service.run, daemon=True)
    config_path = tmp_path/'model.py'
    config_path.write_text('themis = {}')
    worker = threading.Thread(target=distributed.run_model_worker,
                              args=(str(config_path), '', back, 'worker', 'node', 'test', 'cpu'), daemon=True)
    ctx = zmq.Context()
    client = ctx.socket(zmq.REQ)
    client.setsockopt(zmq.RCVTIMEO, 5000)
    client.connect(front)
    server.start()
    worker.start()
    try:
        for seed_key, seed, method in [('policy_seed', 17, 'prefix'), ('seed', 0, 'guidance'), (None, None, 'none')]:
            options = {seed_key: seed} if seed_key else {}
            if method != 'none':
                options['rtc'] = dict(actions=np.ones((3, 7)), prefix_len=2, config=dict(method=method))
            header = encode_header('predict_action', deployment_id='test', request_id=method,
                                   unnorm_key='private', **options)
            client.send_multipart([header, encode_frame({'qpos': np.zeros(7)})])
            h, payload = client.recv_multipart()
            result = decode_header(h)
            assert result['rtc_method'] == method and result['rtc_prefix_len'] == (2 if seed_key else 0)
            np.testing.assert_array_equal(decode_frame(payload)['actions'], (seed or 0) + int(bool(seed_key)))
    finally:
        # Wake the server and request shutdown on the socket-owning thread.
        client.send_multipart([encode_header('report_event', deployment_id='test', event_type='run_end',
                                             request_id='done', run_session_id='session', sequence=1),
                               encode_frame({})])
        client.recv_multipart()
        client.close(linger=0)
        ctx.term()
        server.join(3)
        worker.join(3)
    assert not server.is_alive() and not worker.is_alive()


@pytest.mark.parametrize('model_dtype', [None, torch.bfloat16])
def test_prepare_for_inference_lifecycle_and_timings(monkeypatch, model_dtype):
    from types import SimpleNamespace
    from fluxvla.engines.runners.serving import policy as serving

    now = 0.
    prepared_on, casts = [], []
    monkeypatch.setattr(serving, 'time', SimpleNamespace(perf_counter=lambda: now))
    img_masks = torch.tensor([[True]])
    mask_to = Mock(wraps=img_masks.to)
    monkeypatch.setattr(img_masks, 'to', mask_to)

    class PreparedProbe(ActionProbe):
        def to(self, *, dtype):  # A device argument would move the full module.
            casts.append(dtype)
            return super().to(dtype=dtype)

        def prepare_for_inference(self, device):
            assert not self.training and not any(p.requires_grad for p in self.parameters())
            prepared_on.append(device)
            self.to_empty(device='meta')

        def predict_action(self, states, _prompt_len, **kwargs):
            nonlocal now
            now += 3.
            assert type(_prompt_len) is int
            assert states.dtype == (model_dtype or torch.float32)
            return states + _prompt_len

    def dataset(obs):
        nonlocal now
        now += 1.
        return dict(states=torch.from_numpy(obs['qpos'])[None], img_masks=img_masks,
                    _prompt_len=obs['length'])

    class Decoder:
        rtc_state_space = 'raw'

        def normalize_actions(self, actions, state, *, max_action_dim):
            nonlocal now
            now += 2.
            return torch.from_numpy(actions[None])

        def __call__(self, item):
            nonlocal now
            now += 4.
            return item['action']

    model = PreparedProbe(7)
    model.unused = torch.nn.Parameter(torch.empty(1, dtype=torch.float64, device='meta'))
    policy = serving.InferencePolicy(model, dataset, Decoder(), '', 'cpu',
                                     torch.float32, model_dtype, {})
    assert policy.metadata['parameter_dtypes'] == ['bfloat16', 'float32']
    assert policy.last_timings == {}
    state = np.arange(7, dtype=np.float32)
    prefix = dict(actions=state[None], prefix_len=1, config=dict(method='prefix'))
    for length, rtc, placement_s in [(2, prefix, 2.), (5, None, 0.)]:
        actions, infer_s = policy.predict_action(dict(qpos=state, length=length), seed=7, rtc=rtc)
        np.testing.assert_array_equal(actions, state[None] + length)
        assert infer_s == placement_s + 3.
        assert policy.last_timings == dict(
            preprocess_s=1., h2d_and_rtc_s=placement_s, model_infer_s=3.,
            infer_s=infer_s, postprocess_s=4., total_s=1. + infer_s + 4.)
    assert prepared_on == [torch.device('cpu')]
    assert casts == ([] if model_dtype is None else [model_dtype])
    mask_to.assert_not_called()


def test_private_inference_dataset_output_device_and_prompt_len():
    from fluxvla.datasets.parquet_dataset import PrivateInferenceDataset

    mask = np.array([True, True, True, False, False])

    class MockTransform:
        def __call__(self, inputs):
            return dict(inputs, images=np.concatenate(inputs['images']),
                        lang_tokens=np.arange(mask.size), lang_masks=mask,
                        action_joint_mask=[True, False], image_grid_thw=torch.tensor([[1, 2, 2]]))

    dataset = PrivateInferenceDataset(
        norm_stats={'private': {}}, transforms=[dict(type=MockTransform)], model_path='.',
        inject_model_path=False, output_device='cpu', img_keys=['head', 'wrist'],
        embodiment_id=3, extra_tensor_keys=['action_joint_mask'])
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    batch = dataset(dict(head=image, wrist=image, qpos=np.arange(7)))
    tensor_keys = {'images', 'img_masks', 'lang_tokens', 'lang_masks', 'states',
                   'embodiment_ids', 'action_joint_mask', 'image_grid_thw'}
    assert batch.keys() == tensor_keys | {'_prompt_len'}
    assert all(batch[key].device == torch.device('cpu') for key in tensor_keys)
    assert type(batch['_prompt_len']) is int and batch['_prompt_len'] == int(mask.sum())
    torch.testing.assert_close(batch['lang_masks'], torch.from_numpy(mask)[None])
    torch.testing.assert_close(batch['img_masks'], torch.tensor([[True, True]]))
    torch.testing.assert_close(batch['embodiment_ids'], torch.tensor([3], dtype=torch.int32))
    torch.testing.assert_close(batch['states'], torch.arange(7, dtype=torch.float32)[None])
    assert batch['images'].shape == (1, 6, 4, 6)
    assert batch['action_joint_mask'].shape == (1, 2)
    assert batch['image_grid_thw'].shape == (1, 1, 3)
    obs = dict(head=image, wrist=image, qpos=np.arange(7))
    dataset.output_device = 'meta'
    assert dataset(obs)['img_masks'].device.type == 'meta'
    dataset.output_device = torch.device('cpu')
    assert dataset(obs)['img_masks'] is batch['img_masks']


def test_pil_padded_resize_and_uint8_normalization_are_bit_exact():
    rng = np.random.default_rng(23)
    frames = [rng.integers(0, 256, (480, 640, 3), np.uint8),
              rng.integers(0, 256, (317, 131, 3), np.uint8)[::-1],
              np.resize(np.arange(256, dtype=np.uint8), (224, 224, 3))]
    images = [frame.transpose(2, 0, 1) for frame in frames]
    expected_views = []
    for frame, image in zip(frames, images):
        height, width = frame.shape[:2]
        ratio = max(height / 224, width / 224)
        size = (int(width / ratio), int(height / ratio))
        resized = Image.fromarray(frame).resize(size, Image.Resampling.BILINEAR)
        canvas = Image.new('RGB', (224, 224), 0)
        canvas.paste(resized, ((224 - size[0]) // 2, (224 - size[1]) // 2))
        expected = np.asarray(canvas).transpose(2, 0, 1)
        np.testing.assert_array_equal(_resize_chw_with_pad_pil(image, 224, 224), expected)
        expected_views.append(expected)

    stacked = np.concatenate(expected_views)
    actual = ResizeImagesWithPad(224, 224, backend='pil')(dict(images=images))['images']
    assert actual.dtype == np.uint8 and actual.flags.c_contiguous
    np.testing.assert_array_equal(actual, stacked)
    reference = (stacked.astype(np.float32) / 255.0) * 2.0 - 1.0
    normalized = SimpleNormalizeImages()(dict(images=actual))['images']
    assert normalized.dtype == np.float32
    np.testing.assert_array_equal(normalized.view(np.uint32), reference.view(np.uint32))

    leading = actual.reshape(1, len(images), 3, 224, 224)
    preserved = SimpleNormalizeImages(preserve_leading_dims=True)(dict(images=leading))['images']
    assert preserved.dtype == np.float64
    np.testing.assert_array_equal(preserved, (leading / 255.0) * 2.0 - 1.0)


def test_private_inference_uint8_upload_with_cpu_transport(monkeypatch):
    """Exercise the staging and lookup with CPU storage standing in for CUDA DMA."""
    from fluxvla.datasets import parquet_dataset

    class StackViews:
        def __call__(self, inputs):
            return dict(inputs, images=np.stack(inputs['images']), lang_tokens=[1], lang_masks=[True])

    dataset = parquet_dataset.PrivateInferenceDataset(
        norm_stats={'private': {}}, transforms=[dict(type=StackViews), dict(type=SimpleNormalizeImages)],
        model_path='.', inject_model_path=False, output_device='cpu', img_keys=['head', 'wrist'])
    frame = np.resize(np.arange(256, dtype=np.uint8), (224, 224, 3))
    obs = dict(head=frame, wrist=frame[::-1], qpos=np.arange(7, dtype=np.float32))
    cpu = dataset(obs)['images']
    dataset.output_device = 'cuda:1'
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    torch.testing.assert_close(dataset(obs)['images'], cpu, rtol=0, atol=0)

    stream = Mock(device=torch.device('cpu'))
    event = Mock()
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: True)
    current_stream = Mock(return_value=stream)
    monkeypatch.setattr(torch.cuda, 'current_stream', current_stream)
    monkeypatch.setattr(torch.cuda, 'Event', lambda: event)
    batched_tensor = parquet_dataset._batched_device_tensor
    monkeypatch.setattr(parquet_dataset, '_batched_device_tensor',
                        lambda value, device, dtype=None: batched_tensor(value, 'cpu', dtype))
    empty = torch.empty
    buffers, uploads = [], []

    def allocate(shape, *, dtype, device, pin_memory):
        assert pin_memory and dtype == torch.uint8 and device == 'cpu'
        host = empty(shape, dtype=dtype, device=device)
        buffers.append(host)

        def upload(*, device, non_blocking):
            assert non_blocking and device == stream.device
            uploads.append(host.clone())
            return uploads[-1]

        monkeypatch.setattr(host, 'to', upload)
        return host

    monkeypatch.setattr(torch, 'empty', allocate)
    # At the reuse fence, the old frame must still be in the staging buffer.
    event.synchronize.side_effect = lambda: torch.testing.assert_close(buffers[-1], uploads[-1])
    for image in (frame, frame[:, ::-1]):
        obs['head'] = image
        actual = dataset(obs)['images']
        stacked = np.concatenate([obs[key].transpose(2, 0, 1) for key in dataset.img_keys])
        expected = (stacked.astype(np.float32) / 255.0) * 2.0 - 1.0
        np.testing.assert_array_equal(actual.numpy().view(np.uint32), expected[None].view(np.uint32))
        assert uploads[-1].nbytes == 301056 and actual.nbytes == 4 * uploads[-1].nbytes
    current_stream.assert_called_with(torch.device('cuda:1'))
    assert len(buffers) == 1 and len(uploads) == 2 and event.record.call_count == 2
    event.synchronize.assert_called_once_with()

    small_obs = dict(obs, head=obs['head'][:3, :5], wrist=obs['wrist'][:3, :5])
    small = dataset(small_obs)['images']
    torch.testing.assert_close(small, actual[:, :, :3, :5], rtol=0, atol=0)
    assert len(buffers) == 2 and uploads[-1].nbytes == 6 * 3 * 5

    # Non-uint8 inputs and an uninitialized CUDA runtime use the ordinary transform.
    float_obs = dict(obs, head=obs['head'].astype(np.float32), wrist=obs['wrist'].astype(np.float32))
    torch.testing.assert_close(dataset(float_obs)['images'], actual, rtol=0, atol=0)
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: False)
    torch.testing.assert_close(dataset(obs)['images'], actual, rtol=0, atol=0)
    assert len(uploads) == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('shape', [(480, 640), (317, 131), (96, 128), (224, 224),
                                   (11, 223), (223, 11), (113, 224)])
def test_gpu_pil_resize_pad_normalize_is_bit_exact(shape):
    from fluxvla.transforms.transform_images import gpu_pil_resize_pad_normalize

    rng = np.random.default_rng(73)
    raw = rng.integers(0, 256, (2, *shape, 3), dtype=np.uint8)
    data = ResizeImagesWithPad(224, 224, backend='pil')(
        dict(images=[f.transpose(2, 0, 1) for f in raw]))
    expected_u8 = data['images'].copy()
    expected = SimpleNormalizeImages()(data)['images'][None]
    raw = torch.from_numpy(raw).to('cuda:0')
    workspace = {}
    out = gpu_pil_resize_pad_normalize(raw, 224, 224, workspace=workspace).cpu().numpy()
    actual_u8 = np.rint((out[0] + 1) * 127.5).astype(np.int16)
    assert np.abs(actual_u8 - expected_u8).max() == 0
    assert np.array_equal(out.view(np.uint32), expected.view(np.uint32))
    nhwc = gpu_pil_resize_pad_normalize(raw, 224, 224, out_format='nhwc_bf16', workspace=workspace)
    expected_bf16 = torch.from_numpy(expected).reshape(2, 3, 224, 224).permute(0, 2, 3, 1).bfloat16()
    assert nhwc.is_contiguous() and nhwc.dtype == torch.bfloat16
    assert torch.equal(nhwc.cpu(), expected_bf16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_private_dataset_pil_fast_layouts_and_fallback(monkeypatch):
    from fluxvla import engines
    from fluxvla.datasets.parquet_dataset import PrivateInferenceDataset

    monkeypatch.setattr(engines, 'build_tokenizer_from_cfg', lambda cfg: lambda *a, **kw: {'input_ids': [1, 7]})
    dataset = PrivateInferenceDataset(
        norm_stats={'private': {}}, model_path='.', img_keys=['head', 'wrist'], output_device='cpu',
        inject_model_path=False, transforms=[dict(type='PreparePromptWithState'),
            dict(type='ProcessPrompts', tokenizer={}), dict(type='ResizeImagesWithPad', backend='pil', height=224,
                                                          width=224), dict(type='SimpleNormalizeImages')])
    frame = np.random.default_rng(19).integers(0, 256, (480, 640, 3), np.uint8)
    obs = dict(qpos=np.zeros(7, np.float32), head=frame[:, ::-1], wrist=frame[::-1])
    expected = dataset(obs)
    torch.cuda.init()
    dataset.output_device = 'cuda:0'
    fast = dataset(obs)
    assert fast.keys() == expected.keys()
    for k in fast:
        if torch.is_tensor(fast[k]):
            assert torch.equal(fast[k].cpu(), expected[k])
        else:
            assert fast[k] == expected[k]
    # Two outstanding streams and a subsequent upload must preserve earlier batch results.
    streams = [torch.cuda.Stream(device=0) for _ in range(2)]
    reverse = dict(obs, head=obs['wrist'], wrist=obs['head'])
    with torch.cuda.stream(streams[0]):
        first = dataset(obs)['images']
    with torch.cuda.stream(streams[1]):
        second = dataset(reverse)['images']
    with torch.cuda.stream(streams[0]):
        third = dataset(reverse)['images']
    for stream in streams:
        stream.synchronize()
    swapped_views = expected['images'].reshape(2, 3, 224, 224).flip((0,)).reshape_as(first)
    assert torch.equal(first.cpu(), expected['images'])
    assert torch.equal(second.cpu(), swapped_views) and torch.equal(third.cpu(), swapped_views)
    dataset._prefer_nhwc_bf16 = True
    batch = dataset(obs)
    assert batch.keys() == (expected.keys() - {'images'} | {'_images_nhwc_bf16'})
    target = expected['images'].unflatten(1, (-1, 3))[0].permute(0, 2, 3, 1).bfloat16()
    assert torch.equal(batch['_images_nhwc_bf16'].cpu(), target)
    # Mixed view geometries and earlier image transforms use the existing PIL path.
    mixed = dataset(dict(obs, wrist=frame[:317, :131]))
    assert mixed.keys() == expected.keys() and mixed['images'].dtype == torch.float32

    class ImageTransform:
        def __call__(self, inputs):
            inputs['images'].reverse()
            return inputs

    dataset.transforms.insert(0, ImageTransform())
    swapped = dataset(obs)
    original = expected['images'].reshape(2, 3, 224, 224)
    assert torch.equal(swapped['images'].cpu().reshape_as(original), original.flip((0,)))


def test_policy_decode_cache_uses_current_raw_state_noise_and_wire_reset():
    from fluxvla.engines.runners.serving.policy import InferencePolicy
    from fluxvla.engines.runners.serving.zmq_server import create_policy_server

    class PI05FlowMatchingRTCInference(ActionProbe):
        def reset_inference_cache(self):
            self._cached_prefill_bucket = None

        def predict_action(self, states=None, noise=None, prev_actions=None, reuse_vision=False,
                           reuse_prefill=False, reset_history=False, **kwargs):
            self.seen.append((states is not None, reuse_vision, reuse_prefill, reset_history))
            self._cached_prefill_bucket = 48
            return noise if prev_actions is None else prev_actions

    probe = PI05FlowMatchingRTCInference(32)
    probe.seen = []
    probe.reset_inference_cache()
    ds = Mock(side_effect=lambda obs: {'states': torch.full((1, 32), -123.)})
    ds._prefer_nhwc_bf16 = False
    decoder = delta()
    metadata = dict(model=type(probe).__name__, checkpoint_dir='/weights')
    policy = InferencePolicy(probe, ds, decoder, '', 'cpu', None, None, metadata)
    assert ds._prefer_nhwc_bf16
    server = create_policy_server(policy, '127.0.0.1', 0)
    config = PolicyEndpointConfig(endpoint=server.socket.getsockopt_string(zmq.LAST_ENDPOINT),
                                  model=metadata['model'], checkpoint='/weights', compress=False)
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        with closing(PolicyClient(config)) as client:
            obs = dict(qpos=np.zeros(7, np.float32), noise=np.zeros((1, 8, 32), np.float32))
            client.submit(obs, reuse_vision=True)
            client._wait()
            obs.update(qpos=np.arange(7, dtype=np.float32) / 7, noise=obs['noise'] + .3)
            client.submit(obs, rtc=dict(prefix_len=0, config=dict(method='none', reuse_prefill=True)))
            actual = client._wait()['actions']
            expected = decoder(dict(action=obs['noise'], state=obs['qpos']))
            np.testing.assert_array_equal(actual, expected)
            targets = np.tile(obs['qpos'], (8, 1)) + .04
            client.submit(obs, reuse_prefill=True, rtc=dict(actions=targets, prefix_len=3, config=dict(method='prefix')))
            np.testing.assert_allclose(client._wait()['actions'], targets, atol=2e-6, rtol=0)
            ds.assert_called_once()
            client._send('reset', {}, 2)
            assert client._wait()['status'] == 'ok' and probe._cached_prefill_bucket is None
            client.submit(obs, rtc=dict(config=dict(method='none', reuse_prefill=True)))
            client._wait()
            policy.predict_action(obs, stateless=True, reuse_prefill=True)
            assert ds.call_count == 3
            assert probe.seen == [(True, True, False, False), (False, False, True, False),
                                  (False, False, True, False), (True, False, True, False),
                                  (True, False, True, True)]
    finally:
        server.close()
        thread.join()


@pytest.mark.parametrize('prepared,param_dtype,device,load_device,output_device', [
    (False, 'checkpoint', 'cuda:1', 'cuda:1', None),
    (True, 'checkpoint', 'cuda:1', 'cpu', None),
    (True, 'fp32', 'cuda:1', 'cpu', 'cpu'),
    (False, 'fp32', 'cuda:1', 'cpu', None),
    (False, 'checkpoint', 'cpu', 'cpu', None),
])
def test_single_safetensors_load_device(monkeypatch, tmp_path, prepared, param_dtype,
                                        device, load_device, output_device):
    from mmengine import Config
    from fluxvla import engines
    from fluxvla.engines.runners.serving import policy as serving

    ckpt = tmp_path / 'model.safetensors'
    ckpt.touch()
    dataset = dict(type='PrivateInferenceDataset')
    if output_device is not None:
        dataset['output_device'] = output_device
    cfg = Config(dict(inference=dict(dataset=dataset, param_dtype=param_dtype)), filename=__file__)
    model = torch.nn.Linear(1, 1, bias=False)
    if prepared:
        model.prepare_for_inference = lambda device: None
    weight = torch.ones_like(model.weight)
    loader = Mock(return_value={'weight': weight})
    # Exercise the loader's device choice with CPU storage for every case.
    monkeypatch.setattr(serving, 'load_file', loader)
    monkeypatch.setattr(torch.cuda, 'set_device', lambda device: None)
    monkeypatch.setattr(model, 'to', lambda **kwargs: model)
    monkeypatch.setattr(engines, 'build_vla_from_cfg', lambda cfg: model)
    monkeypatch.setattr(engines, 'build_dataset_from_cfg', lambda cfg: cfg)
    policy = serving.build_policy(cfg, ckpt, device)
    loader.assert_called_once_with(str(ckpt), device=load_device)
    assigned = model.weight.data_ptr() == weight.data_ptr()
    assert assigned == (prepared or param_dtype == 'checkpoint')
    assert policy.dataset['output_device'] == (output_device or device)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Checkpoint parity on device requires CUDA')
@pytest.mark.parametrize('profile', ['openpi_panthera_15000_async.yaml', 'lingbot_v2_panthera_lora15k_local.yaml'])
def test_full_checkpoint_fixed_seed_parity(profile, monkeypatch):
    """Keep the pre-migration prediction recipe as a reference for GPU acceptance."""
    from pathlib import Path
    from mmengine import Config
    from deploy.panthera.config import DEFAULT_CONFIG, DeployConfig
    from fluxvla.engines.runners.serving.policy import build_policy

    cfg = DeployConfig.load(DEFAULT_CONFIG.parent / profile)
    if not Path(cfg.policy.checkpoint).exists():
        pytest.skip('Local Panthera checkpoint unavailable')
    for name, value in [('PANTHERA_NORM_STATS', cfg.policy.statistics), ('QWEN3VL_PATH', cfg.policy.tokenizer_root)]:
        if value:
            monkeypatch.setenv(name, value)
    pi05 = cfg.policy.model in (
        'PI05FlowMatching', 'PI05FlowMatchingInference', 'PI05FlowMatchingRTCInference')
    model_cfg = Config.fromfile(cfg.policy.model_config)
    if not pi05:
        model_cfg.inference_model.moe_backend = cfg.policy.moe_backend
    policy = build_policy(model_cfg, cfg.policy.checkpoint, 'cuda:0', 'inference', cfg.policy.param_dtype)
    try:
        _compare_checkpoint_predictions(policy, cfg, pi05)
    except Exception as exc:
        # pytest retains failed tracebacks across cases. Release the finished
        # reference/server frames (including their model and CUDA tensors).
        tb = exc.__traceback__.tb_next  # Skip this still-executing test frame.
        while tb is not None:
            tb.tb_frame.clear()
            tb = tb.tb_next
        raise
    finally:
        del policy
        gc.collect()
        torch.cuda.empty_cache()


def _compare_checkpoint_predictions(policy, cfg, pi05):
    from fluxvla.engines.runners.serving.zmq_server import create_policy_server

    rng = np.random.default_rng(17)
    obs = {key: rng.integers(0, 256, (480, 640, 3), dtype=np.uint8) for key in ('cam_high', 'cam_left_wrist')}
    state = np.linspace(.12, .71, 7, dtype=np.float32)
    obs.update(qpos=state, task_description=cfg.session.instruction)
    previous = np.tile(state, (9, 1)) + np.float32(.03)
    server = create_policy_server(policy, '127.0.0.1', 0)
    cfg.policy.endpoint = server.socket.getsockopt_string(zmq.LAST_ENDPOINT)
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        client = PolicyClient(cfg.policy)
        try:
            for method, vjp in [('none', False), ('prefix', False), ('guidance', False), ('guidance', True)]:
                batch = policy.dataset(obs)
                for key, tensor in batch.items():
                    if isinstance(tensor, torch.Tensor):
                        dtype = torch.bfloat16 if not pi05 and tensor.is_floating_point() else tensor.dtype
                        batch[key] = tensor.to(device='cuda:0', dtype=dtype)
                rtc = None
                if method != 'none':
                    controls = dict(method=method, use_vjp=vjp, decay_end=9, max_guidance_weight=5.)
                    rtc = dict(actions=previous, prefix_len=3, config=controls)
                    if pi05:
                        relative = previous - np.where(policy.denormalize_action.delta_action_mask, state, 0)
                        normalized = policy.dataset.transforms[0](dict(states=state.copy(), actions=relative,
                                                                      stats=policy.dataset.norm_stats['private']))
                        prev = torch.tensor(np.pad(normalized['actions'], ((0, 0), (0, 25)))[None])
                    else:
                        prev = policy.denormalize_action.normalize_actions(previous, batch['states'][0].float().cpu().numpy())
                    batch.update(prev_actions=prev.to('cuda:0'), rtc_config=controls, prefix_len=3)
                torch.manual_seed(7)
                torch.cuda.manual_seed_all(7)
                with torch.inference_mode(not vjp), torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    raw = policy.vla.predict_action(**batch)
                reference = policy.denormalize_action(dict(action=raw.float().cpu().numpy(),
                                                           model_state=batch['states'], state=state))
                client.submit(obs, rtc=rtc, seed=7)
                # Fused CUDA SDPA backward can vary between BF16 runs for PI0.5 VJP.
                tolerance = 5e-3 if pi05 and vjp else 1e-5
                max_error = np.max(np.abs(reference - client._wait()['actions']))
                assert max_error < tolerance, (cfg.policy.model, method, vjp, max_error, tolerance)
        finally:
            client.close()
    finally:
        server.close()
        thread.join()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Requires CUDA')
# The CPU suite excludes this checkpoint with -k 'not openpi_15000'.
@pytest.mark.parametrize('seed', [pytest.param(7, id='openpi_15000')])
def test_openpi_panthera_15000_rtc_kernel_parity_and_vram(seed, record_property):
    from mmengine import Config
    from deploy.panthera.config import ROOT
    from fluxvla.engines.runners.serving.policy import build_policy

    ckpt = ROOT / 'checkpoints/openpi_panthera_15000/model.safetensors'
    eager_cfg_path = ROOT / 'configs/pi05/pi05_paligemma_panthera_inference.py'
    kernel_cfg_path = ROOT / 'configs/pi05/pi05_paligemma_panthera_rtc_kernel_inference.py'
    stats = ROOT / 'checkpoints/dataset_statistics.json'
    for path in (ckpt, eager_cfg_path, kernel_cfg_path, stats):
        if not path.is_file():
            pytest.skip(f'Missing Panthera acceptance asset {path}')

    def build(cfg_path):
        cfg = Config.fromfile(cfg_path)
        dataset = cfg.inference.dataset
        dataset.norm_stats = str(stats)
        dataset.model_path = str(ckpt.parent)
        for transform in dataset.transforms:
            if transform['type'] == 'ProcessPrompts':
                transform['model_path'] = str(ckpt.parent)
        return build_policy(cfg, ckpt, 'cuda:0', dataset_key='inference', dtype_name='checkpoint')

    rng = np.random.default_rng(seed)
    state = np.array([.1, 1.5, 1.3, -.4, 0., .05, .5], dtype=np.float32)
    obs = {key: rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
           for key in ('cam_high', 'cam_left_wrist')}
    obs.update(qpos=state, task_description='pick up the pill bottle')
    previous = state + rng.uniform(-.08, .08, size=(50, 7)).astype(np.float32)
    prefix = dict(actions=previous, prefix_len=4, config=dict(method='prefix'))
    modes = dict(none=None, prefix=prefix)

    policy = build(eager_cfg_path)
    try:
        assert policy.metadata['model'] == 'PI05FlowMatching'
        references = {mode: policy.predict_action(obs, seed=seed, rtc=rtc)[0]
                      for mode, rtc in modes.items()}
    finally:
        del policy
        gc.collect()
        torch.cuda.empty_cache()

    torch.cuda.reset_peak_memory_stats()
    kernel_policy = build(kernel_cfg_path)
    try:
        assert kernel_policy.metadata['model'] == 'PI05FlowMatchingRTCInference'
        for rtc in modes.values():
            kernel_policy.predict_action(obs, seed=seed, rtc=rtc)
        outputs = {}
        for mode, rtc in modes.items():
            outputs[mode], infer_s = kernel_policy.predict_action(obs, seed=seed, rtc=rtc)
            record_property(f'{mode}_infer_s', infer_s)
            record_property(f'{mode}_model_infer_s', kernel_policy.last_timings['model_infer_s'])
            record_property(f'{mode}_total_s', kernel_policy.last_timings['total_s'])
        peak_bytes = torch.cuda.max_memory_allocated()
    finally:
        del kernel_policy
        gc.collect()
        torch.cuda.empty_cache()

    record_property('peak_allocated_bytes', peak_bytes)
    assert peak_bytes < 10.5 * (1024 ** 3), f'Peak GPU allocation {peak_bytes / 1024 ** 3:.3f} GiB'
    for mode, actions in outputs.items():
        reference = references[mode]
        assert actions.shape == reference.shape == (50, 7)
        assert np.isfinite(actions).all() and np.isfinite(reference).all()
        if mode == 'prefix':
            np.testing.assert_allclose(actions[:4], previous[:4], atol=1e-2, rtol=0)
            np.testing.assert_allclose(reference[:4], previous[:4], atol=1e-2, rtol=0)
        norm_product = np.linalg.norm(actions) * np.linalg.norm(reference)
        cosine = np.dot(actions.ravel(), reference.ravel()) / norm_product
        mae = np.mean(np.abs(actions - reference))
        assert cosine > .995, f'{mode} cosine similarity {cosine:.6f}'
        assert mae < .03, f'{mode} mean absolute error {mae:.6f}'


@pytest.mark.parametrize(('flag', 'env', 'expected'), [
    (False, '', ['first']),
    (True, '', ['first', 'next']),
    (False, '1', ['first', 'next']),
])
def test_runner_piped_episodes(monkeypatch, tmp_path, flag, env, expected):
    from deploy.panthera import policy_client, recorder, robot, runner
    from deploy.panthera.config import DEFAULT_CONFIG, DeployConfig

    cfg = DeployConfig._read(DEFAULT_CONFIG, [], {})
    cfg.recorder.log_root = str(tmp_path)
    cfg.session.instruction = 'first'
    monkeypatch.setattr(DeployConfig, 'load', lambda *_: cfg)
    monkeypatch.setattr(sys, 'stdin', io.StringIO('next\nq\n'))
    monkeypatch.setattr(sys, 'argv', ['runner', 'dry-run'] + (['--interactive'] if flag else []))
    monkeypatch.setenv('FLUXVLA_INTERACTIVE', env)
    client = Mock(action_horizon=cfg.trajectory.horizon)
    client.warmup.return_value = []
    arm = Mock()
    arm.drain_events.return_value = []
    monkeypatch.setattr(policy_client, 'PolicyClient', lambda *_: client)
    monkeypatch.setattr(robot, 'RobotProcess', lambda *a, **kw: arm)
    monkeypatch.setattr(recorder, 'Recorder', lambda *_: Mock())
    monkeypatch.setattr(runner, 'Cameras', lambda *_: Mock())
    instructions = []
    monkeypatch.setattr(runner, 'run_episode', lambda config, *_: instructions.append(config.session.instruction))
    runner.main()
    assert instructions == expected


@pytest.mark.parametrize("mode", ["dry-run", "dagger"])
def test_runner_cockpit_socket_episodes(monkeypatch, tmp_path, mode):
    """Drive the runner CLI through a real Unix socket, simulated servo and RGB cameras."""
    import base64
    import socket
    from deploy.panthera import runner
    from deploy.panthera.config import DeployConfig
    from deploy.tests.test_session import Loopback

    dual_options = ['dagger.enabled=true', 'dagger.leader_simulated=true', 'dagger.trigger_backend=none'] if mode == 'dagger' else []
    cfg = DeployConfig.load(overrides=[*dual_options,
        'robot.simulated=true', 'cameras.simulated=true', 'robot.open_gripper_on_start=false',
        'session.max_steps=5', 'cameras.camera_width=64', 'cameras.camera_height=48',
        'trajectory.inference_mode=sync', 'trajectory.rtc_method=none', 'trajectory.prefill_interval=1',
        'trajectory.execute_steps=2', 'recorder.save_observations=false', f'recorder.log_root={tmp_path}'])
    # A short Unix path works even when pytest uses a long temporary directory name.
    import tempfile
    with tempfile.TemporaryDirectory(prefix='fx-test-') as sockdir, closing(Loopback(cfg, on_predict=lambda _: None)), \
            socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        path = str(Path(sockdir) / 'ctrl.sock')
        server.bind(path)
        server.listen()
        server.settimeout(20)
        monkeypatch.setattr(DeployConfig, 'load', lambda *_: cfg)
        monkeypatch.setattr(sys, 'argv', ['runner', mode, '--control-socket', path])
        failures = []

        def station():
            try:
                with server.accept()[0] as peer, peer.makefile('rb') as stream:
                    peer.settimeout(10)

                    def wait(kind, predicate=lambda _: True, **fields):
                        import time
                        deadline = time.monotonic() + 12
                        while time.monotonic() < deadline:
                            line = stream.readline()
                            assert line, 'runner disconnected'
                            msg = json.loads(line)
                            if msg['type'] == kind and all(msg[k] == v for k, v in fields.items()) and predicate(msg):
                                return msg
                        pytest.fail(f'Timeout waiting for {kind} {fields}')

                    def send(command, sequence, **kwargs):
                        peer.sendall((json.dumps(dict(command=command, sequence=sequence, **kwargs)) + '\n').encode())

                    wait('phase', phase='standby', episodeIndex=0)
                    preview = wait('preview', cursor=0, phase='standby')
                    assert len(preview['qpos']) == len(preview['target']) == len(preview['joints']) == 7
                    assert 'joint1.pos' in preview['joints'] and 'gripper.pos' in preview['joints']
                    for role in ('head', 'wrist'):
                        Image.open(io.BytesIO(base64.b64decode(preview['cameras'][role]))).verify()
                    for index, command, park in [(1, 'end_episode', 'home'), (2, 'emergency_hold', 'hold')]:
                        task = f'任务 {index}'
                        send('update_task', index * 3, task=task)
                        wait('control_ack', sequence=index * 3, ok=True, task=task)
                        send('start_episode', index * 3 + 1, maxSteps=300)
                        wait('phase', phase='running', episodeIndex=index)
                        msg = wait('preview', phase='running', predicate=lambda m: m['step'] > 5 and m['latencyMs'] is not None)
                        assert msg['latencyMs'] is not None
                        send(command, index * 3 + 2)
                        summary = wait('episode_finished', episodeIndex=index, parked=park, task=task)
                        assert summary['emergency'] == (index == 2) and summary['steps'] > 5
                        assert Path(summary['directory']).is_dir()
                        wait('control_ack', sequence=index * 3 + 2, ok=True)
                        wait('phase', phase='standby', episodeIndex=index)
                    # Natural completion respects a smaller per-episode cap, including in the child.
                    send('start_episode', 9, maxSteps=8)
                    wait('phase', phase='homing')
                    send('emergency_hold', 10)
                    summary = wait('episode_finished', episodeIndex=3, emergency=True, parked='hold')
                    assert summary['steps'] == 8
                    wait('phase', phase='standby', episodeIndex=3)
                    send('stop_session', 11)
                    wait('control_ack', sequence=11, ok=True)
            except BaseException as exc:
                failures.append(exc)

        thread = threading.Thread(target=station, daemon=True)
        thread.start()
        runner.main()
        thread.join(15)
        assert not thread.is_alive()
        if failures:
            raise failures[0]
