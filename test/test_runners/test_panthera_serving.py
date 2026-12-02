"""Panthera wire compatibility, RTC state spaces and full-checkpoint CUDA parity."""
import gc
import json
import threading
from pathlib import Path

import numpy as np
import pytest
import torch
import zmq

from deploy.panthera.config import PolicyEndpointConfig
from deploy.panthera.policy_client import PolicyClient
from deploy.tests.loopback import inproc_transport, tcp_available

if not torch.cuda.is_available():
    from scripts.infer_arm_progress import _ensure_namespace_package, _install_lightweight_fluxvla_imports
    _install_lightweight_fluxvla_imports()
    _ensure_namespace_package('fluxvla.engines.runners', Path(__file__).resolve().parents[2] / 'fluxvla/engines/runners')

from fluxvla.engines.runners.serving.zmq_server import create_server
from fluxvla.transforms.lingbot_robotwin import LingBotPantheraActions
from fluxvla.transforms.normalize import DenormalizeDeltaAction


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


@pytest.mark.parametrize('compress', [False, True])
@pytest.mark.parametrize('model', ['pi05', 'lingbot'])
def test_client_policy_server_cpu(tmp_path, model, compress):
    decoder = delta() if model == 'pi05' else lingbot(tmp_path)
    width = 32 if model == 'pi05' else 55
    images = []
    def dataset(obs):
        images.append(obs['cam_high'])
        state = np.full(32, -9., np.float32) if model == 'pi05' else decoder.normalize_state(obs['qpos'])
        return {'states': torch.tensor(state).bfloat16()[None]}

    server = create_server(ActionProbe(width), dataset=dataset, denormalize_action=decoder,
                           device='cpu', host='127.0.0.1', port=0,
                           metadata=dict(model=model, checkpoint_dir='/weights'))
    endpoint = server.socket.getsockopt_string(zmq.LAST_ENDPOINT)
    # External serving frameworks can wrap the entire handler in inference_mode.
    thread = threading.Thread(target=torch.inference_mode()(server.run))
    thread.start()
    client = PolicyClient(PolicyEndpointConfig(endpoint=endpoint, model=model,
                                               checkpoint='/weights', compress=compress))
    state = np.linspace(.11, .89, 7, dtype=np.float32)
    rng = np.random.default_rng(14)
    obs = dict(qpos=state, cam_high=rng.integers(0, 256, (32, 32, 3), np.uint8))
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
        assert np.array_equal(images[-1], obs['cam_high']) != compress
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
    pi05 = cfg.policy.model == 'PI05FlowMatching'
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
