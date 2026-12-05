"""Round 3 controls for the Panthera PI0.5 benchmark. GPU imports stay in workers."""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from unittest.mock import patch

import numpy as np

from scripts import benchmark_panthera_pi05 as bench

SWEEP_BACKENDS = ('cublas', 'fp8', 'mxfp8', 'nvfp4')
BLACKWELL = ('mxfp8', 'nvfp4')
MODES = {'full': {}, 'reuse_vision': {'reuse_vision': True}, 'decode_only': {'reuse_prefill': True}}
STAGE3 = bench.ROOT / 'work_dirs/round3_logs/stage3_ablation.json'


class WireTrace(ExitStack):
    """Inspect one untimed request, count actual message bodies, and timestamp packed replies."""
    def __init__(self, transport):
        super().__init__()
        self.transport = transport
        self.tags = {}

    def __enter__(self):
        import msgpack
        from fluxvla.engines.runners.serving.serializers import MsgSerializer

        decode, encode = MsgSerializer.from_bytes, MsgSerializer.to_bytes

        def receive(raw):
            request = decode(raw)
            if request.get('endpoint') == 'predict_action':
                self.request_bytes = len(raw)
                if not self.tags:
                    fields = msgpack.unpackb(request['data']['obs_data'], raw=False)
                    self.tags = {key: next(tag for tag in fields[key] if tag.startswith('__'))
                                 for key in (*bench.CAMERA_KEYS, 'qpos')}
                    tag = '__shm_ndarray__' if self.transport == 'shm_ipc' else '__raw_ndarray__'
                    if self.tags != {**dict.fromkeys(bench.CAMERA_KEYS, tag), 'qpos': '__raw_ndarray__'}:
                        raise ValueError(f'{self.transport} used unexpected descriptors {self.tags}')
            return request

        def send(result):
            raw = encode(result)
            if 'action_data' in result:
                self.reply_ready = perf_counter()
            return raw

        self.enter_context(patch.object(MsgSerializer, 'from_bytes', staticmethod(receive)))
        self.enter_context(patch.object(MsgSerializer, 'to_bytes', staticmethod(send)))
        return self


def transport_measurement(policy, profile, obs, rtc, args, kind, **options):
    with TemporaryDirectory(prefix='panthera-r3-', dir='/tmp') as tmp:
        host = '127.0.0.1' if kind == 'tcp' else f'ipc://{tmp}/policy.sock'
        return bench.round_trip(policy, profile, host, obs, rtc, args.warmup, args.runs, transport=kind, **options)


def prompt_fixtures(obs):
    zeros = np.zeros_like(obs['qpos'])
    return {32: dict(obs, qpos=zeros, task_description=''),
            37: dict(obs, qpos=zeros, task_description='pick up the pill bottle'),
            44: dict(obs, task_description='Put the bottle on the pad'), 50: obs}


def max_diff(left, right):
    if left.shape != right.shape:
        raise ValueError(f'Shape mismatch: {left.shape}, {right.shape}')
    return float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64))))


def fresh_replay(policy, obs, rtc, args, mode='full'):
    """Bracket only replay. Refresh noise and input buffers via the real prediction on every sample."""
    import torch

    model = policy.vla
    if not hasattr(model, '_cuda_graphs'):
        return None
    flags = MODES[mode]
    policy.predict_action(obs, rtc=rtc, seed=bench.SEED, **flags)
    bucket = model._cached_prefill_bucket
    key = ('reuse_prefill' if mode == 'decode_only' else mode, bucket)
    graph = model._cuda_graphs[key]
    if graph is not model._cuda_graph:
        raise RuntimeError(f'Expected active graph {key}')
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))

    class TimedGraph:
        def replay(self):
            start.record()
            graph.replay()
            end.record()

    samples = []
    try:
        with patch.dict(model._cuda_graphs, {key: TimedGraph()}):
            for _ in range(args.runs):
                policy.predict_action(obs, rtc=rtc, seed=bench.SEED, **flags)
                end.synchronize()
                samples.append(start.elapsed_time(end) / 1000)
    finally:
        model._cuda_graph = graph
    return bench.latency_stats(samples)


def predict_mode(policy, obs, rtc, device, args, mode='full', direct=None, graph=None):
    baseline, _ = policy.predict_action(obs, rtc=rtc, seed=bench.SEED)
    flags = MODES[mode]
    actions, _ = policy.predict_action(obs, rtc=rtc, seed=bench.SEED, **flags)
    measured = direct or bench.direct(policy, obs, rtc, device, args.warmup, args.runs, **flags)
    return dict(direct=measured['latency'], preprocess=measured['stages']['preprocess_s'],
                graph=graph or fresh_replay(policy, obs, rtc, args, mode), bucket=policy.vla._cached_prefill_bucket,
                same_input_max_abs_vs_full=max_diff(actions, baseline))


def prompt_buckets(policy, device, args, obs, rtc, result, shared_noise):
    model = policy.vla
    rows = {}
    for length, fixture in prompt_fixtures(obs).items():
        actual = int(policy.dataset(fixture)['_prompt_len'])
        if actual != length:
            raise ValueError(f'Expected {length} effective prompt tokens, got {actual}')
        adaptive = predict_mode(policy, fixture, rtc, device, args,
                                direct=result['direct']['prefix'] if length == 50 else None,
                                graph=result['cuda_graph_replay'] if length == 50 else None)
        row = dict(instruction=fixture['task_description'], state=fixture['qpos'].tolist(),
                   tokens=actual, adaptive=adaptive)
        if length in (37, 44):
            sources = {'native_seed': fixture, 'shared_noise': dict(fixture, noise=shared_noise)}
            reference = bench.reference_actions(policy, sources, {'prefix': rtc})
            with patch.object(model, '_prompt_buckets', (64,)):
                row['fixed64'] = predict_mode(policy, fixture, rtc, device, args)
                fixed = bench.reference_actions(policy, sources, {'prefix': rtc})
            row['bucket48_vs_64'] = {s: max_diff(reference[s]['prefix'], fixed[s]['prefix']) for s in sources}
            row['max_abs_diff'] = max(row['bucket48_vs_64'].values())
        rows[str(length)] = row
    return rows


def multi_rate(policy, device, args, obs, rtc, full):
    rows = {'full': full}
    for mode in ('reuse_vision', 'decode_only'):
        rows[mode] = predict_mode(policy, obs, rtc, device, args, mode)
    rows['interval_2'] = {}
    for key in ('direct', 'graph'):
        mean = .5 * (full[key]['mean_ms'] + rows['decode_only'][key]['mean_ms'])
        rows['interval_2'][key] = dict(mean_ms=mean, hz=1000 / mean)
    return rows


def image_measurements(policy, device, args, obs):
    import torch
    from fluxvla.transforms.transform_images import ResizeImagesWithPad

    ds = policy.dataset
    frames = [obs[key] for key in ds.img_keys]
    resize, normalize = ds.transforms[-2:]
    resize_inputs = dict(images=[frame.transpose(2, 0, 1) for frame in frames])
    cpu_pixels = resize(dict(resize_inputs))['images'].reshape(-1, resize.height, resize.width)
    cpu_float = normalize(resize(dict(resize_inputs)))['images'][None]
    cpu_bf16 = torch.from_numpy(cpu_float).reshape(-1, 3, resize.height, resize.width).permute(0, 2, 3, 1).bfloat16()

    def measure(fn):
        for _ in range(args.warmup):
            fn()
        return bench.latency_stats([bench.timed(device, fn)[1] for _ in range(100)])

    result = bench.benchmark_resize(obs)
    for key in ('PIL', 'CV2'):
        with ExitStack() as stack:
            stack.enter_context(patch.object(ds, '_can_resize_on_gpu', lambda frames: False))
            if key == 'CV2':
                alternate = ResizeImagesWithPad(resize.height, resize.width, backend=result['backends'][key]['backend'])
                stack.enter_context(patch.object(ds, 'transforms', [*ds.transforms[:-2], alternate, normalize]))
            result['backends'][key]['dataset'] = measure(lambda: ds(obs))

    for nhwc, name in ((False, 'GPU PIL NCHW FP32'), (True, 'GPU PIL NHWC BF16')):
        with patch.object(ds, '_prefer_nhwc_bf16', nhwc):
            if not ds._can_resize_on_gpu(frames):
                raise ValueError('Fixture did not select the GPU PIL resize path')

            def upload():
                return ds._upload_pil_images(frames, device, resize)

            images = upload().cpu()
            if nhwc:
                actual = images.permute(0, 3, 1, 2).float().numpy().reshape(cpu_float.shape)
                bits = images.view(torch.int16).numpy()
                ref = cpu_bf16.view(torch.int16).numpy()
            else:
                actual = images.numpy()
                bits, ref = actual.view(np.int32), cpu_float.view(np.int32)
            # The fused kernel outputs a normalized value. The 256-entry LUT is invertible in both dtypes.
            pixels = np.rint((actual[0] + 1) * 127.5).astype(np.int16)
            def ordered(values):
                signed = values.astype(np.int64)
                sign = 1 << (8 * values.itemsize - 1)
                return np.where(signed < 0, -sign - signed, signed)
            result['backends'][name] = dict(resize_and_normalize=measure(upload), dataset=measure(lambda: ds(obs)),
                                             max_uint8_diff=int(max_diff(pixels, cpu_pixels)),
                                             max_ulp_diff=int(np.abs(ordered(bits) - ordered(ref)).max()))
    return result


def waterfall_sample(policy, profile, device, args, obs, rtc, label, *, kind='shm_ipc', poll='event',
                     timing=None, mode='full'):
    """Measure one accumulated stack with the same 44-token observation, seed and five-action prefix."""
    if timing is None:
        timing = predict_mode(policy, obs, rtc, device, args, mode)
    actions, _ = policy.predict_action(obs, rtc=rtc, seed=bench.SEED)
    if mode == 'decode_only':
        actions, _ = policy.predict_action(obs, rtc=rtc, seed=bench.SEED, reuse_prefill=True)
    wire = transport_measurement(policy, profile, obs, rtc, args, kind, poll_mode=poll, mode=mode,
                                 expected_actions=actions)
    return dict(label=label, steps=policy.vla.num_steps, mode=mode, transport=kind, poll=poll,
                timing=timing, wire=wire, memory=bench.memory(device), actions=actions.tolist())


def fp8_waterfall(policy, profile, device, args, obs, rtc, result):
    rows = {}
    medium = prompt_fixtures(obs)[44]
    fixed = result['prompt_buckets']['44']['fixed64']
    with patch.object(policy.vla, '_prompt_buckets', (64,)):
        with patch.object(policy.dataset, '_can_resize_on_gpu', lambda frames: False):
            rows['base'] = waterfall_sample(policy, profile, device, args, medium, rtc, 'Base • Round 2 FP8 Full',
                                            kind='raw_ipc', poll='blind')
        for key, label, kind, poll in [('3A', '+3A GPU PIL / NHWC BF16', 'raw_ipc', 'blind'),
                                       ('3B', '+3B shared-memory IPC', 'shm_ipc', 'blind'),
                                       ('1', '+1 event-driven poll', 'shm_ipc', 'event')]:
            rows[key] = waterfall_sample(policy, profile, device, args, medium, rtc, label, kind=kind,
                                         poll=poll, timing=fixed)
    rows['2'] = waterfall_sample(policy, profile, device, args, medium, rtc, '+2 adaptive prompt bucket',
                                 timing=result['prompt_buckets']['44']['adaptive'])
    return rows


def baseline_extras(policy, profile, device, args, obs, rtc, result, shared_noise):
    backend = profile.kernel_backend
    medium = prompt_fixtures(obs)[44]
    if not backend:
        actions, _ = policy.predict_action(medium, rtc=rtc, seed=bench.SEED)
        result['waterfall_eager_reference'] = actions.tolist()
    if backend in SWEEP_BACKENDS:
        result['prompt_buckets'] = prompt_buckets(policy, device, args, obs, rtc, result, shared_noise)
        result['multi_rate'] = {}
    if backend == 'fp8':
        result['image_preprocessing'] = image_measurements(policy, device, args, obs)
        result['waterfall_controls'] = fp8_waterfall(policy, profile, device, args, obs, rtc, result)
    if backend in BLACKWELL:
        key, name = ('6', '+6 Blackwell MXFP8') if backend == 'mxfp8' else ('7', '+7 Hadamard NVFP4')
        result['waterfall_controls'] = {key: waterfall_sample(
            policy, profile, device, args, medium, rtc, name, timing=result['prompt_buckets']['44']['adaptive'])}


def sweep_extras(policy, profile, device, args, obs, rtc, result, row, actions):
    steps, backend = row['denoise_steps'], profile.kernel_backend
    if backend != 'cublas' and steps in (10, 8, 6):
        row['shm_ipc'] = result['zmq']['shm_ipc'] if steps == 10 else transport_measurement(
            policy, profile, obs, rtc, args, 'shm_ipc', expected_actions=actions['native_seed']['prefix'])
    if steps in (10, 6):
        full = predict_mode(policy, obs, rtc, device, args, direct=row['direct']['prefix'],
                            graph=result['cuda_graph_replay'] if steps == 10 else None)
        result['multi_rate'][str(steps)] = multi_rate(policy, device, args, obs, rtc, full)
    if backend not in BLACKWELL or steps not in (10, 8, 6):
        return
    medium = prompt_fixtures(obs)[44]
    controls = result['waterfall_controls']
    if steps == 10:
        full = controls['6' if backend == 'mxfp8' else '7']['timing']
    else:
        sample = waterfall_sample(policy, profile, device, args, medium, rtc, f'+4 {backend.upper()} {steps} steps')
        controls[f'4_{steps}'] = sample
        full = sample['timing']
    if steps in (10, 6):
        decode = predict_mode(policy, medium, rtc, device, args, 'decode_only')
        for mode in ('interval_2', 'decode_only'):
            if mode == 'interval_2':
                # Interval-2 direct/graph entries are per-chunk means over a full/decode pair.
                timing = {}
                for key in ('graph', 'direct', 'preprocess'):
                    mean = .5 * (full[key]['mean_ms'] + decode[key]['mean_ms'])
                    timing[key] = dict(mean_ms=mean, hz=1000 / mean)
            else:
                timing = decode
            controls[f'5_{steps}_{mode}'] = waterfall_sample(
                policy, profile, device, args, medium, rtc, f'+5 {backend.upper()} {steps} {mode}',
                timing=timing, mode=mode)


def reference_arrays(model):
    return {s: {m: np.asarray(a, dtype=np.float32) for m, a in modes.items()}
            for s, modes in model['reference_actions'].items()}


def selected_gpu(device):
    if device != 'cuda' and not (device.startswith('cuda:') and device[5:].isdigit()):
        raise ValueError(f'Round 3 requires one CUDA device, got {device!r}')
    index = int(device.partition(':')[2] or 0)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    return str(index) if visible is None else visible.split(',')[index].strip()


def idle_gpu(selector):
    args = ['nvidia-smi', '-i', selector]
    for _ in range(30):
        value = subprocess.check_output([*args, '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True)
        procs = subprocess.check_output([*args, '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True)
        if not procs.strip() and int(value.strip()) <= 800:
            return dict(used_mib=int(value.strip()), compute_pids=[])
        sleep(1.)
    raise RuntimeError(f'GPU {selector} did not return to idle: {value.strip()} MiB, PIDs {procs.strip()}')


def measure_worker(path, profile, sweep, args, eager, legacy):
    import sys
    import torch
    import triton

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    device = torch.device('cuda', torch.cuda.current_device())
    bench.clear_device(device)
    obs, rtc, sources = bench.make_inputs()
    model, _ = bench.benchmark_policy(profile, device, args, obs, rtc, sources, eager, legacy, run_sweep=sweep)
    props = torch.cuda.get_device_properties(device)
    environment = dict(device=str(device), gpu=props.name, gpu_uuid=str(props.uuid), sm=[props.major, props.minor],
                       torch=str(torch.__version__), cuda=torch.version.cuda, triton=triton.__version__,
                       cpu_threads=torch.get_num_threads(), python=sys.executable)
    bench.write_report(path, json.dumps(dict(environment=environment, model=model), allow_nan=False))


def collect_backend(profile, sweep, args, eager, legacy):
    selector = selected_gpu(args.device)
    before = idle_gpu(selector)
    with TemporaryDirectory(prefix='panthera-r3-worker-') as tmp:
        path = Path(tmp) / 'result.json'
        child = multiprocessing.get_context('spawn').Process(target=measure_worker,
            args=(path, profile, sweep, args, eager, legacy))
        child.start()
        try:
            child.join()
        finally:
            if child.is_alive():
                child.terminate()
                child.join()
            code = child.exitcode
            child.close()
            after = idle_gpu(selector)
        if code:
            raise RuntimeError(f'{profile.kernel_backend or "Eager"} worker exited {code}')
        data = json.loads(path.read_text())
    data['model']['gpu_idle'] = dict(before=before, after=after)
    print(f'[benchmark] Worker exited, GPU {selector} idle at {after["used_mib"]} MiB', flush=True)
    return data


def nvfp4_scopes(source):
    if not source.is_file():
        return dict(source=str(source), available=False)
    doc = json.loads(source.read_text())
    selected = doc['selection']
    scopes = {key: dict(description=selected['scope_definitions'][key], graph_p50_ms=r['fresh_timing']['graph']['p50_ms'],
                        min_joint_delta_cosine=r['worst_joint_delta_cosine'])
              for key, r in doc['nvfp4_final_scopes'].items()}
    return dict(source=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest(), available=True,
                scopes=scopes, selected=selected['nvfp4_scope'], seed19_minimum=selected['seed19_minimum'])


def incremental_ablation(models, obs):
    fp8 = models['Kernel (FP8 Full)']
    controls = fp8['waterfall_controls']
    lookup = {}
    schedule = []
    for key, parent in [('base', None), ('3A', 'base'), ('3B', '3A'), ('1', '3B'), ('2', '1')]:
        schedule.append((key, parent, controls[key]))
    for name, key, parent in [('MXFP8', '6', '2'), ('NVFP4', '7', '6')]:
        controls = models[f'Kernel ({name})']['waterfall_controls']
        schedule.append((key, parent, controls[key]))
    for name, ten in [('MXFP8', '6'), ('NVFP4', '7')]:
        controls = models[f'Kernel ({name})']['waterfall_controls']
        previous = ten
        for steps in (8, 6):
            k = f'4_{steps}'
            if k in controls:
                schedule.append((name + '_' + k, previous, controls[k]))
                previous = name + '_' + k
        for steps in (10, 6):
            parent = ten if steps == 10 else name + '_4_6'
            for mode in ('interval_2', 'decode_only'):
                k = f'5_{steps}_{mode}'
                if k in controls:
                    schedule.append((name + '_' + k, parent, controls[k]))

    base = np.asarray(fp8['waterfall_controls']['base']['actions'])
    eager = np.asarray(models['Eager']['waterfall_eager_reference'])
    rows = []
    for key, parent, data in schedule:
        timing, wire = data['timing'], data['wire']
        actions = np.asarray(data['actions'])
        joint = bench.errors(actions[:, :6] - obs['qpos'][:6], eager[:, :6] - obs['qpos'][:6])
        mem = data['memory']
        metrics = dict(graph_ms=timing['graph']['mean_ms'], direct_ms=timing['direct']['mean_ms'],
                       direct_hz=timing['direct']['hz'], preprocess_ms=timing['preprocess']['mean_ms'],
                       ipc_ms=wire['latency']['mean_ms'], ipc_p95_ms=wire['latency']['p95_ms'],
                       wire_bytes=wire['wire_request_bytes']['mean'], wakeup_ms=wire['reply_ready_to_client_ms']['mean_ms'],
                       steady_gib=mem['allocated_bytes']/2**30, peak_gib=mem['peak_allocated_bytes']/2**30,
                       joint_delta_cosine=joint['cosine'])
        lookup[key] = metrics
        def savings(baseline):
            # Positive is a reduction. For throughput and cosine, positive is an increase.
            return {m: (v - baseline[m] if m in ('direct_hz', 'joint_delta_cosine') else baseline[m] - v)
                    for m, v in metrics.items()}
        rows.append(dict(id=key, parent=parent, label=data['label'], steps=data['steps'], mode=data['mode'],
                         metrics=metrics, marginal_gain=savings(lookup[parent or 'base']),
                         cumulative_gain=savings(lookup['base']), action_max_abs_vs_base=max_diff(actions, base),
                         wire_action_max_abs=wire['action_max_abs_diff']))
    prompts = {k: {metric: fp8['prompt_buckets'][k]['fixed64'][metric]['mean_ms']
                           - fp8['prompt_buckets'][k]['adaptive'][metric]['mean_ms'] for metric in ('graph','direct')}
               for k in ('37','44')}
    return dict(fixture='44 effective tokens, native seed 7, prefix 5, same cameras/state/RTC for every row',
                rows=rows, fp8_bucket_savings_ms=prompts, nvfp4_scopes=nvfp4_scopes(STAGE3))


def run_round3(args, variants):
    obs, rtc, sources = bench.make_inputs()
    protocol = bench.input_protocol(args, obs, rtc, sources['shared_noise']['noise'])
    protocol.update(mxfp8_config=str(args.mxfp8_config), nvfp4_config=str(args.nvfp4_config),
                    graph_method='CUDA events around selected replay within fresh seed-7 predict_action calls',
                    transport_method='Real ZMQ REP on model thread and PolicyClient on a second thread. '
                                     'Bytes are actual msgpack request bodies excluding ZMQ framing.')
    protocol['preset_sha256'] = {key: hashlib.sha256(path.read_bytes()).hexdigest()
                                 for key, path in vars(args).items() if key.endswith('_config')}
    protocol['benchmark_sha256'] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                    for path in (Path(__file__), Path(bench.__file__))}
    protocol['checkpoint_sha256'] = {}
    for path in dict.fromkeys(profile.checkpoint for _, profile, _ in variants):
        h = hashlib.sha256()
        with open(path, 'rb') as handle:
            for block in iter(lambda: handle.read(8 << 20), b''):
                h.update(block)
        protocol['checkpoint_sha256'][path] = h.hexdigest()
    models = {}
    eager = legacy = None
    for name, profile, sweep in variants:
        print(f'[benchmark] Loading {name} {bench.BASE_STEPS}', flush=True)
        data = collect_backend(profile, sweep, args, eager, legacy)
        protocol.update(data['environment'])
        model = models[name] = data['model']
        if name == 'Eager':
            eager = reference_arrays(model)
        elif profile.kernel_backend == 'triton_legacy':
            legacy = reference_arrays(model)
        bench.write_report(args.output.with_suffix('.partial.json'),
                           json.dumps(dict(protocol=protocol, completed_models=models), allow_nan=False))
    for model in models.values():
        actions = reference_arrays(model)
        for label, reference in [('parity_vs_eager_10', eager), ('parity_vs_legacy_10', legacy)]:
            if label not in model:
                model[label] = bench.parity(actions, reference, obs['qpos'], rtc['actions'])
    resize = models['Kernel (FP8 Full)'].pop('image_preprocessing')
    ablation = incremental_ablation(models, obs)
    poll = args.output.parent / 'round3_logs/stage4_closed_loop_poll.json'
    if poll.is_file():
        control = json.loads(poll.read_text())
        ablation['closed_loop_poll'] = dict(source=str(poll), **control)
    return dict(protocol=protocol, models=models, resize=resize, incremental_ablation=ablation)


def append_tables(report, lines, table):
    models = report['models']

    def cell(stats, keys=('mean_ms', 'p50_ms', 'p95_ms', 'hz')):
        return ' / '.join(f'{stats[k]:.3f}' if k in stats else '—' for k in keys)

    rows = []
    for name, model in models.items():
        for steps, rates in model.get('multi_rate', {}).items():
            for mode, result in rates.items():
                rows.append([name, steps, mode, cell(result['graph']), cell(result['direct'])])
    table('Multi-Rate VLM–Action Decoupling', ['Policy', 'Steps', 'Mode', 'Graph mean / P50 / P95 ms / Hz',
                                              'Direct mean / P50 / P95 ms / Hz'], rows)
    lines.extend(['The interval-2 row gives the mean per chunk for one full prefill and one decode-only chunk '
                  'on the 50-token fixture. Its Hz is the reciprocal of that mean. Each standalone mode uses '
                  'the same observation and a five-command RTC prefix.', ''])

    images = report['resize']
    rows = [[key, cell(row['resize_and_normalize'], ('mean_ms', 'p50_ms', 'p95_ms')),
             cell(row['dataset'], ('mean_ms', 'p50_ms', 'p95_ms')),
             row.get('max_uint8_diff', '—'), row.get('max_ulp_diff', '—')] for key, row in images['backends'].items()]
    table('Host and GPU Image Preprocessing', ['Path', 'Resize + normalize mean / P50 / P95 ms',
          'PrivateInferenceDataset mean / P50 / P95 ms', 'Max uint8 difference vs PIL', 'Max ULP vs PIL'], rows)
    lines.extend([f"Each path processes two 640 × 480 views for {images['iterations']} iterations. GPU image timing "
                  'includes pinned host copy and upload. The fused output maps back to uint8 through the inverse '
                  'normalization LUT. Pixelwise ULP uses CPU PIL normalized to FP32 or rounded once to BF16 in '
                  'the matching layout.', ''])

    rows = []
    for name, model in models.items():
        for length, row in model.get('prompt_buckets', {}).items():
            for scheme in ('adaptive', 'fixed64'):
                if scheme in row:
                    m = row[scheme]
                    rows.append([name, length, row['instruction'] or '(empty)', scheme, m['bucket'],
                                 cell(m['graph']), cell(m['direct']),
                                 '—' if 'max_abs_diff' not in row else f"{row['max_abs_diff']:.8f}"])
    table('Adaptive Prompt Buckets', ['Policy', 'Tokens', 'Instruction', 'Selection', 'Bucket',
                                     'Graph mean / P50 / P95 ms / Hz', 'Direct mean / P50 / P95 ms / Hz',
                                     'Bucket 48 vs 64 max abs'], rows)
    lines.extend(['Effective token counts include the state and prompt template. The 32- and 37-token fixtures use '
                  'zero joint state. The 44- and 50-token fixtures use the benchmark state. Each bucket comparison '
                  'uses identical inputs, and the reported maximum covers native and shared noise.', ''])

    rows = []
    parity_rows = []
    for name, model in models.items():
        for step in [*model['sweep'], *model.get('supplemental_steps', [])]:
            if 'shm_ipc' in step:
                lat = step['shm_ipc']['latency']
                rows.append([name, step['denoise_steps'], cell(lat), lat['prefix_len_30hz']])
            for target, reference in [('Eager 10', 'parity_vs_eager_10'), ('Legacy 10', 'parity_vs_legacy_10'),
                                      ('Self 10', 'parity_vs_self_10')]:
                for source, modes in step[reference].items():
                    for mode, p in modes.items():
                        parity_rows.append([name, step['denoise_steps'], target, source, mode,
                            *(f"{p[group][metric]:.6f}" for group in ('raw_7d', 'joint_deltas_6d')
                              for metric in ('cosine', 'mae', 'max_abs_diff')),
                            '—' if p['prefix_lock_error'] is None else f"{p['prefix_lock_error']:.6f}"])
    table('Denoise Sweep over Shared-Memory IPC', ['Policy', 'Steps', 'RTT mean / P50 / P95 ms / Hz',
                                                   'Prefix at 30 Hz'], rows)

    ablation = report['incremental_ablation']
    rows = []
    gains = []
    for row in ablation['rows']:
        m, delta, total = row['metrics'], row['marginal_gain'], row['cumulative_gain']
        rows.append([row['id'], row['label'], row['parent'] or '—', f"{m['graph_ms']:.3f}",
                     f"{m['direct_ms']:.3f} / {m['direct_hz']:.2f}", f"{m['preprocess_ms']:.3f}",
                     f"{m['ipc_ms']:.3f} / {m['ipc_p95_ms']:.3f}", f"{m['wire_bytes']:.1f}", f"{m['wakeup_ms']:.3f}",
                     f"{m['steady_gib']:.3f} / {m['peak_gib']:.3f}", f"{m['joint_delta_cosine']:.6f}",
                     f"{row['action_max_abs_vs_base']:.8f}", f"{row['wire_action_max_abs']:.8f}"])
        gains.append([row['id'], row['parent'] or '—',
                      *(f'{delta[k]:+.3f} / {total[k]:+.3f}' for k in
                        ('graph_ms', 'direct_ms', 'preprocess_ms', 'ipc_ms', 'ipc_p95_ms', 'wire_bytes', 'wakeup_ms'))])
    table('Incremental 7-Item Optimization Waterfall', ['ID', 'Stack', 'Parent', 'Graph ms', 'Direct ms / Hz',
          'Preprocess ms', 'IPC mean / P95 ms', 'Wire bytes', 'Wakeup ms', 'Steady / peak GiB',
          'Joint Δ cos vs Eager 10', 'Action max abs vs base', 'Wire max abs vs direct'], rows)
    lines.extend(['All rows use the same 44-token native-seed observation. The base remeasures CPU PIL, raw IPC, '
                  'poll(0) with a 5 ms sleep, fixed bucket 64, FP8 Full and 10 denoising steps. '
                  'The parent identifies the exact marginal comparison on each precision, schedule and cache branch. '
                  'Host stages include asynchronous dispatch. Wakeup spans packed server reply through client return. '
                  'Transport-only controls share the unchanged direct timing. Interval-2 IPC alternates real '
                  'requests while its direct and graph means use the full/decode pair.', ''])
    table('Waterfall Gains from Parent / from Round 2 Base',
          ['ID', 'Parent', 'Graph ms', 'Direct ms', 'Preprocess ms', 'IPC mean ms', 'IPC P95 ms',
           'Wire bytes', 'Wakeup ms'], gains)
    lines.extend(['Each cell gives marginal / cumulative savings. A negative saving records a measured increase.', ''])
    rows = [[length, f"{gain['graph']:+.3f}", f"{gain['direct']:+.3f}",
             fp8_prompt['max_abs_diff']] for length, gain in ablation['fp8_bucket_savings_ms'].items()
            for fp8_prompt in [models['Kernel (FP8 Full)']['prompt_buckets'][length]]]
    table('Item 2 Fixed 64 to Adaptive 48 on FP8 Full',
          ['Effective tokens', 'Graph savings ms', 'Direct savings ms', 'Action max abs'], rows)

    if 'closed_loop_poll' in ablation:
        pair = ablation['closed_loop_poll']
        rows = [[mode, entry['command_count'], entry['accepted'], entry['discards'],
                 cell(entry['wakeup'], ('mean_ms', 'p50_ms', 'p95_ms')),
                 cell(entry['async_end_to_end'], ('mean_ms', 'p50_ms', 'p95_ms')), entry['rollout_path']]
                for mode in ('blind', 'event') for entry in [pair[mode]]]
        table('Item 1 Paired 300-Command Closed-Loop Wakeup',
              ['Wait mode', 'Commands', 'Accepted chunks', 'Discards', 'Wakeup mean / P50 / P95 ms',
               'Async end-to-end mean / P50 / P95 ms', 'Rollout'], rows)
        lines.extend([pair['protocol'], ''])

    scopes = ablation['nvfp4_scopes']
    if scopes['available']:
        rows = [[name, item['description'], f"{item['graph_p50_ms']:.3f}", f"{item['min_joint_delta_cosine']:.6f}"]
                for name, item in scopes['scopes'].items()]
        table('Item 7 NVFP4 Scopes from Stage 3', ['Scope', 'Operators', 'Graph P50 ms', 'Min joint Δ cos'], rows)
        held = scopes['seed19_minimum']
        lines.extend([f"Stage 3 selected {scopes['selected']} on seed 7. Its independent seed-19 minimum joint Δ "
                      f"cosine was {held['nvfp4']:.6f} for NVFP4 and {held['mxfp8']:.6f} for MXFP8. "
                      f"[Stage 3 measurements]({scopes['source']})", ''])

    lines.extend(['<details>', '<summary>Full denoise sweep parity by reference, noise and RTC mode</summary>', ''])
    table('Denoise Sweep Parity', ['Policy', 'Steps', 'Reference', 'Noise', 'RTC', '7D cosine', '7D MAE',
                                  '7D max abs', 'Joint Δ cosine', 'Joint Δ MAE', 'Joint Δ max abs',
                                  'Prefix lock max abs'], parity_rows)
    lines.extend(['</details>', ''])
