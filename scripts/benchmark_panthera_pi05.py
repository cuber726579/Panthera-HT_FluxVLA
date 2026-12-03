"""Benchmark Panthera PI0.5 serving and compare decoded action chunks on one GPU."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, nullcontext
from dataclasses import asdict, replace
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from deploy.panthera.cameras import CAMERA_KEYS
from deploy.panthera.config import DEFAULT_CONFIG, DeployConfig
from deploy.panthera.serve import policy_overrides

SEED = 7
BASE_STEPS = 10
PREFIX = 5
HORIZON = 50
STAGES = ('preprocess_s', 'h2d_and_rtc_s', 'model_infer_s', 'postprocess_s', 'total_s')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--eager-config', type=Path, default=DEFAULT_CONFIG, help='Eager deployment YAML')
    parser.add_argument('--kernel-config', type=Path, default=DEFAULT_CONFIG.with_name(
        'openpi_panthera_15000_async_kernel.yaml'), help='RTC kernel deployment YAML')
    parser.add_argument('--fp8-config', type=Path, help='FP8 deployment YAML (default: repository FP8 preset)')
    parser.add_argument('--mxfp8-config', type=Path, default=None, help='MXFP8 deployment YAML (enables Round 3)')
    parser.add_argument('--nvfp4-config', type=Path, default=None, help='NVFP4 deployment YAML (enables Round 3)')
    parser.add_argument('--round3', action='store_true', help='Benchmark all seven backends and incremental controls')
    parser.add_argument('--device', default='cuda:0', help='Single CUDA device for all policies')
    parser.add_argument('--warmup', type=int, default=5, help='Unmeasured requests per mode and transport')
    parser.add_argument('--runs', type=int, default=30, help='Measured requests per mode and transport')
    parser.add_argument('--sweep-steps', nargs='+', type=int, default=[10, 8, 6, 5, 4],
                        metavar='N', help='Denoise step counts for the accelerated backend sweeps')
    parser.add_argument('--output', type=Path,
                        help='JSON report with individual samples and reference actions')
    parser.add_argument('--markdown', type=Path,
                        help='Markdown summary')
    args = parser.parse_args()
    # Detect checkout-local presets before main changes cwd to resolve model assets.
    presets = {key: Path('deploy/configs') / f'openpi_panthera_15000_async_{key}.yaml'
               for key in ('mxfp8', 'nvfp4')}
    args.round3 = bool(args.round3 or args.mxfp8_config or args.nvfp4_config or
                       (args.fp8_config is None and all(path.is_file() for path in presets.values())))
    args.fp8_config = args.fp8_config or DEFAULT_CONFIG.with_name('openpi_panthera_15000_async_fp8.yaml')
    if args.round3:
        for key, local in presets.items():
            path = getattr(args, key + '_config') or (local if local.is_file() else DEFAULT_CONFIG.with_name(local.name))
            setattr(args, key + '_config', path.expanduser().resolve())
    stem = 'panthera_15000_pi05_round3_bench' if args.round3 else 'panthera_15000_pi05_bench'
    args.output = args.output or Path('work_dirs', stem + '.json')
    args.markdown = args.markdown or Path('work_dirs', stem + '.md')
    if args.warmup < 0 or args.runs < 1 or min(args.sweep_steps) < 1:
        parser.error('--warmup must be nonnegative and --runs and --sweep-steps must be positive')
    for key in ('eager_config', 'kernel_config', 'fp8_config', 'output', 'markdown'):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    if args.output == args.markdown:
        parser.error('--output and --markdown must be different files')
    return args


def make_inputs():
    rng = np.random.default_rng(SEED)
    obs = {key: rng.integers(0, 256, (480, 640, 3), np.uint8) for key in CAMERA_KEYS}
    state = np.array([.1, 1.6, 1.3, -.4, .05, -.05, .5], dtype=np.float32)
    obs.update(qpos=state, task_description='Pick the white cylindrical bottle up and set it onto the pad')
    previous = state + rng.uniform(-.025, .025, (HORIZON, 7)).astype(np.float32)
    rtc = dict(actions=previous, prefix_len=PREFIX, config=dict(method='prefix', use_vjp=False))
    # Identical FP32 noise isolates numerical differences even if the native RNG dtypes differ.
    noise = np.random.default_rng(SEED).standard_normal((1, HORIZON, 32), dtype=np.float32)
    return obs, rtc, {'native_seed': obs, 'shared_noise': dict(obs, noise=noise)}


def stats(samples):
    if not samples:
        return None
    ms = np.asarray(samples, dtype=np.float64) * 1000
    if not np.isfinite(ms).all() or (ms < 0).any():
        raise ValueError('Invalid timing sample')
    p50, p95, p99 = np.percentile(ms, [50, 95, 99])
    return dict(samples_s=samples, min_ms=float(ms.min()), mean_ms=float(ms.mean()),
                p50_ms=float(p50), p95_ms=float(p95), p99_ms=float(p99), max_ms=float(ms.max()),
                stdev_ms=float(ms.std()))


def latency_stats(samples):
    result = stats(samples)
    result['hz'] = 1000 / result['mean_ms']
    result['prefix_len_30hz'] = math.ceil(result['p95_ms'] * 30 / 1000) + 2
    return result


def timed(device, fn, *args, **kwargs):
    import torch

    torch.cuda.synchronize(device)
    start = perf_counter()
    value = fn(*args, **kwargs)
    torch.cuda.synchronize(device)
    return value, perf_counter() - start


@contextmanager
def time_method(cls, name, device):
    """Time a nested startup hook without repeating weight preparation or graph capture."""
    samples = []
    method = getattr(cls, name, None)
    if callable(method):
        def measured(*args, **kwargs):
            value, elapsed = timed(device, method, *args, **kwargs)
            samples.append(elapsed)
            return value

        with patch.object(cls, name, measured):
            yield samples
    else:
        yield samples


def update_steps(policy, steps):
    setter = getattr(policy.vla, 'set_num_steps', None)
    if callable(setter):
        setter(steps)
        return 'set_num_steps'
    if policy.metadata['model'] == 'PI05FlowMatching':
        policy.vla.num_steps = steps
        return 'num_steps'
    return None


def load_benchmark_profile(path, kernel_backend=None):
    overrides = [f'policy.denoise_steps={BASE_STEPS}']
    if kernel_backend:
        overrides.append(f'policy.kernel_backend={kernel_backend}')
    profile = DeployConfig.load_policy(path, overrides=overrides)
    expected = 'PI05FlowMatchingRTCInference' if kernel_backend else 'PI05FlowMatching'
    if profile.model != expected:
        raise ValueError(f'Expected a {expected} deployment profile, got {profile.model!r}')
    for filename in (profile.model_config, profile.checkpoint):
        if not Path(filename).is_file():
            raise FileNotFoundError(filename)
    return profile


def load_policy(profile, device):
    from mmengine import Config

    options, env = policy_overrides(profile)
    with patch.dict(os.environ, env):
        from fluxvla.engines import VLAS
        from fluxvla.engines.runners.serving.policy import build_policy

        cfg = Config.fromfile(profile.model_config)
        cfg.merge_from_dict(options)
        if cfg.inference_model.type != profile.model:
            raise ValueError(f'{profile.model_config} specifies {cfg.inference_model.type}, expected {profile.model}')
        with time_method(VLAS.get(profile.model), 'prepare_for_inference', device) as preparations:
            policy, build_s = timed(device, build_policy, cfg, profile.checkpoint, device, 'inference',
                                    profile.param_dtype)
            # Older serving versions may leave preparation to their caller.
            if not preparations and callable(getattr(policy.vla, 'prepare_for_inference', None)):
                _, extra_s = timed(device, policy.vla.prepare_for_inference, device)
                build_s += extra_s
        if getattr(policy.vla, 'num_steps', profile.denoise_steps) != profile.denoise_steps:
            method, elapsed = timed(device, update_steps, policy, profile.denoise_steps)
            if method is None:
                raise ValueError(f'{profile.model} did not load the requested {profile.denoise_steps} steps')
            build_s += elapsed
    prepare_s = sum(preparations)
    return policy, dict(build_and_prepare_s=build_s, load_excluding_prepare_s=build_s - prepare_s,
                        prepare_for_inference_s=prepare_s if preparations else None)


def memory(device):
    import torch

    return dict(allocated_bytes=torch.cuda.memory_allocated(device),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                reserved_bytes=torch.cuda.memory_reserved(device))


def clear_device(device):
    import torch

    torch.cuda.synchronize(device)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)


def check_actions(actions):
    if actions.shape != (HORIZON, 7) or not np.isfinite(actions).all():
        raise ValueError(f'Expected a finite ({HORIZON}, 7) Panthera action chunk, got {actions.shape}')


def direct(policy, obs, rtc, device, warmup, runs, **options):
    with time_method(type(policy.vla), '_build_cuda_graph', device) as captures:
        (actions, _), first = timed(device, policy.predict_action, obs, rtc=rtc, seed=SEED, **options)
    check_actions(actions)
    for _ in range(warmup):
        policy.predict_action(obs, rtc=rtc, seed=SEED, **options)
    wall = []
    stages = {key: [] for key in STAGES}
    for _ in range(runs):
        (actions, infer_s), elapsed = timed(device, policy.predict_action, obs, rtc=rtc, seed=SEED, **options)
        wall.append(elapsed)
        check_actions(actions)
        timings = getattr(policy, 'last_timings', None) or {}
        fallbacks = {'model_infer_s': infer_s, 'total_s': elapsed}
        for key in stages:
            value = timings.get(key, fallbacks.get(key))
            if value is not None:
                stages[key].append(float(value))
    return dict(first_call_s=first, graph_capture_s=sum(captures) if captures else None,
                latency=latency_stats(wall), stages={key: stats(values) for key, values in stages.items()})


def cuda_graph_replay(policy, device, runs):
    import torch

    graph = getattr(policy.vla, '_cuda_graph', None)
    if graph is None or torch.device(device).type != 'cuda':
        return None
    samples_s = []
    with torch.cuda.device(device):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for _ in range(runs):
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            samples_s.append(start.elapsed_time(end) / 1000)
    return stats(samples_s)


def round_trip(policy, profile, host, obs, rtc, warmup, runs, *, transport=None, poll_mode=None,
               mode='full', expected_actions=None):
    import zmq

    from deploy.panthera.policy_client import PolicyClient
    from fluxvla.engines.runners.serving.zmq_server import create_policy_server

    server = create_policy_server(policy, host, 0)
    endpoint = server.socket.getsockopt_string(zmq.LAST_ENDPOINT)
    trace = None
    if transport:
        from scripts.benchmark_panthera_round3 import WireTrace
        trace = WireTrace(transport)

    def requests():
        try:
            with closing(PolicyClient(replace(profile, endpoint=endpoint))) as client:
                if transport == 'raw_ipc':
                    client._shm_endpoint = None
                wall, wakeups, sizes = [], [], []
                max_diff = 0.
                # One untimed full request inspects wire tags and primes the reusable prefill.
                for i in range(-1 if trace else 0, warmup + runs):
                    reuse = i >= 0 and (mode == 'decode_only' or mode == 'interval_2' and i % 2 == 1)
                    start = perf_counter()
                    request_id = client.submit(obs, rtc=rtc, seed=SEED, reuse_prefill=reuse)
                    if poll_mode is None:
                        reply = client._wait()
                    else:
                        timeout = .005 if poll_mode == 'event' else 0.
                        while (reply := client.poll(timeout)) is None:
                            if timeout == 0:
                                sleep(.005)
                    returned = perf_counter()
                    if (reply['request_id'], reply['rtc_method'], reply['rtc_prefix_len']) != (
                            request_id, 'prefix', PREFIX):
                        raise ValueError(f'Unexpected RTC reply for request {request_id}')
                    check_actions(reply['actions'])
                    if i >= warmup:
                        wall.append(returned - start)
                        if trace:
                            sizes.append(trace.request_bytes)
                            wakeups.append(returned - trace.reply_ready)
                        if expected_actions is not None:
                            max_diff = max(max_diff, float(np.abs(expected_actions - reply['actions']).max()))
                result = dict(endpoint=endpoint, compress=client.compress, latency=latency_stats(wall))
                if trace:
                    result.update(wire_tags=trace.tags, wire_request_bytes=dict(
                        min=min(sizes), mean=float(np.mean(sizes)), max=max(sizes), samples=sizes),
                        reply_ready_to_client_ms=stats(wakeups), poll_mode=poll_mode or 'wait',
                        action_max_abs_diff=max_diff if expected_actions is not None else None)
                return result
        finally:
            server.close()  # Signal the REP loop. It closes its own socket.

    # Keep the model and CUDA Graph on the same thread as direct inference.
    with (trace if trace else nullcontext()), ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(requests)
        try:
            server.run()
        finally:
            server.close()
            if not server.socket.closed:
                server.socket.close(linger=0)
            if not server.context.closed:
                server.context.term()
        measurement = result.result()
    del server
    return measurement


def benchmark_resize(obs):
    from fluxvla.transforms.transform_images import ResizeImagesWithPad, SimpleNormalizeImages

    images = [obs[key].transpose(2, 0, 1) for key in CAMERA_KEYS]
    normalize = SimpleNormalizeImages()
    outputs = {}
    backends = {}
    try:
        cv2_resize = ResizeImagesWithPad(height=224, width=224, backend='cv2')
    except ValueError:
        # Older ResizeImagesWithPad versions call their cv2 implementation 'opencv'.
        cv2_resize = ResizeImagesWithPad(height=224, width=224, backend='opencv')
    for name, resize in [('PIL', ResizeImagesWithPad(224, 224, backend='pil')), ('CV2', cv2_resize)]:
        normalize(resize({'images': images}))
        resize_times, combined_times = [], []
        for _ in range(100):
            start = perf_counter()
            resized = resize({'images': images})
            end_resize = perf_counter()
            normalized = normalize(resized)['images']
            end = perf_counter()
            resize_times.append(end_resize - start)
            combined_times.append(end - start)
        outputs[name] = normalized
        backends[name] = dict(backend=resize.backend, resize=stats(resize_times),
                              resize_and_normalize=stats(combined_times))
    diff = np.abs(outputs['PIL'] - outputs['CV2'])
    return dict(iterations=100, backends=backends, normalized_max_abs_diff=float(diff.max()),
                normalized_mean_abs_diff=float(diff.mean(dtype=np.float64)))


def reference_actions(policy, observations, modes):
    actions = {}
    for source, obs in observations.items():
        actions[source] = {}
        for mode, rtc in modes.items():
            chunk, _ = policy.predict_action(obs, seed=SEED, rtc=rtc)
            check_actions(chunk)
            actions[source][mode] = chunk.copy()
    return actions


def errors(candidate, reference):
    a, b = candidate.ravel(), reference.ravel()
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    diff = np.abs(a - b)
    cosine = float(np.clip(np.dot(a, b) / norm, -1., 1.)) if norm else None
    return dict(cosine=cosine, mae=float(diff.mean()), max_abs_diff=float(diff.max()))


def parity(actions, references, state, previous):
    result = {}
    for source, chunks in actions.items():
        result[source] = {}
        for mode, chunk in chunks.items():
            candidate = chunk.astype(np.float64)
            reference = references[source][mode].astype(np.float64)
            first_five_error = float(np.abs(candidate[:PREFIX] - previous[:PREFIX]).max())
            delta = errors(candidate[:, :6] - state[:6], reference[:, :6] - state[:6])
            result[source][mode] = dict(raw_7d=errors(candidate, reference), joint_deltas_6d=delta,
                                        first_five_vs_previous_max_abs=first_five_error,
                                        prefix_lock_error=first_five_error if mode == 'prefix' else None)
    return result


def benchmark_policy(profile, device, args, obs, rtc, reference_obs, eager_reference=None,
                     legacy_reference=None, run_sweep=False):
    modes = {'none': None, 'prefix': rtc}
    extended = getattr(args, 'round3', False)
    if extended:
        from scripts import benchmark_panthera_round3 as r3

    def measure_direct_modes(policy):
        return {mode: direct(policy, obs, conditioning, device, args.warmup, args.runs)
                for mode, conditioning in modes.items()}

    policy = None
    try:
        policy, startup = load_policy(profile, device)
        result = dict(profile=asdict(profile), metadata=dict(policy.metadata), startup=startup,
                      memory_after_load=memory(device))
        result['direct'] = measure_direct_modes(policy)
        references = reference_actions(policy, reference_obs, modes)
        result['reference_actions'] = {source: {mode: actions.tolist() for mode, actions in chunks.items()}
                                       for source, chunks in references.items()}
        if extended:
            result['zmq'] = {kind: r3.transport_measurement(
                policy, profile, obs, rtc, args, kind, expected_actions=references['native_seed']['prefix'])
                for kind in ('tcp', 'raw_ipc', 'shm_ipc')}
        else:
            with TemporaryDirectory(prefix='panthera-pi05-', dir='/tmp') as directory:
                result['zmq'] = {
                    transport: round_trip(policy, profile, host, obs, rtc, args.warmup, args.runs)
                    for transport, host in [('tcp', '127.0.0.1'), ('ipc', f'ipc://{directory}/policy.sock')]
                }
        result['memory_steady'] = memory(device)
        if extended:
            result['cuda_graph_replay'] = r3.fresh_replay(policy, obs, rtc, args)
            r3.baseline_extras(policy, profile, device, args, obs, rtc, result, reference_obs['shared_noise']['noise'])
        else:
            result['cuda_graph_replay'] = cuda_graph_replay(policy, device, args.runs)

        state, previous = obs['qpos'], rtc['actions']
        if eager_reference is not None:
            result['parity_vs_eager_10'] = parity(references, eager_reference, state, previous)
        if legacy_reference is not None:
            result['parity_vs_legacy_10'] = parity(references, legacy_reference, state, previous)

        result['sweep'] = []
        if run_sweep:
            import torch

            current_steps = BASE_STEPS
            # Round 3's cache and transport controls have their own required schedules.
            schedules = dict.fromkeys([*args.sweep_steps, 10, 8, 6]) if extended else args.sweep_steps
            for steps in schedules:
                print(f'[benchmark] {profile.kernel_backend} sweep, {steps} denoise steps', flush=True)
                torch.cuda.reset_peak_memory_stats(device)
                method = update_steps(policy, steps)
                row = dict(denoise_steps=steps, step_update=method or 'reuse')
                if method is None and steps != current_steps:
                    # A captured kernel can retain the old step count in its graph and buffers.
                    policy = None
                    clear_device(device)
                    policy, row['startup'] = load_policy(replace(profile, denoise_steps=steps), device)
                    row['step_update'] = 'rebuild'
                current_steps = steps
                if extended and steps == BASE_STEPS:
                    row['direct'], actions = result['direct'], references
                else:
                    row['direct'] = measure_direct_modes(policy)
                    actions = reference_actions(policy, reference_obs, modes)
                row['parity_vs_eager_10'] = parity(actions, eager_reference, state, previous)
                row['parity_vs_self_10'] = parity(actions, references, state, previous)
                row['parity_vs_kernel_10'] = row['parity_vs_self_10']
                row['memory'] = memory(device)
                if extended:
                    row['parity_vs_legacy_10'] = parity(actions, legacy_reference, state, previous)
                    r3.sweep_extras(policy, profile, device, args, obs, rtc, result, row, actions)
                if steps in args.sweep_steps:
                    result['sweep'].append(row)
                else:
                    result.setdefault('supplemental_steps', []).append(row)
    finally:
        del policy
        clear_device(device)
    result['memory_after_release'] = memory(device)
    return result, references


def markdown_report(report):
    def number(value, places=2):
        return '—' if value is None else f'{value:.{places}f}'

    def table(title, headers, rows):
        def line(values):
            return '| ' + ' | '.join(str(value) for value in values) + ' |'
        lines.extend([f'## {title}', '', line(headers), line(['---'] * len(headers))])
        lines.extend(line(row) for row in rows)
        lines.append('')

    setup = report['protocol']
    lines = ['# Panthera PI0.5 benchmark', '',
             f"{setup['gpu']} ({setup['device']}), PyTorch {setup['torch']}, CUDA {setup['cuda']}. "
             f"Each direct mode and transport has {setup['warmup']} warmups and {setup['runs']} measured requests. "
             f"All {BASE_STEPS}-step baselines use seed {SEED} and the same two 640 × 480 camera inputs.", '',
             'Hz is the reciprocal of mean wall time. The 30 Hz prefix estimate is ceil(p95 seconds × 30) + 2.', '']
    models = report['models']
    extended = 'incremental_ablation' in report
    startup, direct_rows, stages, transports = [], [], [], []
    latency_headers = ['Min ms', 'Mean ms', 'P50 ms', 'P95 ms', 'P99 ms', 'Max ms', 'Stdev ms', 'Hz', 'Prefix at 30 Hz']

    def latency_row(summary):
        keys = ('min_ms', 'mean_ms', 'p50_ms', 'p95_ms', 'p99_ms', 'max_ms', 'stdev_ms', 'hz')
        return [*(number(summary[key]) for key in keys), summary['prefix_len_30hz']]

    for name, model in models.items():
        load = model['startup']
        first = model['direct']['none']
        mem = model['memory_steady']
        replay = model.get('cuda_graph_replay')
        startup.append([name, number(load['build_and_prepare_s'], 3), number(load['prepare_for_inference_s'], 3),
                        number(first['first_call_s'], 3), number(first['graph_capture_s'], 3),
                        *(number(replay[k] if replay else None) for k in ('mean_ms', 'p50_ms', 'p95_ms')),
                        number(mem['allocated_bytes'] / 2**30), number(mem['peak_allocated_bytes'] / 2**30)])
        for mode, measurement in model['direct'].items():
            direct_rows.append([name, mode, *latency_row(measurement['latency'])])
            stage_cells = []
            for key in STAGES:
                s = measurement['stages'][key]
                stage_cells.append('—' if s is None else f"{s['mean_ms']:.2f} / {s['p95_ms']:.2f}")
            stages.append([name, mode, *stage_cells])
        for transport, measurement in model['zmq'].items():
            row = [name, transport.upper(), *latency_row(measurement['latency'])]
            if extended:
                row.append(number(measurement['wire_request_bytes']['mean'], 1))
            transports.append(row)
    table('Startup, CUDA Graph Replay, and GPU Memory',
          ['Policy', 'Build incl. prepare s', 'Prepare s', 'First call s', 'Graph build within first call s',
           'CUDA Graph mean ms', 'Graph P50 ms', 'Graph P95 ms', 'Steady GiB', 'Peak GiB'], startup)
    lines.extend(['Graph build includes the kernel’s internal warmup and recording. CUDA events time each replay '
                  'of the captured graph. Memory figures use the PyTorch CUDA allocator on the selected device.', ''])
    table('Direct Inference', ['Policy', 'RTC', *latency_headers], direct_rows)
    table('Stage Breakdown', ['Policy', 'RTC', 'Preprocess', 'H2D + RTC', 'Model infer', 'Postprocess', 'Total'], stages)
    lines.extend(['Stage cells give mean / p95 in ms from the serving policy’s host timers. '
                  'GPU work can finish during a later stage. Direct wall times synchronize the selected device. '
                  'For older policies, the model column uses the returned inference time and total uses wall time.', ''])
    table('ZMQ Transport Comparison', ['Policy', 'Transport', *latency_headers,
                                       *(['Wire request bytes (mean)'] if extended else [])], transports)
    lines.extend([f'Round trips include client encoding, serving and client decoding with a {PREFIX}-action prefix.', ''])

    resize = report['resize']
    rows = []
    for backend in ('PIL', 'CV2'):
        values = resize['backends'][backend]
        rows.append([backend, *(number(values[stage][key], 3) for stage in ('resize', 'resize_and_normalize')
                               for key in ('mean_ms', 'p95_ms'))])
    table('Image Resize PIL vs CV2', ['Backend', 'Resize mean ms', 'Resize p95 ms',
                                      'Resize + normalize mean ms', 'Resize + normalize p95 ms'], rows)
    lines.extend([f"Each backend resized the same image pair to 224 × 224 for {resize['iterations']} iterations. "
                  f"After normalization to [−1, 1], mean absolute pixel difference was "
                  f"{resize['normalized_mean_abs_diff']:.6f} and maximum was {resize['normalized_max_abs_diff']:.6f}.", ''])

    for key, title in [('parity_vs_eager_10', 'Parity against Eager 10'),
                       ('parity_vs_legacy_10', 'Parity against Triton Legacy 10')]:
        rows = []
        for name, model in models.items():
            for source, modes in (model.get(key) or {}).items():
                for mode, p in modes.items():
                    metrics = [number(p[space][metric], 6) for space in ('raw_7d', 'joint_deltas_6d')
                               for metric in ('cosine', 'mae', 'max_abs_diff')]
                    rows.append([name, source, mode, *metrics, number(p['prefix_lock_error'], 6)])
        if rows:
            table(title, ['Policy', 'Noise', 'RTC', '7D cosine', '7D MAE', '7D max abs', 'Joint Δ cosine',
                          'Joint Δ MAE', 'Joint Δ max abs', 'Prefix lock max abs'], rows)
    lines.extend(['Native sampling uses each model’s seed-7 RNG. The shared-noise control supplies identical FP32 '
                  'diffusion noise to every model. Cosines use the flattened chunk. '
                  'Joint deltas subtract the six observed joint positions. Prefix lock compares the first five '
                  'decoded commands with the supplied previous commands.', ''])
    for name, model in models.items():
        if not model.get('sweep'):
            continue
        rows = []
        for step in model['sweep']:
            self_parity = step.get('parity_vs_self_10') or step['parity_vs_kernel_10']
            for mode, measurement in step['direct'].items():
                latency = measurement['latency']
                eager = step['parity_vs_eager_10']['native_seed'][mode]
                own = self_parity['native_seed'][mode]
                rows.append([step['denoise_steps'], mode,
                             *(number(latency[k]) for k in ('mean_ms', 'p50_ms', 'p95_ms', 'hz')),
                             latency['prefix_len_30hz'], number(eager['raw_7d']['mae'], 6),
                             number(eager['joint_deltas_6d']['cosine'], 6), number(own['raw_7d']['mae'], 6),
                             number(own['joint_deltas_6d']['cosine'], 6), number(eager['prefix_lock_error'], 6)])
        table(f'Denoise Steps Pareto Sweep — {name}',
              ['Steps', 'RTC', 'Mean ms', 'P50 ms', 'P95 ms', 'Hz', 'Prefix at 30 Hz', '7D MAE vs Eager 10',
               'Joint Δ cos vs Eager 10', '7D MAE vs self 10', 'Joint Δ cos vs self 10', 'Prefix lock max abs'], rows)
    lines.extend(['Sweep parity uses native seed-7 actions. The JSON also includes shared-noise comparisons.', ''])
    if extended:
        from scripts.benchmark_panthera_round3 import append_tables
        append_tables(report, lines, table)
    return '\n'.join(lines)


def write_report(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(contents, encoding='utf-8')
        temporary.replace(path)


def input_protocol(args, obs, rtc, noise):
    return dict(warmup=args.warmup, runs=args.runs, sweep_steps=args.sweep_steps,
                eager_config=str(args.eager_config), kernel_config=str(args.kernel_config),
                fp8_config=str(args.fp8_config), seed=SEED, prefix_len=PREFIX, control_hz=30, margin_steps=2,
                instruction=obs['task_description'], state=obs['qpos'].tolist(), previous_actions=rtc['actions'].tolist(),
                image_shape=list(obs[CAMERA_KEYS[0]].shape),
                image_sha256={key: hashlib.sha256(obs[key]).hexdigest() for key in CAMERA_KEYS},
                parity_noise_shape=list(noise.shape), parity_noise_sha256=hashlib.sha256(noise).hexdigest())


def main():
    args = parse_args()
    # Serving resolves repository-relative paths in the underlying MMEngine configs here too.
    os.chdir(ROOT)
    variants = [
        ('Eager', load_benchmark_profile(args.eager_config), False),
        ('Kernel (Triton Legacy)', load_benchmark_profile(args.kernel_config, 'triton_legacy'), False),
        ('Kernel (BF16 cuBLAS)', load_benchmark_profile(args.kernel_config, 'cublas'), True),
        ('Kernel (FP8 Prefill)', load_benchmark_profile(args.fp8_config, 'fp8_prefill'), False),
        ('Kernel (FP8 Full)', load_benchmark_profile(args.fp8_config, 'fp8'), True),
    ]
    if args.round3:
        from scripts.benchmark_panthera_round3 import run_round3
        variants.extend((name, load_benchmark_profile(path, backend), True) for name, path, backend in (
            ('Kernel (MXFP8)', args.mxfp8_config, 'mxfp8'), ('Kernel (NVFP4)', args.nvfp4_config, 'nvfp4')))
        report = run_round3(args, variants)
        save_reports(args, report)
        return
    import torch
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise ValueError('This benchmark requires a CUDA device')
    if device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    torch.cuda.set_device(device)
    clear_device(device)
    obs, rtc, reference_obs = make_inputs()
    noise = reference_obs['shared_noise']['noise']
    protocol = input_protocol(args, obs, rtc, noise)
    protocol.update(device=str(device), gpu=torch.cuda.get_device_name(device), torch=str(torch.__version__),
                    cuda=torch.version.cuda)
    models = {}
    eager_reference = legacy_reference = None
    for name, profile, run_sweep in variants:
        print(f'[benchmark] Loading {name} {BASE_STEPS}', flush=True)
        models[name], reference = benchmark_policy(
            profile, device, args, obs, rtc, reference_obs, eager_reference=eager_reference,
            legacy_reference=legacy_reference, run_sweep=run_sweep)
        if profile.model == 'PI05FlowMatching':
            eager_reference = reference
        elif profile.kernel_backend == 'triton_legacy':
            legacy_reference = reference
    resize = benchmark_resize(obs)
    report = dict(protocol=protocol, models=models, resize=resize)

    save_reports(args, report)


def save_reports(args, report):
    write_report(args.output, json.dumps(report, indent=2, allow_nan=False) + '\n')
    markdown = markdown_report(report)
    write_report(args.markdown, markdown)
    if args.round3:
        args.output.with_suffix('.partial.json').unlink(missing_ok=True)
    print(markdown)
    print(f'Wrote {args.output} and {args.markdown}')


if __name__ == '__main__':
    main()
