"""Replay RoboTwin observations and LingBot reference tensors on CUDA."""
import argparse
import hashlib
import json
import time
from contextlib import ExitStack
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from mmengine import Config, DictAction
from safetensors.torch import load_file

from fluxvla.engines.runners.robotwin_eval_runner import (ROBOTWIN_CAMERA_KEYS,
                                                          LocalFluxVLAPolicy,
                                                          _build_observation)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_observation(path):
    with np.load(path, allow_pickle=False) as sample:
        cameras = {
            source: {
                'rgb': sample[name]
            }
            for name, source in ROBOTWIN_CAMERA_KEYS
        }
        return dict(
            observation=cameras,
            joint_action=dict(vector=sample['qpos'])), str(
                sample['instruction'])


def timed(callback):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = callback()
    torch.cuda.synchronize()
    return result, 1000 * (time.perf_counter() - start)


def benchmark(policy, observation, instruction, repeats):
    """Time prediction through the policy's CPU observation and action API."""
    model_times = []
    sample = policy.vla.predict_action

    def measure_model(**batch):
        output, elapsed = timed(lambda: sample(**batch))
        model_times.append(elapsed)
        return output

    def describe(values):
        return dict(
            first_ms=values[0],
            p50_ms=float(np.median(values[2:])),
            p95_ms=float(np.percentile(values[2:], 95)),
            warm_samples_ms=values[2:])

    torch.cuda.reset_peak_memory_stats()
    with patch.object(policy.vla, 'predict_action', measure_model):
        total = [
            timed(lambda: policy.predict(observation, instruction))[1]
            for _ in range(repeats + 2)
        ]
    return dict(
        model=describe(model_times),
        end_to_end=describe(total),
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30)


def differences(actual, expected):
    actual = actual.detach().cpu()
    if actual.shape != expected.shape:
        raise ValueError(f'Shape mismatch: {actual.shape} / {expected.shape}')
    if not expected.is_floating_point():
        if actual.dtype != expected.dtype:
            raise ValueError(
                f'Discrete dtype mismatch: {actual.dtype} / {expected.dtype}')
        return (actual != expected).float()
    return (actual.float() - expected.float()).abs()


def compare_sample(policy, fixture, limits):
    observation, instruction = read_observation(fixture)
    key = fixture.stem.removeprefix('obs')
    ref_path = fixture.with_name(f'ref{key}.safetensors')
    ref = load_file(str(ref_path))
    values = policy.dataset(_build_observation(observation, instruction))
    captured = {('state' if k == 'states' else k): t
                for k, t in values.items()}
    model = policy.vla.model
    embed_prefix, velocity = model.embed_prefix, model.velocity

    cache_path = fixture.with_name(f'prefix_cache{key}.safetensors')
    cache_reference = load_file(
        str(cache_path)) if cache_path.is_file() else {}
    cache_errors = {}

    def compare_cache(name, actual):
        cache_errors[name] = differences(actual,
                                         cache_reference[name]).max().item()

    def capture_prefix(*args):
        out = embed_prefix(*args)
        captured.update(prefix=out[0], prefix_ids=out[2])
        if cache_reference:
            compare_cache('visual_mask', out[3])
            for i, features in enumerate(out[4]):
                compare_cache(f'deepstack_{i}', features)
        return out

    def capture_velocity(*args):
        out = velocity(*args)
        captured.setdefault('velocity', out)
        return out

    layers_forward = model.qwenvl_with_expert.layers_forward

    def capture_cache(*args, **kwargs):
        result = layers_forward(*args, **kwargs)
        if kwargs.get('timestep') is None:
            for i, (keys, values) in enumerate(kwargs['cache']):
                compare_cache(f'layer_{i}_key_states', keys)
                compare_cache(f'layer_{i}_value_states', values)
        return result

    with ExitStack() as hooks:
        hooks.enter_context(
            patch.object(model, 'embed_prefix', capture_prefix))
        hooks.enter_context(patch.object(model, 'velocity', capture_velocity))
        if cache_reference:
            hooks.enter_context(
                patch.object(model.qwenvl_with_expert, 'layers_forward',
                             capture_cache))
        actions = policy.vla.predict_action(
            **values, noise=ref['noise'].to(policy.device))
    captured['normalized'] = actions
    physical = policy.denormalize_action(
        dict(action=actions.float().cpu().numpy()))
    captured['action'] = torch.from_numpy(physical)[None]
    max_errors = {}
    thresholds = dict(
        prefix='prefix_embedding_atol',
        velocity='first_velocity_atol',
        normalized='normalized_atol',
        action='joint_target_atol')
    for name, actual in captured.items():
        error = differences(actual, ref[name])
        default = 'preprocessed_float_atol' if actual.is_floating_point(
        ) else 'discrete_atol'
        threshold = limits[thresholds.get(name, default)]
        maximum = error.max().item()
        max_errors[name] = dict(
            max_abs=maximum, atol=threshold, passed=maximum <= threshold)
    result = dict(
        instruction=instruction,
        fixture_sha256=sha256(fixture),
        reference_sha256=sha256(ref_path),
        tensors=max_errors,
        action_max_abs_per_channel=differences(captured['action'],
                                               ref['action']).amax(
                                                   (0, 1)).tolist())
    if cache_reference:
        if cache_errors.keys() != cache_reference.keys():
            raise ValueError(
                'Reference and native prefix caches contain different layers')
        for name, value in cache_errors.items():
            threshold = limits['discrete_atol' if name ==
                               'visual_mask' else 'prefix_embedding_atol']
            max_errors[name] = dict(
                max_abs=value, atol=threshold, passed=value <= threshold)
        result['prefix_cache_sha256'] = sha256(cache_path)
    compiled = fixture.with_name(f'compiled{key}.safetensors')
    if compiled.is_file():
        targets = load_file(str(compiled))
        result['compiled_reference_sha256'] = sha256(compiled)
        result['compiled_vs_eager_max_abs'] = {
            k: differences(t, ref[k]).max().item()
            for k, t in targets.items()
        }
        result['native_vs_compiled_max_abs'] = {
            k: differences(captured[k], t).max().item()
            for k, t in targets.items()
        }
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--config',
        type=Path,
        default=Path(__file__).resolve().parents[1] /
        'configs/lingbot_vla_v2/lingbot_vla_v2_robotwin_panthera_inference.py')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--fixtures', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument(
        '--base-smoke',
        action='store_true',
        help='Check shape and finiteness only.')
    parser.add_argument(
        '--benchmark-runs',
        type=int,
        default=0,
        help='Warm timed calls, after two initial calls.')
    args = parser.parse_args()
    cfg = Config.fromfile(str(args.config))
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    opts = cfg.eval
    policy = LocalFluxVLAPolicy(
        cfg,
        str(args.checkpoint),
        opts.dataset,
        opts.denormalize_action,
        eval_chunk_size=opts.eval_chunk_size,
        unnorm_key=opts.unnorm_key,
        mixed_precision_dtype=opts.mixed_precision_dtype,
        enable_mixed_precision_training=opts.enable_mixed_precision_training,
        enable_model_dtype_cast=opts.get('enable_model_dtype_cast', False),
        norm_stats_path=opts.get('norm_stats_path'))
    paths = sorted(args.fixtures.glob('obs*.npz'))
    if not paths or (not args.base_smoke and len(paths) < 3):
        raise ValueError(
            'Expected obs*.npz fixtures (at least three for the parity check)')
    decoder = policy.vla.model.qwenvl_with_expert.qwen_expert.model
    if policy.norm_stats_path is not None:
        stats_sha256 = sha256(Path(policy.norm_stats_path))
    else:
        stats_json = json.dumps(
            policy.vla.norm_stats, sort_keys=True, separators=(',', ':'))
        stats_sha256 = hashlib.sha256(stats_json.encode('utf-8')).hexdigest()
    report = dict(
        checkpoint=str(args.checkpoint.resolve()),
        checkpoint_index_sha256=sha256(args.checkpoint /
                                       'model.safetensors.index.json')
        if args.checkpoint.is_dir() else None,
        shards=policy.checkpoint_report,
        model_backend=decoder.layers[0].mlp.backend,
        gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        versions={
            p: version(p)
            for p in ('torch', 'transformers', 'triton', 'flash-attn')
        },
        lingbotvla_installed=find_spec('lingbotvla') is not None,
        stats_sha256=stats_sha256,
        processor_sha256={
            p.name: sha256(p)
            for p in sorted(
                Path(cfg.inference_model.processor_path).glob('*.json'))
            if p.name != 'model.safetensors.index.json'
        })
    observation, instruction = read_observation(paths[0])
    if args.benchmark_runs:
        if args.benchmark_runs < 2:
            raise ValueError('At least two warm calls required')
        report['benchmark'] = benchmark(policy, observation, instruction,
                                        args.benchmark_runs)
    if args.base_smoke:
        action = policy.predict(observation, instruction)
        report.update(
            shape=list(action.shape),
            passed=action.shape == (50, 14)
            and bool(np.isfinite(action).all()))
    else:
        limits = json.loads((args.fixtures / 'tolerance.json').read_text())
        samples = [compare_sample(policy, p, limits) for p in paths]
        report.update(
            samples=samples,
            passed=all(t['passed'] for s in samples
                       for t in s['tensors'].values()))
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    if not report['passed']:
        raise SystemExit(f'Failed validation; see {args.output}')


if __name__ == '__main__':
    main()
