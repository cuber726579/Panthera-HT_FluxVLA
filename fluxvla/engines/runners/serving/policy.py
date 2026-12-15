"""Build the configured inference pipeline shared by both native ZMQ services."""
from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .zmq_protocol import inference_reuse_options


def _as_numpy(tensor: torch.Tensor) -> np.ndarray:
    if tensor.dtype == torch.bfloat16:
        tensor = tensor.float()
    return tensor.detach().cpu().numpy()


@contextmanager
def _request_rng(seed, device):
    if seed is None:
        yield
        return

    seed = int(np.asarray(seed).item())
    devices = [device] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.default_generator.manual_seed(seed)
        if devices:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        yield


def select_dataset(cfg, dataset_key=None):
    if dataset_key is not None:
        return dataset_key
    for key in ('inference', 'eval'):
        section = cfg.get(key, {})
        if 'dataset' in section or 'policy_factory' in section:
            return key
    return None


def inference_data_configs(section):
    """Apply the section's norm_type to transforms that declare this option."""
    dataset_cfg = dict(section.dataset)
    action_cfg = dict(section.get('denormalize_action', {}))
    if 'norm_type' in section:
        def resolve(transform):
            if isinstance(transform, dict) and 'norm_type' in transform:
                return dict(transform, norm_type=section.norm_type)
            return transform

        if 'transforms' in dataset_cfg:
            dataset_cfg['transforms'] = [resolve(t) for t in dataset_cfg['transforms']]
        action_cfg = resolve(action_cfg)
    return dataset_cfg, action_cfg


def build_policy(cfg, ckpt_path, device, dataset_key=None, dtype_name=None):
    from fluxvla.engines import build_vla_from_cfg
    from fluxvla.engines.utils.sharded_checkpoint import (
        load_sharded_checkpoint, load_single_checkpoint, validate_eval_checkpoint)
    from fluxvla.engines.utils.name_map import str_to_dtype
    from fluxvla.engines.utils.torch_utils import \
        configure_inference_attention_defaults

    configure_inference_attention_defaults()

    dataset_key = select_dataset(cfg, dataset_key)
    section = cfg[dataset_key] if dataset_key else {}
    if section.get('policy_factory'):
        # External evaluation frameworks may own their checkpoint format and Python runtime.
        from mmengine.utils import get_object_from_string
        factory = get_object_from_string(section.policy_factory)
        if not callable(factory):
            raise ValueError(f'Invalid policy factory {section.policy_factory}')
        return factory(section, Path(ckpt_path).expanduser().resolve(strict=True), device)
    cast_model = section.get('enable_model_dtype_cast', False)
    default_dtype = section.get('mixed_precision_dtype', 'bf16') if cast_model else 'bf16'
    preserve_checkpoint = section.get('param_dtype') == 'checkpoint' or dtype_name == 'checkpoint'
    if preserve_checkpoint:
        cast_model = False
    dtype = str_to_dtype(default_dtype if dtype_name == 'checkpoint' else dtype_name or default_dtype)
    device = torch.device(device)
    if device.type == 'cuda' and device.index is not None:
        torch.cuda.set_device(device)

    print('[serve] Building VLA model from config ...')
    model_cfg = cfg.get('inference_model', cfg.get('model'))
    construction = nullcontext()
    if preserve_checkpoint:
        from accelerate import init_empty_weights
        construction = init_empty_weights(include_buffers=False)
    with construction:
        vla = build_vla_from_cfg(model_cfg)
    has_prepare = callable(getattr(vla, 'prepare_for_inference', None))

    ckpt_path = Path(ckpt_path).expanduser().resolve()
    validate_eval_checkpoint(ckpt_path)
    print(f'[serve] Loading checkpoint: {ckpt_path}')
    metadata = dict(checkpoint_dir=str(ckpt_path), model=type(vla).__name__,
                    config_path=str(Path(cfg.filename).resolve()))
    if ckpt_path.is_dir():
        # Place meta-initialized weights shard by shard to limit host RAM.
        report = load_sharded_checkpoint(vla, ckpt_path, device=device,
                                         dtype=dtype if cast_model else None)
        metadata.update(
            shards=len(report),
            loaded_tensors=sum(shard['loaded'] for shard in report.values()),
            skipped_training_tensors=sum(shard['skipped'] for shard in report.values()))
    else:
        single_safetensors = ckpt_path.suffix == '.safetensors'
        if single_safetensors:
            load_device = (str(device) if preserve_checkpoint and not has_prepare
                           and device.type == 'cuda' else 'cpu')
            checkpoint = load_file(str(ckpt_path), device=load_device)
        else:
            checkpoint = torch.load(ckpt_path, map_location='cpu')
        if isinstance(checkpoint, dict) and 'model' in checkpoint:
            checkpoint = checkpoint['model']
        if preserve_checkpoint or (has_prepare and single_safetensors):
            vla.load_state_dict(checkpoint, strict=True, assign=True)
        else:
            load_single_checkpoint(vla, checkpoint)
        del checkpoint

    default_stats = str(ckpt_path.parent.parent / 'dataset_statistics.json')
    data_stats = section.get('dataset', {}).get('norm_stats', default_stats)
    if isinstance(data_stats, dict):
        vla.norm_stats = data_stats
    elif data_stats and Path(data_stats).suffix.lower() == '.json' and os.path.isfile(data_stats):
        with open(data_stats, encoding='utf-8') as f:
            vla.norm_stats = json.load(f)
        print(f'[serve] Loaded norm_stats from {data_stats}')

    from fluxvla.engines import (build_dataset_from_cfg,
                                 build_transform_from_cfg)

    dataset = None
    denormalize_action = None
    task_suite_name = ''
    if dataset_key:
        dataset_cfg, denorm_cfg = inference_data_configs(section)
        dataset_cfg.setdefault('norm_stats', data_stats)
        ds_type = dataset_cfg.get('type', '')
        if ds_type == 'PrivateInferenceDataset':
            dataset_cfg.setdefault('output_device', str(device))
        if 'Libero' not in ds_type and ds_type != 'PantheraOpenWAMInputs':
            dataset_cfg.setdefault('model_path', str(ckpt_path.parent.parent))
        if 'task_suite_name' not in dataset_cfg and 'Libero' in ds_type:
            if 'task_suite_name' in section:
                dataset_cfg['task_suite_name'] = section.task_suite_name
        dataset = build_dataset_from_cfg(dataset_cfg)
        print(f'[serve] Dataset pipeline built from '
              f'cfg.{dataset_key}.dataset')

        if 'denormalize_action' in section:
            denorm_cfg.setdefault('norm_stats', data_stats)
            denormalize_action = build_transform_from_cfg(denorm_cfg)
            print('[serve] Denormalize action transform built')
        task_suite_name = section.get('task_suite_name', '')
    else:
        print('[serve] WARNING: No dataset pipeline found in config.')

    return InferencePolicy(vla, dataset, denormalize_action, task_suite_name,
                           device, dtype, dtype if cast_model else None, metadata)


class InferencePolicy:
    """Run one observation through the configured dataset, model and action decoder."""

    def __init__(self, vla, dataset, denormalize_action, task_suite_name,
                 device, mixed_precision_dtype, model_dtype, metadata):
        self.device = torch.device(device)
        self.vla = vla.eval().requires_grad_(False)
        has_prepare = callable(getattr(self.vla, 'prepare_for_inference', None))
        if not has_prepare:
            self.vla = self.vla.to(device=self.device, dtype=model_dtype)
        # The preparation hook can release eager parameters to the meta device.
        self.metadata = dict(metadata or {})
        self.metadata['parameter_dtypes'] = sorted({
            str(param.dtype).removeprefix('torch.') for param in self.vla.parameters()
            if param.is_floating_point() and param.device.type != 'meta'
        })
        if has_prepare:
            if model_dtype is not None:
                self.vla = self.vla.to(dtype=model_dtype)
            self.vla.prepare_for_inference(self.device)
        self.dataset = dataset
        if (type(self.vla).__name__ == 'PI05FlowMatchingRTCInference' and model_dtype is None
                and self.dataset is not None and hasattr(self.dataset, '_prefer_nhwc_bf16')):
            self.dataset._prefer_nhwc_bf16 = True
        self.denormalize_action = denormalize_action
        self.task_suite_name = task_suite_name
        self.mixed_precision_dtype = mixed_precision_dtype
        self.model_dtype = model_dtype
        self.last_timings: dict[str, float] = {}

    def predict_action(self, obs, unnorm_key='', *, seed=None, stateless=False, rtc=None,
                       reuse_vision: bool = False, reuse_prefill: bool = False):
        reuse = inference_reuse_options(rtc, reuse_vision, reuse_prefill)
        if rtc is not None:
            method = rtc.get('config', {}).get('method', 'none')
            prefix = rtc.get('prefix_len', 0)
            if method == 'none' or prefix == 0:
                rtc = None
            elif method not in ('prefix', 'guidance') or type(prefix) is not int or not 0 < prefix <= len(rtc['actions']):
                raise ValueError('Invalid RTC method or prefix length')
        # VJP must also materialize ordinary (non-inference) dataset inputs,
        # since autograd saves some of them for the denoiser's backward pass.
        use_vjp = bool(rtc and rtc['config'].get('use_vjp'))
        context = torch.inference_mode(False) if use_vjp else nullcontext()
        with context:
            return self._predict(obs, unnorm_key, seed, stateless, rtc, reuse)

    def _predict(self, obs, unnorm_key, seed, stateless, rtc, reuse):
        start = time.perf_counter()
        if seed is None:
            seed = obs.get('rng_seed')
        denormalize_context = {}
        if isinstance(obs, dict) and obs.get('qpos') is not None:
            denormalize_context['state'] = np.asarray(
                obs['qpos'], dtype=np.float32).copy()

        if (self.dataset is not None and reuse.get('reuse_prefill') and not stateless
                and type(self.vla).__name__ == 'PI05FlowMatchingRTCInference'
                and getattr(self.vla, '_cached_prefill_bucket', None) is not None
                and getattr(self.denormalize_action, 'rtc_state_space', 'model') == 'raw'
                and 'state' in denormalize_context):
            # Both RTC action encoding and delta decoding use this request's raw qpos.
            # The decoder already owns the language, vision and rotary inputs on device.
            batch = {}
        elif self.dataset is not None:
            result = self.dataset(obs)
            batch = result[0] if isinstance(result, tuple) else result
            if 'state' not in denormalize_context:
                raw_state = getattr(self.dataset, 'last_raw_state', None)
                if raw_state is not None:
                    denormalize_context['state'] = np.asarray(
                        raw_state, dtype=np.float32).copy()
        else:
            batch = obs
        if unnorm_key:
            batch['unnorm_key'] = unnorm_key
        if stateless:
            batch['reset_history'] = True
        if stateless or (seed is not None and getattr(self.vla, 'uses_request_seed', False)):
            batch['seed'] = seed
        if 'noise' in obs:
            batch['noise'] = torch.as_tensor(obs['noise'])
        if reuse:
            batch = dict(batch, **reuse)

        infer_start = time.perf_counter()
        autocast_enabled = (
            self.device.type == 'cuda'
            and self.mixed_precision_dtype in {torch.bfloat16, torch.float16})
        with torch.no_grad(), torch.autocast(
                self.device.type, dtype=self.mixed_precision_dtype, enabled=autocast_enabled):
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    dtype = self.model_dtype if v.is_floating_point() else None
                    if v.device != self.device or (dtype is not None and v.dtype != dtype):
                        batch[k] = v.to(device=self.device, dtype=dtype)
            if rtc is not None:
                decoder = self.denormalize_action
                if getattr(decoder, 'rtc_state_space', 'model') == 'raw':
                    previous = decoder.normalize_actions(
                        rtc['actions'], denormalize_context.get('state'),
                        max_action_dim=self.vla.max_action_dim)
                else:
                    previous = decoder.normalize_actions(
                        rtc['actions'], _as_numpy(batch['states'][0]))
                batch.update(prev_actions=previous.to(self.device),
                             prefix_len=rtc['prefix_len'], rtc_config=rtc['config'])
            placement_end = time.perf_counter()
            with _request_rng(seed, self.device):
                model_start = time.perf_counter()
                actions = self.vla.predict_action(**batch)
                model_end = time.perf_counter()
        infer_end = time.perf_counter()
        infer_time = infer_end - infer_start

        actions = _as_numpy(actions)
        if self.denormalize_action is not None:
            if 'states' in batch:
                denormalize_context['model_state'] = batch['states']
            d = self.denormalize_action(
                dict(action=actions, task_suite_name=self.task_suite_name,
                     **denormalize_context))
            actions = np.asarray(d, dtype=np.float32)

        end = time.perf_counter()
        self.last_timings = dict(
            preprocess_s=infer_start - start,
            h2d_and_rtc_s=placement_end - infer_start,
            model_infer_s=model_end - model_start,
            infer_s=infer_time,  # Includes placement, RTC and the request RNG context.
            postprocess_s=end - infer_end,
            total_s=end - start)
        return actions, infer_time
