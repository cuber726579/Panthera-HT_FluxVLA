"""Adapt Panthera's local observation files to the native FluxVLA policy."""

import os
from pathlib import Path
import time

import numpy as np


class LingBotPantheraPolicy:
    def __init__(self, args, load_model):
        import torch
        from mmengine import Config
        from fluxvla.engines import build_dataset_from_cfg
        from fluxvla.engines.runners.serving.policy import build_policy, inference_data_configs
        from fluxvla.engines.utils.sharded_checkpoint import validate_eval_checkpoint

        # The model config resolves these variables when Config.fromfile is called.
        # Both paths are local to this dedicated policy subprocess.
        os.environ['PANTHERA_NORM_STATS'] = args.statistics
        os.environ['QWEN3VL_PATH'] = args.tokenizer_root
        cfg = Config.fromfile(args.model_config)
        if args.moe_backend is not None:
            cfg.inference_model.moe_backend = args.moe_backend
        self.instruction = args.instruction
        checkpoint = Path(args.checkpoint).resolve()
        self.info = dict(loaded=load_model, checkpoint=str(checkpoint),
                         moe_backend=cfg.inference_model.moe_backend, param_dtype=args.param_dtype)
        self.policy = None
        if load_model:
            self.policy = build_policy(cfg, checkpoint, 'cuda:0',
                                       dataset_key='inference', dtype_name=args.param_dtype)
            self.info.update(self.policy.metadata)
            torch.manual_seed(args.seed)
        else:
            validate_eval_checkpoint(checkpoint)
            data_cfg, _ = inference_data_configs(cfg.inference)
            data_cfg.setdefault('model_path', args.tokenizer_root)
            self.dataset = build_dataset_from_cfg(data_cfg)

    def predict(self, path):
        with np.load(path, allow_pickle=False) as data:
            obs = {key: data[key] for key in ('cam_high', 'cam_left_wrist', 'qpos')}
            obs['task_description'] = (str(data['task_description'].item())
                                       if 'task_description' in data else self.instruction)
            seed = int(data['rng_seed'].item()) if 'rng_seed' in data else None
            if 'noise' in data:
                obs['noise'] = data['noise']
        if self.policy is None:
            batch = self.dataset(obs)
            return dict(shapes={key: list(value.shape) for key, value in batch.items()})

        started = time.monotonic()
        actions, _ = self.policy.predict_action(obs, seed=seed)
        if actions.shape != (50, 7) or not np.isfinite(actions).all():
            raise ValueError(f'Invalid Panthera action chunk: {actions.shape}')
        return dict(actions=actions.tolist(), elapsed_s=time.monotonic() - started)
