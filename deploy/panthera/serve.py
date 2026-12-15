"""Launch the Panthera policy server in the current Python environment."""
import argparse
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit

from .config import DEFAULT_CONFIG, PI05_MODELS, ROOT, DeployConfig, PolicyEndpointConfig


def policy_overrides(policy: PolicyEndpointConfig) -> tuple[dict, dict[str, str]]:
    """MMEngine config and environment overrides shared by serving and benchmarking."""
    env = {}
    options = {}
    if policy.statistics:
        env['PANTHERA_NORM_STATS'] = policy.statistics
        options['inference.dataset.norm_stats'] = policy.statistics
    if policy.model == 'PantheraOpenWAM':
        options['inference_model.denoising_steps'] = policy.denoise_steps
        if policy.urdf_path:
            options['inference.dataset.urdf_path'] = policy.urdf_path
            options['inference.denormalize_action.urdf_path'] = policy.urdf_path
        if policy.dit_quant:
            options['inference_model.dit_quant'] = policy.dit_quant
        if policy.prompt_cache is not None or policy.tokenizer_root:
            options['inference.dataset.prompt_cache_path'] = policy.prompt_cache
        if policy.tokenizer_root:
            options['inference.dataset.tokenizer_path'] = policy.tokenizer_root
    elif policy.tokenizer_root:
        env['QWEN3VL_PATH'] = policy.tokenizer_root
    if policy.moe_backend:
        options['inference_model.moe_backend'] = policy.moe_backend
    if policy.kernel_backend:
        options['inference_model.kernel_backend'] = policy.kernel_backend
    if policy.model in PI05_MODELS:
        if policy.param_dtype == 'fp32':
            options['inference.param_dtype'] = 'fp32'
            options['inference.enable_model_dtype_cast'] = True
        if policy.tokenizer_root:
            options['inference.dataset.model_path'] = policy.tokenizer_root
            options['inference.dataset.transforms.2.model_path'] = policy.tokenizer_root
        options['inference_model.num_steps'] = policy.denoise_steps
    return options, env


def build_serve_command(policy: PolicyEndpointConfig, *, executable: str, device: str,
                        bind_host: str | None = None) -> tuple[list[str], dict[str, str]]:
    """Build the FluxVLA arguments and environment overrides without side effects."""
    if not policy.model_config or not policy.checkpoint:
        raise ValueError('policy.model_config and policy.checkpoint are required')
    options, env = policy_overrides(policy)
    endpoint = urlsplit(policy.endpoint)
    if endpoint.scheme == 'ipc' and endpoint.path:
        host = policy.endpoint
    elif endpoint.scheme == 'tcp' and endpoint.hostname and endpoint.port:
        host = bind_host or endpoint.hostname
    else:
        raise ValueError(f'Expected a TCP or IPC policy endpoint, got {policy.endpoint!r}')
    command = [executable, '-m', 'fluxvla.engines.runners.serving.serve',
               '--config', policy.model_config, '--ckpt-path', policy.checkpoint,
               '--dataset-key', 'inference', '--device', device, '--dtype', policy.param_dtype,
               '--host', host, '--port', str(endpoint.port or 5555)]
    if options:
        command.extend(['--cfg-options', *(f'{key}={value}' for key, value in options.items())])
    return command, env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument('profile', nargs='?', type=Path, metavar='profile.yaml')
    profile.add_argument('--config', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--set', dest='overrides', action='append', default=[], metavar='SECTION.KEY=VALUE')
    args = parser.parse_args()
    try:
        policy = DeployConfig.load_policy(args.config or args.profile or DEFAULT_CONFIG, args.overrides)
        command, env = build_serve_command(policy, executable=sys.executable, device=args.device,
                                          bind_host=os.environ.get('POLICY_BIND_HOST'))
    except ValueError as exc:
        parser.error(str(exc))
    os.environ.update(env)
    # Model configs may themselves contain repository-relative asset paths.
    os.chdir(ROOT)
    os.execv(command[0], command)


if __name__ == '__main__':
    main()
