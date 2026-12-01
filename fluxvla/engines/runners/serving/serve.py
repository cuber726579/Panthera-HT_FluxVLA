"""Launch a ZMQ server that serves a VLA model for remote inference.

Usage::

    python -m fluxvla.engines.runners.serving.serve \\
        --config configs/pi05/pi05_paligemma_libero_10_full_finetune.py \\
        --ckpt-path /path/to/checkpoint.pt \\
        --host 0.0.0.0 --port 5555
"""
from __future__ import annotations
import argparse


def parse_args():
    from mmengine import DictAction

    parser = argparse.ArgumentParser(
        description='Serve a VLA model via ZMQ for remote inference')
    parser.add_argument(
        '--config', required=True, help='Path to mmengine config file')
    parser.add_argument(
        '--ckpt-path', required=True, help='Path to model checkpoint')
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=5555)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument(
        '--dtype', choices=['bf16', 'fp16', 'fp32', 'checkpoint'],
        help="Override the selected section's mixed_precision_dtype")
    parser.add_argument(
        '--dataset-key',
        default=None,
        choices=['inference', 'eval'],
        help='Config key to load dataset pipeline from')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction,
                        help='Override config values with key=value pairs')
    return parser.parse_args()


def main():
    args = parse_args()

    from mmengine import Config

    from .policy import build_policy
    from .zmq_server import create_policy_server

    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    policy = build_policy(cfg, args.ckpt_path, args.device, args.dataset_key, args.dtype)
    server = create_policy_server(policy, args.host, args.port)
    print(f'[serve] ZMQ server starting on tcp://{args.host}:{args.port}')
    try:
        server.run()
    except KeyboardInterrupt:
        server.close()
        print('[serve] Server stopped.')


if __name__ == '__main__':
    main()
