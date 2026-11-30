#!/usr/bin/env bash
set -eu

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"

case "${1-check}" in
    serve)
        shift
        exec "${FLUXVLA_PYTHON:-$HOME/miniconda/envs/fluxvla/bin/python}" -m deploy.panthera.serve "$@" ;;
    check|dry-run|rollout|-h|--help)
        exec "${PANTHERA_PYTHON:-$HOME/miniconda/envs/panthera/bin/python}" -m deploy.panthera.runner "$@" ;;
    *)
        echo "Usage: $0 {serve|check|dry-run|rollout} [--config profile.yaml] [--set section.key=val]" >&2
        exit 2 ;;
esac
