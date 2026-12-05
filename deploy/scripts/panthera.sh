#!/usr/bin/env bash
set -eu

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"

default_python() {
    local python="$HOME/miniconda/envs/$1/bin/python"
    if [[ ! -x "$python" ]]; then
        python="$HOME/miniconda3/envs/$1/bin/python"
    fi
    printf '%s\n' "$python"
}

case "${1-check}" in
    serve)
        shift
        exec "${FLUXVLA_PYTHON:-$(default_python fluxvla)}" -m deploy.panthera.serve "$@" ;;
    check|dry-run|rollout|-h|--help)
        exec "${PANTHERA_PYTHON:-$(default_python panthera)}" -m deploy.panthera.runner "$@" ;;
    *)
        echo "Usage: $0 {serve|check|dry-run|rollout} [--config profile.yaml] [--set section.key=val]" >&2
        exit 2 ;;
esac
