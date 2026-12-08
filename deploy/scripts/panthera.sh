#!/usr/bin/env bash
set -eu

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"

cmd="${1-check}"

setup_logging() {
    local log_dir="$repo_root/deploy/runs/logs"
    mkdir -p "$log_dir"
    local log_file="$log_dir/$(date +%Y%m%d_%H%M%S)_${cmd}_$$.log"
    export PYTHONUNBUFFERED=1
    exec > >(tee -i "$log_file") 2>&1
    printf '[%s] cmd: %s %s\n' "$(date '+%F %T')" "$0" "${*:-$cmd}"
    printf '[%s] log: %s\n' "$(date '+%F %T')" "$log_file"
}

default_python() {
    local python="$HOME/miniconda/envs/$1/bin/python"
    if [[ ! -x "$python" ]]; then
        python="$HOME/miniconda3/envs/$1/bin/python"
    fi
    printf '%s\n' "$python"
}

case "$cmd" in
    serve)
        setup_logging "$@"
        shift
        exec "${FLUXVLA_PYTHON:-$(default_python fluxvla)}" -m deploy.panthera.serve "$@" ;;
    check|dry-run|rollout|teleop|dagger)
        setup_logging "$@"
        exec "${PANTHERA_PYTHON:-$(default_python panthera)}" -m deploy.panthera.runner "$@" ;;
    -h|--help)
        exec "${PANTHERA_PYTHON:-$(default_python panthera)}" -m deploy.panthera.runner "$@" ;;
    *)
        echo "Usage: $0 {serve|check|dry-run|rollout|teleop|dagger} [--config profile.yaml] [--set section.key=val]" >&2
        exit 2 ;;
esac
