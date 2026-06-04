#!/usr/bin/env zsh
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage:
  zsh demo/run_demo.sh [device]

Examples:
  zsh demo/run_demo.sh 0        # set CUDA_VISIBLE_DEVICES=0, config device=cuda
  zsh demo/run_demo.sh cuda:1   # use torch device cuda:1
  zsh demo/run_demo.sh cpu      # run on CPU
  DEVICE=0 zsh demo/run_demo.sh

If no device is provided, demo/config/simulsense_vad.yaml is used as-is.
USAGE
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

SCRIPT_PATH=${(%):-%x}
SCRIPT_DIR=${SCRIPT_PATH:A:h}
ROOT_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
SERVER_CONFIG=${SERVER_CONFIG:-demo/config/server.yaml}
SPEECH_PROCESSOR_CONFIG=${SPEECH_PROCESSOR_CONFIG:-demo/config/simulsense_vad.yaml}
device_arg=${1:-${DEVICE:-}}
runtime_speech_config=${SPEECH_PROCESSOR_CONFIG}

export PYTHONPATH="${ROOT_DIR}/src:${ROOT_DIR}:${PYTHONPATH:-}"
export UV_CACHE_DIR="${ROOT_DIR}/.uv-cache"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/swiftst-matplotlib}"
mkdir -p "${MPLCONFIGDIR}"

cd "${ROOT_DIR}"

if [[ -n "${device_arg}" ]]; then
    case "${device_arg}" in
        cpu|cuda|cuda:*)
            runtime_device=${device_arg}
            ;;
        *)
            export CUDA_VISIBLE_DEVICES=${device_arg}
            runtime_device=cuda
            ;;
    esac

    runtime_speech_config=$(mktemp /tmp/swiftst-demo-simulsense-vad.XXXXXX.yaml)
    trap 'rm -f "${runtime_speech_config}"' EXIT
    uv run python - "${SPEECH_PROCESSOR_CONFIG}" "${runtime_speech_config}" "${runtime_device}" <<'PY'
import sys
from pathlib import Path

import yaml

source, target, device = sys.argv[1:]
with open(source, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f) or {}
config["device"] = device
Path(target).parent.mkdir(parents=True, exist_ok=True)
with open(target, "w", encoding="utf-8") as f:
    yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)
PY
    echo "Using device=${runtime_device} (config: ${runtime_speech_config})"
fi

uv run python demo/server.py \
    --server-config "${SERVER_CONFIG}" \
    --speech-processor-config "${runtime_speech_config}"
