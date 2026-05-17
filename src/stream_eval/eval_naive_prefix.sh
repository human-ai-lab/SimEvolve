#!/usr/bin/env zsh
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  zsh src/stream_eval/eval_naive_prefix.sh <src_lang> <tgt_lang> <device> <eval_data_name> [checkpoint] [output_name]

Example:
  zsh src/stream_eval/eval_naive_prefix.sh en zh 0 stream_eval_acl checkpoints/covost/st_backbone_covost/ws_2.f3820fc3/checkpoints/step_6000

Environment overrides are the same as eval_naive_dialogue.sh. BASE_CONFIG
defaults to src/stream_eval/config/naive_processor_prefix.yaml, and
PROCESSOR_NAME defaults to SwiftST-naive-prefix.
EOF
}

if [[ $# -lt 4 ]]; then
    usage
    exit 2
fi

SCRIPT_PATH=${(%):-%x}
SCRIPT_DIR=${SCRIPT_PATH:A:h}

export BASE_CONFIG=${BASE_CONFIG:-${SCRIPT_DIR}/config/naive_processor_prefix.yaml}
export PROCESSOR_NAME=${PROCESSOR_NAME:-SwiftST-naive-prefix}

if [[ $# -lt 6 && -z "${6:-}" ]]; then
    export OUTPUT_SUFFIX=${OUTPUT_SUFFIX:-prefix}
fi

if [[ $# -lt 6 && -n "${OUTPUT_SUFFIX:-}" ]]; then
    chunk_size=${CHUNK_SIZE:-0.3}
    exec zsh "${SCRIPT_DIR}/eval_naive_dialogue.sh" "$1" "$2" "$3" "$4" "${5:-${CKPT_PATH:-}}" "chunk${chunk_size}-${OUTPUT_SUFFIX}"
fi

exec zsh "${SCRIPT_DIR}/eval_naive_dialogue.sh" "$@"
