#!/usr/bin/env zsh
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  zsh src/analysis/run_metricx_eval.sh <result_root> [device]
  zsh src/analysis/run_metricx_eval.sh <result_root> <source_file> [device]

OmniSTEval example:
  zsh src/analysis/run_metricx_eval.sh \
    exp_results/policy_compare/acl6060/en-de/InfiniSST_reproduce \
    0

Offline SimulEval example:
  zsh src/analysis/run_metricx_eval.sh \
    'exp_results/train_stage_compare/en-de/offline' \
    data/acl6060_src_text.txt \
    0

By default, the script infers <src_lang>-<tgt_lang> from result_root and reads:
  data/evaluation_data/<src_lang>-<tgt_lang>/<eval_data>/src_segments.txt
Pass source_file explicitly for offline instances.log results.

The script recursively scores OmniSTEval longform outputs and SimulEval
offline outputs containing instances.log. MetricX-24's
raw [0, 25] error score is negated before it is stored, so the resulting
MetricX-24 score is in [-25, 0] and higher is better.

Environment overrides:
  METRICX_PYTHON=.metricx-venv/bin/python
  METRICX_REPO=MetricX
  MAIN_VENV=.venv
  METRICX_SOURCE_SENTENCES_FILE=/path/to/src_segments.txt
  METRICX_SRC_LANG=en
  METRICX_TGT_LANG=zh
  METRICX_EVAL_DATA=auto  # or stream_eval_acl / stream_mcif / stream_mustc
  METRICX_MODEL=google/metricx-24-hybrid-xxl-v2p6-bfloat16
  METRICX_TOKENIZER=google/mt5-xl
  METRICX_BATCH_SIZE=1
  METRICX_MAX_INPUT_LENGTH=1536
  FORCE=1
EOF
}

if [[ $# -eq 0 || "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

if [[ $# -lt 1 || $# -gt 3 ]]; then
    usage
    exit 2
fi

SCRIPT_PATH=${(%):-%x}
SCRIPT_DIR=${SCRIPT_PATH:A:h}
ROOT_PATH=$(cd "${SCRIPT_DIR}/../.." && pwd)

resolve_path() {
    local value=$1
    local combined
    if [[ "${value}" = /* ]]; then
        print -r -- "${value:A}"
    else
        combined="${ROOT_PATH}/${value}"
        print -r -- "${combined:A}"
    fi
}

# Do not use zsh's :A modifier for virtual-environment executables: it follows
# bin/python's symlink to the base interpreter and bypasses pyvenv.cfg.
resolve_executable_path() {
    local value=$1
    local combined
    if [[ "${value}" = /* ]]; then
        print -r -- "${value}"
    else
        combined="${ROOT_PATH}/${value}"
        print -r -- "${combined:a}"
    fi
}

result_root=$(resolve_path "$1")

# Preserve the old <result_root> <source_file> [device] form while making the
# source argument optional for normal use.
legacy_source=
if [[ $# -eq 3 ]]; then
    legacy_source=$2
    device=$3
elif [[ $# -eq 2 ]]; then
    case "$2" in
        cpu|cuda|cuda:*|<->)
            device=$2
            ;;
        *)
            legacy_source=$2
            device=cuda
            ;;
    esac
else
    device=cuda
fi

if [[ ! -d "${result_root}" ]]; then
    echo "Result root does not exist: ${result_root}" >&2
    exit 1
fi
infer_lang_pair() {
    local path=$1
    local -a parts
    parts=("${(@s:/:)path}")

    local part
    for part in "${parts[@]}"; do
        if [[ "${part}" == *-* && -d "${ROOT_PATH}/data/evaluation_data/${part}" ]]; then
            echo "${part}"
            return 0
        fi
    done
    return 1
}

source_override=${METRICX_SOURCE_SENTENCES_FILE:-${legacy_source}}
eval_data=${METRICX_EVAL_DATA:-auto}
source_sentences_file=
if [[ -n "${source_override}" ]]; then
    source_sentences_file=$(resolve_path "${source_override}")
else
    lang_pair=$(infer_lang_pair "${result_root}" || true)
    src_lang=${METRICX_SRC_LANG:-}
    tgt_lang=${METRICX_TGT_LANG:-}
    if [[ -z "${src_lang}" || -z "${tgt_lang}" ]]; then
        if [[ -z "${lang_pair}" ]]; then
            source_sentences_file=
        else
            src_lang=${src_lang:-${lang_pair%%-*}}
            tgt_lang=${tgt_lang:-${lang_pair#*-}}
        fi
    fi
    # In auto mode Python resolves each output using language pair and segment
    # count. Only construct a single path when a concrete dataset was forced.
    if [[ "${eval_data}" != auto && -n "${src_lang}" && -n "${tgt_lang}" ]]; then
        source_sentences_file=${ROOT_PATH}/data/evaluation_data/${src_lang}-${tgt_lang}/${eval_data}/src_segments.txt
        source_sentences_file=${source_sentences_file:A}
    fi
fi

if [[ -n "${source_sentences_file}" && ! -f "${source_sentences_file}" ]]; then
    echo "Source sentences file does not exist: ${source_sentences_file}" >&2
    exit 1
fi

metricx_python=${METRICX_PYTHON:-${ROOT_PATH}/.metricx-venv/bin/python}
metricx_repo=${METRICX_REPO:-${ROOT_PATH}/MetricX}
main_venv=${MAIN_VENV:-${ROOT_PATH}/.venv}
metricx_python=$(resolve_executable_path "${metricx_python}")
metricx_repo=$(resolve_path "${metricx_repo}")
main_venv=$(resolve_path "${main_venv}")

if [[ ! -x "${metricx_python}" ]]; then
    echo "MetricX Python environment not found: ${metricx_python}" >&2
    echo "Run bash scripts/setup_metricx_env.sh or set METRICX_PYTHON." >&2
    exit 1
fi
if [[ ! -f "${metricx_repo}/metricx24/models.py" ]]; then
    echo "Official MetricX checkout not found: ${metricx_repo}" >&2
    echo "Run bash scripts/setup_metricx_env.sh or set METRICX_REPO." >&2
    exit 1
fi

case "${device}" in
    cpu)
        export CUDA_VISIBLE_DEVICES=""
        runtime_device=cpu
        ;;
    <->)
        export CUDA_VISIBLE_DEVICES=${device}
        runtime_device=cuda
        ;;
    cuda|cuda:*)
        runtime_device=${device}
        ;;
    *)
        echo "Unsupported device '${device}'. Use cpu, a GPU id, cuda, or cuda:<id>." >&2
        exit 2
        ;;
esac

force=${FORCE:-0}
case "${(L)force}" in
    1|true|yes|y)
        force_args=(--force)
        ;;
    0|false|no|n)
        force_args=()
        ;;
    *)
        echo "Unsupported FORCE='${force}'. Use 1 or 0." >&2
        exit 2
        ;;
esac

model=${METRICX_MODEL:-google/metricx-24-hybrid-xxl-v2p6-bfloat16}
tokenizer=${METRICX_TOKENIZER:-google/mt5-xl}
batch_size=${METRICX_BATCH_SIZE:-1}
max_input_length=${METRICX_MAX_INPUT_LENGTH:-1536}

echo "MetricX-24 reference-based evaluation"
echo "result_root=${result_root}"
if [[ -n "${source_sentences_file}" ]]; then
    echo "source_sentences_file=${source_sentences_file}"
    source_args=("${source_sentences_file}")
else
    echo "source_sentences_file=auto (per OmniSTEval output)"
    source_args=()
fi
echo "model=${model}"
echo "device=${runtime_device}, batch_size=${batch_size}, max_input_length=${max_input_length}"

# Keep the MetricX environment's pinned Transformers ahead of the main
# environment. setup_metricx_env.sh installs transformers==4.30.2 here and
# exposes the main environment through a .pth file for shared packages such as
# Torch. A newer Transformers is incompatible with MetricX's copied MT5
# attention implementation.
metricx_site_packages=$("${metricx_python}" -c \
    'import site; print(site.getsitepackages()[0])')
if [[ -x "${main_venv}/bin/python" ]]; then
    main_site_packages=$("${main_venv}/bin/python" -c \
        'import site; print(site.getsitepackages()[0])')
    export PYTHONPATH=${metricx_repo}:${metricx_site_packages}:${main_site_packages}:${PYTHONPATH:-}
else
    export PYTHONPATH=${metricx_repo}:${metricx_site_packages}:${PYTHONPATH:-}
fi
echo "metricx_python=${metricx_python}"
"${metricx_python}" "${ROOT_PATH}/src/stream_eval/metricx_eval.py" \
    "${result_root}" \
    "${(@)source_args}" \
    --evaluation-data-root "${ROOT_PATH}/data/evaluation_data" \
    --eval-data "${eval_data}" \
    --metricx-repo "${metricx_repo}" \
    --model "${model}" \
    --tokenizer "${tokenizer}" \
    --batch-size "${batch_size}" \
    --max-input-length "${max_input_length}" \
    --device "${runtime_device}" \
    "${(@)force_args}"
