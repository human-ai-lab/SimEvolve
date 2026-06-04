#!/usr/bin/env zsh
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  zsh src/analysis/run_analysis.sh [lang_pair ...]

Examples:
  zsh src/analysis/run_analysis.sh
  zsh src/analysis/run_analysis.sh en-de en-ja en-zh
  RUN_NLI=0 LIMIT=10 zsh src/analysis/run_analysis.sh en-de

Environment overrides:
  EXP_ROOT=exp_results/simuleval_results
  EVAL_DATA_NAME=simul_eval_acl
  POLICY_NAME=             # optional, e.g. naive-prefix
  EXP_NAME=                # optional, e.g. st_offline
  RUN_MONO=1
  RUN_NLI=1
  LIMIT=                   # optional smoke-test limit
  SOURCE_TEXT=             # optional source transcript file
  AWESOME_ALIGN_MODEL=bert-base-multilingual-cased
  AWESOME_ALIGN_COMMAND=        # optional full command override
  NLI_MODEL=joeddav/xlm-roberta-large-xnli
  NLI_BATCH_SIZE=8
  NLI_DEVICE=auto
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

SCRIPT_PATH=${(%):-%x}
SCRIPT_DIR=${SCRIPT_PATH:A:h}
ROOT_PATH=$(cd "${SCRIPT_DIR}/../.." && pwd)

exp_root=${EXP_ROOT:-${ROOT_PATH}/exp_results/simuleval_results}
eval_data_name=${EVAL_DATA_NAME:-simul_eval_acl}
policy_filter=${POLICY_NAME:-}
exp_filter=${EXP_NAME:-}
run_mono=${RUN_MONO:-1}
run_nli=${RUN_NLI:-1}
limit=${LIMIT:-}
source_text=${SOURCE_TEXT:-}
awesome_align_model=${AWESOME_ALIGN_MODEL:-bert-base-multilingual-cased}
awesome_align_command=${AWESOME_ALIGN_COMMAND:-"awesome-align --data_file {input} --output_file {output} --model_name_or_path ${awesome_align_model} --tokenizer_name ${awesome_align_model} --extraction softmax"}
nli_model=${NLI_MODEL:-joeddav/xlm-roberta-large-xnli}
nli_batch_size=${NLI_BATCH_SIZE:-8}
nli_device=${NLI_DEVICE:-auto}

export PYTHONPATH=${ROOT_PATH}/src:${PYTHONPATH:-}
export UV_CACHE_DIR=${ROOT_PATH}/.uv-cache

if [[ ! -d "${exp_root}" ]]; then
    echo "Missing EXP_ROOT: ${exp_root}" >&2
    exit 1
fi

lang_pairs=("$@")
if (( ${#lang_pairs[@]} == 0 )); then
    lang_pairs=(${(f)"$(find "${exp_root}" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort)"})
fi

for lang_pair in "${lang_pairs[@]}"; do
    eval_data_path=${ROOT_PATH}/data/evaluation_data/${lang_pair}/${eval_data_name}
    if [[ ! -d "${eval_data_path}" ]]; then
        echo "Skipping ${lang_pair}: missing eval data ${eval_data_path}" >&2
        continue
    fi

    instance_logs=(${(f)"$(find "${exp_root}/${lang_pair}" -name instances.log -type f | sort)"})
    if (( ${#instance_logs[@]} == 0 )); then
        echo "Skipping ${lang_pair}: no instances.log under ${exp_root}/${lang_pair}" >&2
        continue
    fi

    for instances_log in "${instance_logs[@]}"; do
        output_dir=${instances_log:h}
        rel_path=${output_dir#${exp_root}/${lang_pair}/}
        policy_name=${rel_path%%/*}
        rest=${rel_path#*/}
        exp_name=${rest%%/*}

        if [[ -n "${policy_filter}" && "${policy_name}" != "${policy_filter}" ]]; then
            continue
        fi
        if [[ -n "${exp_filter}" && "${exp_name}" != "${exp_filter}" ]]; then
            continue
        fi

        echo "------------------------------------------------"
        echo "Analysis: ${lang_pair} ${rel_path}"
        echo "output=${output_dir}"
        echo "eval_data=${eval_data_path}"

        common_args=(
            --output "${output_dir}"
        )
        if [[ -n "${limit}" ]]; then
            common_args+=(--limit "${limit}")
        fi

        if [[ "${run_mono}" == "1" ]]; then
            mono_cmd=(
                uv run python "${SCRIPT_DIR}/score_monotonicity.py"
                "${common_args[@]}"
                --eval-data "${eval_data_path}"
                --root-path "${ROOT_PATH}"
                --awesome-align-command "${awesome_align_command}"
            )
            if [[ -n "${source_text}" ]]; then
                mono_cmd+=(--source-text "${source_text}")
            fi
            echo "Running monotonicity"
            "${mono_cmd[@]}"
        else
            echo "Monotonicity skipped (RUN_MONO=${run_mono})"
        fi

        if [[ "${run_nli}" == "1" ]]; then
            nli_cmd=(
                uv run python "${SCRIPT_DIR}/score_nli.py"
                "${common_args[@]}"
                --model "${nli_model}"
                --batch-size "${nli_batch_size}"
                --device "${nli_device}"
            )
            echo "Running NLI"
            "${nli_cmd[@]}"
        else
            echo "NLI skipped (RUN_NLI=${run_nli})"
        fi
    done
done
