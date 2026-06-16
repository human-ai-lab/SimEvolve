#!/usr/bin/env zsh
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  zsh src/simul_eval/eval_fixed.sh <src_lang> <tgt_lang> <device> <eval_data_name> [checkpoint] [exp_name]

Example:
  zsh src/simul_eval/eval_fixed.sh en zh 0 simul_eval_acl checkpoints/covost/st_backbone_covost/ws_2.f3820fc3/checkpoints/step_6000

Environment overrides:
  BEAM_SIZE=4
  MAX_NEW_TOKENS=128
  MODEL_CONFIG=src/st_backbone/config.yaml
  INFERENCE_PROMPT=src/st_backbone/st_prompt.json
  EXP_ROOT=exp_results/simuleval_results
  EXP_NAME=default
  POLICY_NAME=fixed-prefix
  LATENCY_METRICS="LAAL AL AP DAL ATD"
  RUN_COMET=1
  COMET_PYTHON=.comet-venv/bin/python
  COMET_MODEL=Unbabel/XCOMET-XL
  COMET_BATCH_SIZE=4
  COMET_GPUS=1
  COMET_VISIBLE_DEVICES=1  # optional
  COMET_SOURCE_TEXT=data/acl6060_src_text.txt
EOF
}

if [[ $# -lt 4 ]]; then
    usage
    exit 2
fi

SCRIPT_PATH=${(%):-%x}
SCRIPT_DIR=${SCRIPT_PATH:A:h}
ROOT_PATH=$(cd "${SCRIPT_DIR}/../.." && pwd)

src_lang=$1
tgt_lang=$2
device_arg=$3
eval_data_name=$4
ckpt_path=${5:-${CKPT_PATH:-}}
exp_name=${6:-${EXP_NAME:-default}}

# Set one or more chunk sizes here. Values are seconds.
chunk_sizes=(1.0 2.0 3.0 4.0 5.0)
# chunk_sizes=(120)
beam_size=${BEAM_SIZE:-4}
max_new_tokens=${MAX_NEW_TOKENS:-128}
model_config=${MODEL_CONFIG:-${ROOT_PATH}/src/st_backbone/config.yaml}
inference_prompt=${INFERENCE_PROMPT:-${ROOT_PATH}/src/st_backbone/st_prompt.json}
exp_root=${EXP_ROOT:-${ROOT_PATH}/exp_results/simuleval_results}
policy_name=${POLICY_NAME:-fixed-prefix}
latency_metrics=(${=LATENCY_METRICS:-LAAL AL AP DAL ATD})
run_comet=${RUN_COMET:-1}
comet_python=${COMET_PYTHON:-${ROOT_PATH}/.comet-venv/bin/python}
comet_model=${COMET_MODEL:-Unbabel/XCOMET-XL}
comet_batch_size=${COMET_BATCH_SIZE:-4}
comet_gpus=${COMET_GPUS:-1}
comet_visible_devices=${COMET_VISIBLE_DEVICES:-}
comet_source_text=${COMET_SOURCE_TEXT:-}

case "${device_arg}" in
    cpu|cuda|cuda:*)
        runtime_device=${device_arg}
        ;;
    *)
        export CUDA_VISIBLE_DEVICES=${device_arg}
        runtime_device=cuda
        ;;
esac

case "${tgt_lang}" in
    zh|zh-cn|zh-tw)
        latency_unit=char
        sacrebleu_tokenizer=zh
        ;;
    ja)
        latency_unit=char
        sacrebleu_tokenizer=ja-mecab
        ;;
    ko)
        latency_unit=char
        sacrebleu_tokenizer=ko-mecab
        ;;
    *)
        latency_unit=word
        sacrebleu_tokenizer=13a
        ;;
esac

eval_data_path=${ROOT_PATH}/data/evaluation_data/${src_lang}-${tgt_lang}/${eval_data_name}
wav_list=${eval_data_path}/source.txt
ref_list=${eval_data_path}/target.txt

for required_file in "${model_config}" "${inference_prompt}" "${wav_list}" "${ref_list}"; do
    if [[ ! -f "${required_file}" ]]; then
        echo "Missing required file: ${required_file}" >&2
        exit 1
    fi
done

if [[ -n "${ckpt_path}" && "${ckpt_path}" != "none" && "${ckpt_path}" != "null" && ! -e "${ckpt_path}" ]]; then
    echo "Checkpoint does not exist: ${ckpt_path}" >&2
    exit 1
fi

for chunk_size in "${chunk_sizes[@]}"; do
    if [[ -z "${chunk_size}" ]]; then
        continue
    fi

    out_path=${exp_root}/${src_lang}-${tgt_lang}/${policy_name}/${exp_name}/${chunk_size}
    mkdir -p "${out_path}"

    chunk_ms=$(uv run python - "${chunk_size}" <<'PY'
import sys
print(max(1, int(round(float(sys.argv[1]) * 1000))))
PY
)

    export PYTHONPATH=${ROOT_PATH}/src:${PYTHONPATH:-}
    export UV_CACHE_DIR=${ROOT_PATH}/.uv-cache
    export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/swiftst-matplotlib}
    mkdir -p "${MPLCONFIGDIR}"

    cmd=(
        uv run simuleval
        --agent "${SCRIPT_DIR}/fixed_policy.py"
        --source "${wav_list}"
        --target "${ref_list}"
        --source-type speech
        --target-type text
        --source-segment-size "${chunk_ms}"
        --output "${out_path}"
        --device "${runtime_device}"
        --eval-latency-unit "${latency_unit}"
        --latency-metrics "${latency_metrics[@]}"
        --sacrebleu-tokenizer "${sacrebleu_tokenizer}"
        --model-config "${model_config}"
        --source-language "${src_lang}"
        --target-language "${tgt_lang}"
        --prompt-path "${inference_prompt}"
        --beam-size "${beam_size}"
        --max-new-tokens "${max_new_tokens}"
        --use-speech-encoder-kv-cache
    )

    if [[ -n "${ckpt_path}" && "${ckpt_path}" != "none" && "${ckpt_path}" != "null" ]]; then
        cmd+=(--checkpoint "${ckpt_path}")
    fi

    echo "------------------------------------------------"
    echo "SimulEval SwiftST ${policy_name} evaluation"
    echo "src=${src_lang}, tgt=${tgt_lang}, device=${runtime_device}, chunk=${chunk_size}s (${chunk_ms}ms)"
    echo "latency_unit=${latency_unit}, sacrebleu_tokenizer=${sacrebleu_tokenizer}"
    echo "data=${eval_data_path}"
    echo "source=${wav_list}"
    echo "target=${ref_list}"
    echo "output=${out_path}"
    echo "------------------------------------------------"

    "${cmd[@]}"

    instances_log=${out_path}/instances.log
    if [[ -f "${instances_log}" ]]; then
        uv run python - "${instances_log}" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
tmp_path = path.with_suffix(path.suffix + ".tmp")
with path.open("r", encoding="utf-8") as src, tmp_path.open("w", encoding="utf-8") as dst:
    for line in src:
        if not line.strip():
            continue
        dst.write(json.dumps(json.loads(line), ensure_ascii=False) + "\n")
tmp_path.replace(path)
PY

        uv run python "${SCRIPT_DIR}/score_computation_aware.py" \
            --output "${out_path}" \
            --eval-latency-unit "${latency_unit}" \
            --latency-metrics "${latency_metrics[@]}"

        if [[ "${run_comet}" == "1" ]]; then
            comet_cmd=(
                uv run python "${SCRIPT_DIR}/score_comet.py"
                --output "${out_path}"
                --eval-data "${eval_data_path}"
                --root-path "${ROOT_PATH}"
                --comet-python "${comet_python}"
                --comet-model "${comet_model}"
                --comet-batch-size "${comet_batch_size}"
                --comet-gpus "${comet_gpus}"
            )

            if [[ -n "${comet_visible_devices}" ]]; then
                comet_cmd+=(--comet-visible-devices "${comet_visible_devices}")
            fi

            if [[ -n "${comet_source_text}" ]]; then
                comet_cmd+=(--source-text "${comet_source_text}")
            fi

            "${comet_cmd[@]}"
        else
            echo "COMET quality scoring skipped (RUN_COMET=${run_comet})."
        fi
    fi
done
