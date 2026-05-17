#!/usr/bin/env zsh
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  zsh src/simul_eval/eval_naive.sh <src_lang> <tgt_lang> <device> <eval_data_name> [checkpoint] [output_name]

Example:
  zsh src/simul_eval/eval_naive.sh en zh 0 simul_eval_acl checkpoints/covost/st_backbone_covost/ws_2.f3820fc3/checkpoints/step_6000

Environment overrides:
  BEAM_SIZE=4
  MAX_NEW_TOKENS=128
  MODEL_CONFIG=src/st_backbone/config.yaml
  INFERENCE_PROMPT=src/st_backbone/st_prompt.json
  EXP_ROOT=exp_results/simuleval_results
  POLICY_NAME=SwiftST-naive-prefix
  LATENCY_METRICS="LAAL AL AP DAL ATD"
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
output_name=${6:-}

# Set one or more chunk sizes here. Values are seconds.
chunk_sizes=(1.0 2.0 3.0 4.0 5.0)
beam_size=${BEAM_SIZE:-4}
max_new_tokens=${MAX_NEW_TOKENS:-128}
model_config=${MODEL_CONFIG:-${ROOT_PATH}/src/st_backbone/config.yaml}
inference_prompt=${INFERENCE_PROMPT:-${ROOT_PATH}/src/st_backbone/st_prompt.json}
exp_root=${EXP_ROOT:-${ROOT_PATH}/exp_results/simuleval_results}
policy_name=${POLICY_NAME:-SwiftST-naive-prefix}
latency_metrics=(${=LATENCY_METRICS:-LAAL AL AP DAL ATD})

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

if [[ -n "${output_name}" && ${#chunk_sizes[@]} -gt 1 ]]; then
    echo "output_name cannot be set when chunk_sizes contains multiple values." >&2
    echo "Use the default output names so each chunk writes to chunk<value>." >&2
    exit 1
fi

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

    chunk_output_name=${output_name:-chunk${chunk_size}}
    out_path=${exp_root}/${src_lang}-${tgt_lang}/${policy_name}/${chunk_output_name}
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
        --agent "${SCRIPT_DIR}/naive_policy.py"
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
    fi
done
