#!/usr/bin/env zsh
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  zsh src/stream_eval/eval_simulsense.sh <src_lang> <tgt_lang> <device> <eval_data_name> [checkpoint] [exp_name]

Example:
  THRESHOLDS="1.0" zsh src/stream_eval/eval_simulsense.sh en zh 0 stream_eval_acl checkpoints/multilingual/rl_stream/best simulsense_2

Environment overrides:
  THRESHOLDS="0.5 1.0 1.5 2.0 3.0 4.0"
  SIMULSENSE_PATH=checkpoints/simulsense
  CHUNK_SIZE=2.0
  MAX_SPEECH_CONTEXT_SECONDS=30.0
  MAX_DIALOGUE_TURNS=5
  MAX_WAIT_DURATION=6.0
  BEAM_SIZE=1
  DO_SAMPLE=1
  TEMPERATURE=0.3
  TOP_P=0.9
  TOP_K=50
  MAX_NEW_TOKENS=64
  MODEL_CONFIG=src/st_backbone/config.yaml
  INFERENCE_PROMPT=src/st_backbone/st_prompt.json
  BASE_CONFIG=src/stream_eval/config/simulsense_processor.yaml
  EXP_ROOT=exp_results/stream_results
  PROCESSOR_NAME=SwiftST-simulsense
  RUN_COMET=1
  COMET_PYTHON=.comet-venv/bin/python

SimulSense evaluation defaults to a 2.0 second speech chunk; override CHUNK_SIZE to change it.
The optional exp_name defaults to simulsense and writes final results under:
  EXP_ROOT/<src>-<tgt>/<exp_name>/thred_<threshold>/
EOF
}

if [[ $# -lt 4 ]]; then
    usage
    exit 2
fi

SCRIPT_PATH=${(%):-%x}
SCRIPT_DIR=${SCRIPT_PATH:A:h}
ROOT_PATH=$(cd "${SCRIPT_DIR}/../.." && pwd)
export PATH="${ROOT_PATH}/.venv/bin:${PATH}"

src_lang=$1
tgt_lang=$2
device_arg=$3
eval_data_name=$4
ckpt_path=${5:-${CKPT_PATH:-}}
exp_name=${6:-simulsense}

if [[ -n "${THRESHOLDS:-}" ]]; then
    thresholds=("${(@s: :)THRESHOLDS}")
else
    thresholds=(4.0 3.0 2.0 1.5 1.0 0.5)
fi

chunk_size=${CHUNK_SIZE:-2.0}
max_speech_context_seconds=${MAX_SPEECH_CONTEXT_SECONDS:-30.0}
max_dialogue_turns=${MAX_DIALOGUE_TURNS:-5}
max_wait_duration=${MAX_WAIT_DURATION:-6.0}
beam_size=${BEAM_SIZE:-1}
do_sample=${DO_SAMPLE:-1}
temperature=${TEMPERATURE:-0.3}
top_p=${TOP_P:-0.9}
top_k=${TOP_K:-50}
max_new_tokens=${MAX_NEW_TOKENS:-64}
model_config=${MODEL_CONFIG:-${ROOT_PATH}/src/st_backbone/config.yaml}
inference_prompt=${INFERENCE_PROMPT:-${ROOT_PATH}/src/st_backbone/st_prompt.json}
base_config=${BASE_CONFIG:-${SCRIPT_DIR}/config/simulsense_processor.yaml}
simulsense_path=${SIMULSENSE_PATH:-checkpoints/simulsense}
exp_root=${EXP_ROOT:-${ROOT_PATH}/exp_results/stream_results}
processor_name=${PROCESSOR_NAME:-SwiftST-simulsense}
run_comet=${RUN_COMET:-1}
comet_python=${COMET_PYTHON:-${ROOT_PATH}/.comet-venv/bin/python}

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
        sacrebleu_tokenizer=zh
        latency_unit=char
        ;;
    ja)
        sacrebleu_tokenizer=ja-mecab
        latency_unit=char
        ;;
    *)
        sacrebleu_tokenizer=13a
        latency_unit=word
        ;;
esac

eval_data_path=${ROOT_PATH}/data/evaluation_data/${src_lang}-${tgt_lang}/${eval_data_name}
wav_list=${eval_data_path}/src.txt
src_list=${eval_data_path}/src_segments.txt
ref_list=${eval_data_path}/tgt_segments.txt
audio_definition=${eval_data_path}/acl6060.yaml

for required_file in "${base_config}" "${model_config}" "${inference_prompt}" "${wav_list}" "${src_list}" "${ref_list}" "${audio_definition}"; do
    if [[ ! -f "${required_file}" ]]; then
        echo "Missing required file: ${required_file}" >&2
        exit 1
    fi
done

if [[ ! -e "${simulsense_path}" ]]; then
    echo "SimulSense path does not exist: ${simulsense_path}" >&2
    exit 1
fi

if [[ -n "${ckpt_path}" && "${ckpt_path}" != "none" && "${ckpt_path}" != "null" && ! -e "${ckpt_path}" ]]; then
    echo "Checkpoint does not exist: ${ckpt_path}" >&2
    exit 1
fi

export PYTHONPATH=${ROOT_PATH}/src:${PYTHONPATH:-}
export UV_CACHE_DIR=${ROOT_PATH}/.uv-cache
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/swiftst-matplotlib}
mkdir -p "${MPLCONFIGDIR}"
export SRC_LANG=${src_lang}
export TGT_LANG=${tgt_lang}
export RUNTIME_DEVICE=${runtime_device}
export CHUNK_SIZE=${chunk_size}
export MAX_SPEECH_CONTEXT_SECONDS=${max_speech_context_seconds}
export MAX_DIALOGUE_TURNS=${max_dialogue_turns}
export MAX_WAIT_DURATION=${max_wait_duration}
export BEAM_SIZE=${beam_size}
export DO_SAMPLE=${do_sample}
export TEMPERATURE=${temperature}
export TOP_P=${top_p}
export TOP_K=${top_k}
export MAX_NEW_TOKENS=${max_new_tokens}
export MODEL_CONFIG=${model_config}
export INFERENCE_PROMPT=${inference_prompt}
export CKPT_PATH=${ckpt_path}
export LATENCY_UNIT=${latency_unit}
export SIMULSENSE_PATH_FOR_CONFIG=${simulsense_path}

run_one_threshold() {
    local threshold=$1
    local out_path=${exp_root}/${src_lang}-${tgt_lang}/${exp_name}/thred_${threshold}
    local output_name=${exp_name}_thred_${threshold}
    mkdir -p "${out_path}"

    local runtime_config=${out_path}/${output_name}.processor.yaml
    python - "${base_config}" "${runtime_config}" "${threshold}" <<'PY'
import os
import sys
from pathlib import Path

import yaml

base_config, runtime_config, threshold = sys.argv[1:]
with open(base_config, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f) or {}

config["source_language"] = os.environ["SRC_LANG"]
config["target_language"] = os.environ["TGT_LANG"]
config["device"] = os.environ["RUNTIME_DEVICE"]
config["speech_chunk_size"] = float(os.environ["CHUNK_SIZE"])
config["max_speech_context_seconds"] = float(os.environ["MAX_SPEECH_CONTEXT_SECONDS"])
config["max_dialogue_turns"] = int(os.environ["MAX_DIALOGUE_TURNS"])
config["max_wait_duration"] = float(os.environ["MAX_WAIT_DURATION"])
config["model_config"] = os.environ["MODEL_CONFIG"]
config["model_config_overrides"] = {"prompt_path": os.environ["INFERENCE_PROMPT"]}
config["detokenizer_type"] = "simuleval"
config["latency_unit"] = os.environ["LATENCY_UNIT"]
config["simulsense_path"] = os.environ["SIMULSENSE_PATH_FOR_CONFIG"]
config["threshold"] = float(threshold)
decode = dict(config.get("decode") or {})
decode["beam_num"] = int(os.environ["BEAM_SIZE"])
decode["do_sample"] = os.environ["DO_SAMPLE"].lower() in {"1", "true", "yes", "y"}
decode["temperature"] = float(os.environ["TEMPERATURE"])
decode["max_new_tokens"] = int(os.environ["MAX_NEW_TOKENS"])
for env_name, key in (("TOP_P", "top_p"), ("TOP_K", "top_k")):
    value = os.environ[env_name]
    if value.lower() in {"", "none", "null"}:
        decode[key] = None
    elif key == "top_k":
        decode[key] = int(value)
    else:
        decode[key] = float(value)
config["decode"] = decode

checkpoint = os.environ.get("CKPT_PATH", "")
config["checkpoint"] = None if checkpoint in {"", "none", "null"} else checkpoint

Path(runtime_config).parent.mkdir(parents=True, exist_ok=True)
with open(runtime_config, "w", encoding="utf-8") as f:
    yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)
PY

    local metrics_log=${out_path}/${output_name}.jsonl
    local latency_log=${out_path}/${output_name}.latency.log
    local bleu_log=${out_path}/${output_name}.bleu.log
    local stats_log=${out_path}/${output_name}.stats.log
    local comet_log=${out_path}/${output_name}.comet.log
    local runtime_wav_list=${out_path}/${output_name}.wav_list.txt

    python - "${wav_list}" "${runtime_wav_list}" <<'PY'
import os
import sys
from pathlib import Path

src_manifest, dst_manifest = sys.argv[1:]
dst_path = Path(dst_manifest)
dst_path.parent.mkdir(parents=True, exist_ok=True)

with open(src_manifest, "r", encoding="utf-8") as f:
    wav_paths = [line.strip() for line in f if line.strip()]

if not wav_paths:
    raise SystemExit(f"No wav paths found in {src_manifest}")

base_dir = dst_path.parent
runtime_entries = []
missing = []
for wav_path in wav_paths:
    abs_path = Path(wav_path)
    if not abs_path.is_absolute():
        abs_path = Path(src_manifest).parent / abs_path
    abs_path = abs_path.resolve()
    if not abs_path.is_file():
        missing.append(str(abs_path))
    runtime_entries.append(os.path.relpath(abs_path, base_dir))

if missing:
    raise SystemExit("Missing wav file(s):\n" + "\n".join(missing))

with open(dst_path, "w", encoding="utf-8") as f:
    f.write("\n".join(runtime_entries) + "\n")
PY

    echo "------------------------------------------------"
    echo "SimulStream SwiftST ${processor_name} evaluation"
    echo "src=${src_lang}, tgt=${tgt_lang}, device=${runtime_device}, chunk=${chunk_size}s, threshold=${threshold}"
    echo "decode=sample=${do_sample}, beam=${beam_size}, temp=${temperature}, top_p=${top_p}, top_k=${top_k}, max_new=${max_new_tokens}"
    echo "max_speech_context=${max_speech_context_seconds}s"
    echo "max_dialogue_turns=${max_dialogue_turns}"
    echo "max_wait_duration=${max_wait_duration}s"
    echo "data=${eval_data_path}"
    echo "config=${runtime_config}"
    echo "wav_list=${runtime_wav_list}"
    echo "output=${out_path}"

    echo "Step 1: Inference"
    uv run simulstream_inference \
        --speech-processor-config "${runtime_config}" \
        --wav-list-file "${runtime_wav_list}" \
        --tgt-lang "${tgt_lang}" \
        --src-lang "${src_lang}" \
        --metrics-log-file "${metrics_log}"

    if [[ ! -s "${metrics_log}" ]]; then
        echo "Inference did not create a non-empty metrics log: ${metrics_log}" >&2
        exit 1
    fi

    python - "${metrics_log}" <<'PY'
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

    echo "Step 2: Latency"
    uv run simulstream_score_latency \
        --scorer stream_laal \
        --eval-config "${runtime_config}" \
        --log-file "${metrics_log}" \
        --reference "${ref_list}" \
        --audio-definition "${audio_definition}" \
        --latency-unit "${latency_unit}" > "${latency_log}" 2>&1

    echo "Step 3: BLEU quality"
    local shim_dir=${out_path}/_quality_shim
    mkdir -p "${shim_dir}"
    cat > "${shim_dir}/comet.py" <<'PY'
def download_model(*args, **kwargs):
    raise RuntimeError("COMET is not installed in this SwiftST environment.")


def load_from_checkpoint(*args, **kwargs):
    raise RuntimeError("COMET is not installed in this SwiftST environment.")
PY

    PYTHONPATH=${shim_dir}:${PYTHONPATH} uv run simulstream_score_quality \
        --scorer sacrebleu \
        --eval-config "${runtime_config}" \
        --log-file "${metrics_log}" \
        --references "${ref_list}" \
        --audio-definition "${audio_definition}" \
        --latency-unit "${latency_unit}" \
        --tokenizer "${sacrebleu_tokenizer}" > "${bleu_log}" 2>&1

    if [[ "${run_comet}" == "1" ]]; then
        if [[ ! -x "${comet_python}" ]]; then
            echo "COMET Python not found: ${comet_python}" >&2
            echo "Run scripts/setup_comet_env.sh first, or set COMET_PYTHON=/path/to/python." >&2
            exit 1
        fi

        echo "Step 4: COMET quality"
        PYTHONPATH=${ROOT_PATH}/src:${PYTHONPATH} "${comet_python}" -m simulstream.metrics.score_quality \
            --scorer comet \
            --eval-config "${runtime_config}" \
            --log-file "${metrics_log}" \
            --references "${ref_list}" \
            --transcripts "${src_list}" \
            --audio-definition "${audio_definition}" \
            --latency-unit "${latency_unit}" > "${comet_log}" 2>&1
    else
        echo "Step 4: COMET quality skipped (RUN_COMET=0)"
    fi

    echo "Step 5: Stats"
    uv run simulstream_stats \
        --eval-config "${runtime_config}" \
        --log-file "${metrics_log}" \
        --latency-unit "${latency_unit}" > "${stats_log}" 2>&1

    echo "Done. Logs:"
    echo "  metrics: ${metrics_log}"
    echo "  latency: ${latency_log}"
    echo "  BLEU:    ${bleu_log}"
    echo "  COMET:   ${comet_log}"
    echo "  stats:   ${stats_log}"
}

for threshold in "${thresholds[@]}"; do
    run_one_threshold "${threshold}"
done
