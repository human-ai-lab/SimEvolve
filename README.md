# SimEvolve

SimEvolve is a research project for streaming speech translation. It includes multilingual SFT, XCOMET-based RL post-training, streaming evaluation, analysis tools, and a local browser demo.

## Quick Start

### Installation

- Clone with submodules:

  ```bash
  git clone --recurse-submodules <simevolve-repo-url>
  cd SimEvolve
  ```

  > **Note**: If the repository was cloned without submodules, initialize them afterwards:
  >
  > ```bash
  > git submodule sync --recursive
  > git submodule update --init --recursive
  > ```

- Set up the full local environment:

  ```bash
  zsh scripts/setup_env.sh
  ```

### Demo

Start the local WebSocket server and browser UI:

```bash
uv run zsh demo/run_demo.sh <device_id> <tts_enabled:true/false>
```

Common variants:

```bash
uv run zsh demo/run_demo.sh cpu false
uv run zsh demo/run_demo.sh 0 true
uv run zsh demo/run_demo.sh 0 false beam
```

Before running the demo, prepare or override the paths in `demo/config/processor_vad.yaml`:

```yaml
checkpoint: checkpoints/multilingual/rl_stream/best
simulsense_path: checkpoints/simulsense
```

## Data Layout

Training data is normally resolved under:

```text
data/<dataset>/<src_lang>-<tgt_lang>/
```

Each split can be TSV or JSONL. TSV manifests commonly use `train_st.tsv` and `dev_st.tsv`; suffixed CoVoST-style names such as `train_st_ja_en.tsv` are also supported. Relative audio paths are resolved under `audio_root`.

Tiny reference files are available in `data_examle/`. They show the expected manifest and evaluation file shapes without copying the full dataset.

## Multilingual Training

Run commands from the repository root. The training shell scripts expect `ROOT_PATH` to point at the repository root.

```bash
ROOT_PATH=$(pwd) uv run zsh src/st_backbone/train_multilingual.sh \
  0,1 st_multi train_st dev_st \
  covost:en-zh \
  must-c:en-fr \
  must-c:en-nl
```

Source format:

```text
<dataset>:<src_lang>-<tgt_lang>[:manifest_root[:audio_root[:train_split[:valid_split]]]]
```

`SAMPLING_ALPHA=0.5` is the default multilingual sampling setting and upsamples lower-resource language pairs.

## RL Post-Training

Offline RL:

```bash
uv run zsh src/rl_post/train_offline_grpo.sh \
  0 0 rl_offline train_st dev_st checkpoints/multilingual/st_multi/checkpoints/best \
  covost:en-zh
```

Streaming RL:

```bash
uv run zsh src/rl_post/train_stream_grpo.sh \
  0 0 rl_stream train_st dev_st checkpoints/multilingual/offline_rl/best \
  covost:en-zh
```

## Evaluation

SimulStream-based streaming evaluation:

```bash
THRESHOLDS="1.0" uv run zsh src/stream_eval/eval_simulsense.sh \
  en zh 0 stream_eval_acl checkpoints/multilingual/rl_stream/best simulsense_2
```

Evaluation data is expected under:

```text
data/evaluation_data/<src_lang>-<tgt_lang>/<eval_data_name>/
```
