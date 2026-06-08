# SwiftST

SwiftST is research code for streaming speech translation. It includes supervised fine-tuning, multilingual training, RL post-training, simultaneous/streaming evaluation utilities, analysis scripts, and a browser demo for SimulSense-style streaming translation.

This repository is intended to be used from a source checkout with `uv`. Datasets, model checkpoints, experiment logs, and local virtual environments are not shipped with the repository.

## Repository Layout

- `src/st_backbone`: speech-to-text model, dataset loader, and SFT recipe.
- `src/rl_post`: offline and streaming GRPO-style post-training.
- `src/stream_eval`: streaming processors and evaluation entrypoints.
- `src/simul_eval`: SimulEval policies and scoring helpers.
- `src/analysis`: monotonicity, NLI, and plotting utilities.
- `demo`: WebSocket server and browser UI for local streaming demos.
- `third_party/MAGIC-TTS`, `third_party/CosyVoice`, `third_party/awesome-align`: Git submodules used by training, demo, and analysis workflows.

## Installation

Clone the repository with submodules:

```bash
git clone --recurse-submodules <swiftst-repo-url>
cd SwiftST
```

If you cloned without submodules, initialize them afterwards:

```bash
git submodule sync --recursive
git submodule update --init --recursive
```

To set up the full local environment in one step:

```bash
bash scripts/setup_env.sh
```

This initializes submodules, runs `uv sync`, prepares the COMET and CosyVoice virtual environments, and downloads the CosyVoice 3 model. Use `SKIP_COMET=1`, `SKIP_COSYVOICE=1`, or `SKIP_COSYVOICE_MODEL=1` to skip optional setup stages.

CosyVoice 3 TTS setup for the browser demo:

```bash
git submodule update --init --recursive third_party/CosyVoice
uv run python scripts/download_cosyvoice3.py
```

The downloader stores the model under `checkpoints/cosyvoice3`, which is ignored by Git.

Create the main environment:

```bash
uv sync
```

For local development commands, run scripts through `uv run` from the repository root. The default setup expects Python 3.10 or newer.

## Data and Checkpoints

SwiftST expects users to provide data and checkpoints locally. These paths are ignored by Git and should not be committed:

- `data/`
- `checkpoints/`
- `exp_results/`
- `wandb/`
- local virtual environments such as `.venv/` and `.comet-venv/`

Training manifests are resolved under:

```text
data/<dataset>/<src_lang>-<tgt_lang>/
```

Each split can be TSV or JSONL. For TSV manifests, the loader expects split files such as `train_st.tsv` and `dev_st.tsv`; suffixed CoVoST-style names such as `train_st_ja_en.tsv` are also supported. If audio paths in the manifest are relative, they are resolved under the configured `audio_root`.

The default training config in `src/st_backbone/config.yaml` uses placeholder paths:

```yaml
dataset:
  config_overrides:
    manifest_root: /path/to/data/en-de
    audio_root: /path/to/data/en-de
```

Override these through the provided scripts or by editing a local copy of the config for your run.

## Supervised Training

Single-pair SFT:

```bash
uv run zsh train_sft.sh en de covost 0 train_st dev_st st_en_de
```

The arguments are:

```text
<src_lang> <tgt_lang> <dataset> <devices|cpu> <train_split> <valid_split> <wandb_name> [master_port]
```

By default, data is read from `data/<dataset>/<src_lang>-<tgt_lang>` and checkpoints are written under `checkpoints/<dataset>/<wandb_name>`.

Multilingual SFT:

```bash
uv run zsh train_multilingual.sh 0,1 st_multi train_st dev_st \
  covost:en-zh \
  must-c:en-fr \
  must-c:en-nl
```

Each multilingual source has this format:

```text
<dataset>:<src_lang>-<tgt_lang>[:manifest_root[:audio_root[:train_split[:valid_split]]]]
```

If the first-priority split is missing, the loader falls back to `train_st` and `dev_st`, including suffixed CoVoST-style names. Sampling is controlled by `SAMPLING_ALPHA`; `0.5` upsamples lower-resource language pairs and is the default multilingual setting.

```bash
SAMPLING_ALPHA=0.5 \
  uv run zsh train_multilingual.sh 0,1 st_multi train_st dev_st covost:en-zh must-c:en-fr
```

## RL Post-Training

Streaming GRPO:

```bash
uv run zsh src/rl_post/train_stream_grpo.sh \
  0 none rl_stream train_st dev_st checkpoints/multilingual/st_multi/checkpoints/step_40000 \
  covost:en-zh
```

Offline GRPO:

```bash
uv run zsh src/rl_post/train_offline_grpo.sh \
  0 none rl_offline train_st dev_st checkpoints/multilingual/st_multi/checkpoints/step_40000 \
  covost:en-zh
```

Use `none` for the XCOMET device to disable XCOMET reward scoring. When XCOMET is enabled, the model is a gated Hugging Face dependency and requires authentication.

## Evaluation and Analysis

SimulEval-style evaluation:

```bash
uv run zsh src/simul_eval/eval_naive.sh \
  en zh 0 simul_eval_acl checkpoints/covost/st_backbone/checkpoints/step_6000
```

Streaming evaluation:

```bash
uv run zsh src/stream_eval/eval_simulsense.sh \
  en zh 0 stream_eval_acl checkpoints/multilingual/rl_stream/best simulsense_2
```

Analysis scripts live in `src/analysis`. See `src/analysis/README.md` for monotonicity and NLI scoring examples. The monotonicity pipeline uses an installed `awesome-align` command when available, otherwise it falls back to the `awesome-align` submodule. Initialize submodules before enabling `USE_MONOTONICITY_REWARD=1`.

## Demo

The demo starts a local HTTP page and WebSocket server:

```bash
uv run zsh demo/run_demo.sh 0
```

The second startup argument can override `tts.enabled` without editing `demo/config/server.yaml`:

```bash
uv run zsh demo/run_demo.sh 0 true
uv run zsh demo/run_demo.sh 0 false
```

To enable CosyVoice 3 speech generation in the demo, configure `tts.prompt_wav` and `tts.prompt_text`, then either set `tts.enabled: true` in `demo/config/server.yaml` or pass `true` as the second startup argument. CosyVoice runs in an isolated `.cosyvoice-venv` subprocess so its pinned runtime dependencies do not conflict with the main SwiftST environment:

```bash
./scripts/setup_cosyvoice_env.sh
uv run python scripts/download_cosyvoice3.py
./.cosyvoice-venv/bin/python tests/generate_cosyvoice3_samples.py
uv run zsh demo/run_demo.sh 0 true
```

The sample generator writes `tests/cosyvoice3_samples/zero_shot_0.wav`; listen to it as a quick quality check for the isolated CosyVoice environment. When TTS is disabled, the browser shows the Generate speech control as unavailable.

The default server config is `demo/config/server.yaml`; the default speech processor config is `demo/config/simulsense_vad.yaml`. Before running the demo, prepare the referenced SwiftST checkpoint and SimulSense checkpoint locally, or override the config paths:

```yaml
checkpoint: checkpoints/multilingual/rl_stream/best
simulsense_path: checkpoints/simulsense
```

Open the printed local URL in a browser after the server starts.

## Optional XCOMET Validation

SwiftST uses the main `.venv` for training. Do not commit `.comet-venv`; it is a local helper environment for XCOMET validation only.

Create the main environment first:

```bash
uv sync
```

Then create the COMET environment:

```bash
./scripts/setup_comet_env.sh
```

`src/st_backbone/config.yaml` keeps COMET disabled by default:

```yaml
recipe:
  compute_comet: false
```

To enable XCOMET validation later, set `compute_comet: true`. The config points validation to:

```yaml
recipe:
  comet_python: .comet-venv/bin/python
```

XCOMET-XL is a gated Hugging Face model. Before validation, log in and accept the model terms on Hugging Face:

```bash
huggingface-cli login
```

## Development Checks

Useful checks before pushing:

```bash
git submodule status
uv sync --frozen
uv run python -c "import st_backbone, rl_post, stream_eval"
uv run python -m build
git status --short
```

The build command requires the `build` package to be available in the environment.
