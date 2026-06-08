# SwiftST

SwiftST is a research codebase for streaming speech translation. It contains the SwiftST speech-to-text backbone, supervised and multilingual training recipes, RL post-training, streaming evaluation processors, analysis utilities, and a browser demo with optional TTS playback.

The repository is designed to be used from a source checkout with `uv`. Datasets, model checkpoints, generated samples, metrics, experiment outputs, and local virtual environments are intentionally kept outside Git.

## What Is Included

- `src/st_backbone`: SwiftST model code, dataset loading, prompts, and SFT training entrypoints.
- `src/rl_post`: offline and streaming GRPO-style post-training scripts and configs.
- `src/stream_eval`: streaming processors, SimulSense integration, and streaming evaluation scripts.
- `src/simul_eval`: SimulEval-style policies and scoring helpers.
- `src/analysis`: monotonicity, NLI, and plotting utilities.
- `src/tts`: SwiftST-owned TTS backends and compatibility wrappers.
- `demo`: local WebSocket server and browser UI for interactive streaming translation.
- `scripts`: environment setup and model download helpers.
- `third_party`: Git submodules for `MAGIC-TTS`, `CosyVoice`, and `awesome-align`.

## Quick Start

Clone with submodules:

```bash
git clone --recurse-submodules <swiftst-repo-url>
cd SwiftST
```

> If the repository was cloned without submodules, initialize them afterwards:
>
> ```bash
> git submodule sync --recursive
> git submodule update --init --recursive
> ```

- Set up the full local environment:

  ```bash
  bash scripts/setup_env.sh
  ```

> The setup script initializes submodules, runs `uv sync`, creates the COMET helper environment, creates the isolated CosyVoice environment, and downloads the CosyVoice 3 model into `checkpoints/cosyvoice3`.
>
> Useful setup overrides:
>
> ```bash
> SKIP_COMET=1 bash scripts/setup_env.sh
> SKIP_COSYVOICE=1 bash scripts/setup_env.sh
> SKIP_COSYVOICE_MODEL=1 bash scripts/setup_env.sh
> PYTHON_VERSION=3.10 bash scripts/setup_env.sh
> ```
>
> For a lighter setup, install only the main environment:
>
> ```bash
> uv sync
> ```

## Local Files

These paths are local-only and ignored by Git:

- `data/`
- `checkpoints/`
- `exp_results/`
- `outputs/`
- `runs/`, `wandb/`, `lightning_logs/`, `tensorboard/`
- `.venv/`, `.comet-venv/`, `.cosyvoice-venv/`
- `tests/*_samples/`

Do not commit datasets, model weights, generated audio, benchmark plots, or local environment directories.

## Data Layout

Training data is normally resolved under:

```text
data/<dataset>/<src_lang>-<tgt_lang>/
```

Each split can be TSV or JSONL. For TSV manifests, common split names include `train_st.tsv` and `dev_st.tsv`; suffixed CoVoST-style names such as `train_st_ja_en.tsv` are also supported. Relative audio paths are resolved under the configured `audio_root`.

The default config uses placeholder paths in `src/st_backbone/config.yaml`. Override them through scripts, environment variables, or a local config copy.

## Supervised Training

Run commands from the repository root. The current training shell scripts expect `ROOT_PATH` to point at the repository root, so set it explicitly when invoking them.

Single-pair SFT:

```bash
ROOT_PATH=$(pwd) uv run zsh src/st_backbone/train_monolingual.sh \
  en de covost 0 train_st dev_st st_en_de
```

Arguments:

```text
<src_lang> <tgt_lang> <dataset> <devices|cpu> <train_split> <valid_split> <wandb_name> [master_port]
```

Useful overrides:

```bash
DATA_ROOT=/path/to/data/covost/en-de \
OUTPUT_DIR=checkpoints/covost/st_en_de \
VALIDATE_CHECKPOINT_EVERY_N_STEPS=2000 \
ROOT_PATH=$(pwd) uv run zsh src/st_backbone/train_monolingual.sh \
  en de covost 0 train_st dev_st st_en_de
```

Multilingual SFT:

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

Sampling is controlled by `SAMPLING_ALPHA`; `0.5` is the default multilingual setting and upsamples lower-resource language pairs.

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

Use `none` for the XCOMET device to disable XCOMET reward scoring. If XCOMET is enabled, authenticate with Hugging Face and accept the gated model terms first.

## Evaluation

SimulEval-style evaluation:

```bash
uv run zsh src/simul_eval/eval_naive.sh \
  en zh 0 simul_eval_acl checkpoints/covost/st_backbone/checkpoints/step_6000
```

Streaming SimulSense evaluation:

```bash
THRESHOLDS="1.0" uv run zsh src/stream_eval/eval_simulsense.sh \
  en zh 0 stream_eval_acl checkpoints/multilingual/rl_stream/best simulsense_2
```

Evaluation data is expected under:

```text
data/evaluation_data/<src_lang>-<tgt_lang>/<eval_data_name>/
```

The SimulSense evaluator expects files such as `src.txt`, `src_segments.txt`, `tgt_segments.txt`, and `acl6060.yaml` in that directory. The default SimulSense checkpoint path is `checkpoints/simulsense`.

## Analysis

Analysis scripts live in `src/analysis`; see `src/analysis/README.md` for task-specific examples.

The monotonicity pipeline first tries an installed `awesome-align` command. If it is not on `PATH`, SwiftST falls back to the submodule at `third_party/awesome-align`. You can override that location with `SWIFTST_AWESOME_ALIGN_DIR` or pass `--awesome-align-command` directly.

## Browser Demo

Start the local WebSocket server and browser UI:

```bash
uv run zsh demo/run_demo.sh 0
```

Common variants:

```bash
uv run zsh demo/run_demo.sh cpu false
uv run zsh demo/run_demo.sh 0 true
uv run zsh demo/run_demo.sh 0 false beam
DEVICE=0 TTS_ENABLED=true uv run zsh demo/run_demo.sh
```

The default server config is `demo/config/server.yaml`; the default speech processor config is `demo/config/simulsense_vad.yaml`. Before running the demo, prepare or override these paths:

```yaml
checkpoint: checkpoints/multilingual/rl_stream/best
simulsense_path: checkpoints/simulsense
```

Open the printed local URL after the server starts.

## TTS Backends

The demo can synthesize translated text through `src/tts` backends.

MagicTTS defaults:

```yaml
tts:
  common:
    backend: magictts
  magictts:
    magictts_dir: third_party/MAGIC-TTS
    magictts_checkpoint: third_party/MAGIC-TTS/checkpoints/magictts_36k.pt
```

Place the MagicTTS checkpoint locally under `third_party/MAGIC-TTS/checkpoints/`, or override `tts.magictts.magictts_checkpoint`.

CosyVoice 3 runs in `.cosyvoice-venv` so its pinned dependencies do not conflict with the main SwiftST environment. To prepare only CosyVoice:

```bash
git submodule update --init --recursive third_party/CosyVoice
bash scripts/setup_cosyvoice_env.sh
uv run python scripts/download_cosyvoice3.py
```

Generate a quick CosyVoice sample:

```bash
./.cosyvoice-venv/bin/python tests/generate_cosyvoice3_samples.py
```

Generated samples are written under `tests/cosyvoice3_samples/` and ignored by Git.

## Optional COMET / XCOMET

SwiftST uses the main `.venv` for training. `.comet-venv` is a separate helper environment for COMET/XCOMET validation.

Create it with:

```bash
bash scripts/setup_comet_env.sh
```

`src/st_backbone/config.yaml` keeps COMET disabled by default:

```yaml
recipe:
  compute_comet: false
  comet_python: .comet-venv/bin/python
```

XCOMET-XL is a gated Hugging Face model. Log in before enabling it:

```bash
huggingface-cli login
```

## Development Checks

Useful checks before pushing:

```bash
git status --short
git submodule status
uv lock --check
uv sync --frozen
uv run pytest tests/test_tts_demo.py
uv run python -c "import st_backbone, rl_post, stream_eval, tts"
```

To inspect ignored generated sample directories:

```bash
git status --ignored --short tests
```
