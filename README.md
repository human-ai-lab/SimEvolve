<div align="center">

# SimEvolve: Self-Evolving Simultaneous Speech Translation Capabilities from Offline Data Without Explicit Latency Optimization

[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Model-SimEvolve-yellow)](https://huggingface.co/tan-ht/SimEvolve)
[![Demo](https://img.shields.io/badge/Demo-Website-green)](https://tan-ht.github.io/naist-simulst-demo/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

</div>

---

## 🔥 Overview

**SimEvolve** is a two-stage reinforcement learning (RL) framework based on Group Relative Policy Optimization (GRPO) that enables an offline LLM-based speech translation (ST) model to **self-evolve dialogue-style simultaneous speech translation (SimulST)** capabilities using **only standard offline ST data**.

Unlike existing LLM-based SimulST approaches that depend on synthesized read/write trajectories, temporal supervision, or explicit joint optimization of quality and latency, SimEvolve allows the model to freely explore simultaneous translation behaviors from self-generated multi-turn trajectories.

## Quick Start

### Installation

- Clone with submodules:

  ```bash
  git clone --recurse-submodules https://github.com/human-ai-lab/SimPOTrans.git SimEvolve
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

OmniSTEval longform evaluation runs reference-based MetricX-24 by default after
BLEU/chrF/COMET. It uses the aligned <code>src_segments.txt</code> from the
evaluation data directory. The <code>MetricX-24</code> value stored in
<code>scores.tsv</code> is the negated official error score: it is in
<code>[-25, 0]</code> and **higher is better**. Set
<code>RUN_METRICX=0</code> to skip it.

To add MetricX-24 to existing OmniSTEval results without rerunning inference:

~~~bash
zsh src/analysis/run_metricx_eval.sh \
  exp_results/policy_compare/acl6060/en-de/InfiniSST_reproduce \
  0
~~~

The same entry point supports offline SimulEval `instances.log` results. Pass
the aligned source text explicitly; for the training-stage comparison, run:

~~~bash
for lang_pair in en-de en-ja en-zh; do
  zsh src/analysis/run_metricx_eval.sh \
    "exp_results/train_stage_compare/${lang_pair}/offline" \
    data/acl6060_src_text.txt \
    0
done
~~~

For offline results, the score is added to both the horizontal
<code>scores.tsv</code> and <code>scores.json</code>. Per-segment scores and
reproducibility metadata are written as <code>metricx_scores.jsonl</code> and
<code>metricx_metadata.json</code> beside each <code>instances.log</code>.

The script resolves the language pair for each OmniSTEval output and defaults to
<code>data/evaluation_data/&lt;src&gt;-&lt;tgt&gt;/&lt;eval_data&gt;/src_segments.txt</code>.
For a mixed result root, MetricX automatically selects the ACL, MCIF, or
MuST-C source using both the language pair and the number of evaluated
segments. Candidates with the same size are accepted only when their content
hashes are identical.
Mixed roots such as <code>exp_results/</code> are supported. When an older
result path omits the language pair, the source is used only if all candidate
evaluation source files are content-identical.
Use <code>METRICX_SOURCE_SENTENCES_FILE</code> for a nonstandard source path.
The source file must have exactly the same segment count as each discovered
<code>instances.resegmented.jsonl</code> or <code>instances.log</code>. Use
<code>FORCE=1</code> to replace
current MetricX output. The default model is
<code>google/metricx-24-hybrid-xxl-v2p6-bfloat16</code>; override it with
<code>METRICX_MODEL</code> and adjust <code>METRICX_BATCH_SIZE</code> when
needed. Empty hypotheses are retained and scored as poor translations rather
than causing the experiment to fail.

Evaluation data is expected under:

```text
data/evaluation_data/<src_lang>-<tgt_lang>/<eval_data_name>/
```
