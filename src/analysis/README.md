# Analysis scripts

This directory contains analysis helpers for SimulEval output directories such as
`exp_results/simuleval_results/en-de/fixed-prefix/st_offline`.

Both scripts update only `scores.json`; they preserve existing keys and append or
overwrite their own analysis keys.

## Run all analyses

```bash
zsh src/analysis/run_analysis.sh en-de en-ja en-zh
```

Without language-pair arguments, the script scans every language-pair directory
under `exp_results/simuleval_results`.

Useful switches:

```bash
RUN_NLI=0 LIMIT=10 zsh src/analysis/run_analysis.sh en-de
POLICY_NAME=fixed-prefix EXP_NAME=st_offline zsh src/analysis/run_analysis.sh en-de
```

## Monotonicity

```bash
uv run python src/analysis/score_monotonicity.py \
  --output exp_results/simuleval_results/en-de/fixed-prefix/st_offline \
  --eval-data data/evaluation_data/en-de/simul_eval_acl \
  --root-path . \
  --awesome-align-command 'awesome-align --data_file {input} --output_file {output} --model_name_or_path bert-base-multilingual-cased --tokenizer_name bert-base-multilingual-cased --extraction softmax'
```

The Awesome Align command is a template. `{input}` is a temporary file containing
SpaCy-tokenized `source ||| target` pairs, and `{output}` is where the command
should write one alignment line per input pair, using Awesome Align's `i-j`
format. By default the launcher uses `bert-base-multilingual-cased` for both
`--model_name_or_path` and `--tokenizer_name`, which avoids Awesome Align's
unsupported new-tokenizer path. If `awesome-align` is not installed on `PATH`,
SimPOTrans automatically falls back to the `awesome-align` submodule and runs it
with the current Python interpreter. Set `SIMPOTRANS_AWESOME_ALIGN_DIR` or pass
`--awesome-align-command` to override this resolution.

`scores.json` keys:

- `mono_pred_mean`
- `mono_ref_mean`

Sentence-level monotonicity scores are written separately to `monotonicity_scores.jsonl` by default. Alignments are written separately to `monotonicity_alignments.jsonl` by default.

## NLI

```bash
uv run python src/analysis/score_nli.py \
  --output exp_results/simuleval_results/en-de/fixed-prefix/st_offline \
  --model joeddav/xlm-roberta-large-xnli \
  --batch-size 8 \
  --device auto
```

`scores.json` keys:

- `nli_ref_to_pred_mean`
- `nli_pred_to_ref_mean`
- `nli_ref_to_pred_contradiction_count`
- `nli_ref_to_pred_neutral_count`
- `nli_ref_to_pred_entailment_count`
- `nli_pred_to_ref_contradiction_count`
- `nli_pred_to_ref_neutral_count`
- `nli_pred_to_ref_entailment_count`

Sentence-level NLI scores are written separately to `nli_scores.jsonl` by default.
Each row includes entailment scores, predicted labels, and the full
`contradiction`/`neutral`/`entailment` probability distributions for both
directions.

SpaCy language models and Awesome Align are external runtime requirements. If a
SpaCy model is not installed, the monotonicity script falls back to `spacy.blank`
for tokenization.
