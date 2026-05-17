# SwiftST

## Multilingual training

Use the multilingual entrypoint when training on multiple datasets and language
pairs:

```bash
uv run zsh train_multilingual.sh 0,1 st_multi train_st dev_st \
  covost:en-zh \
  must-c:en-fr \
  must-c:en-nl
```

Each source has this format:

```text
<dataset>:<src_lang>-<tgt_lang>[:manifest_root[:audio_root[:train_split[:valid_split]]]]
```

By default, manifests are resolved under `data/<dataset>/<src_lang>-<tgt_lang>`.
Pass the first-priority training and validation split names after `wandb_name`:

```bash
uv run zsh train_multilingual.sh 0,1 st_multi train_st_asr_filtered dev_acl6060 \
  covost:en-zh \
  must-c:en-fr
```

If the first-priority split is missing, the dataset loader falls back to
`train_st` and `dev_st`, including suffixed CoVoST-style names such as
`train_st_ja_en.tsv` and `dev_st_ja_en.tsv`.

Multilingual sampling is controlled by `SAMPLING_ALPHA`:

```bash
SAMPLING_ALPHA=0.5 \
  uv run zsh train_multilingual.sh 0,1 st_multi train_st dev_st covost:en-zh must-c:en-fr
```

`1.0` follows raw data size. Lower values upsample lower-resource language
pairs; `0.5` is the default multilingual setting.

## XCOMET validation

SwiftST uses the main `.venv` for training. Do not commit `.comet-venv`; it is a
local helper environment for XCOMET validation only.

Create the main environment first:

```bash
uv sync
```

Then create the COMET environment:

```bash
./setup_comet_env.sh
```

`src/st_backbone/config.yaml` keeps COMET disabled by default:

```yaml
recipe:
  compute_comet: false
```

To enable XCOMET validation later, set `compute_comet: true`. The config points
validation to:

```yaml
recipe:
  comet_python: .comet-venv/bin/python
```

XCOMET-XL is a gated Hugging Face model. Before validation, log in and accept
the model terms on Hugging Face:

```bash
huggingface-cli login
```
