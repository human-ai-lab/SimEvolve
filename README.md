# SwiftST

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
