# Release packaging

Run from the development repository root:

```bash
python3 packaging/build_release.py
```

The builder exports an explicit set of committed source directories from `HEAD`,
applies the release files in `overrides/`, and validates the result. It writes:

- `SimEvolve/`: the standalone public repository contents.
- `SimEvolve-source.tar.gz`: the same contents, without Git history or archive owner information.
- `SHA256SUMS`: the archive checksum.

Only these generated outputs are intended for publication. The development
repository and its history retain local research material. No remote is updated
by this workflow. Generated outputs are ignored by Git; the builder and release
overrides are versioned here. To rebuild, move the existing `SimEvolve/` directory
aside first; the builder refuses to overwrite it.

The allowlist includes training, inference, standard evaluation, demo code,
dependency metadata, and the vendored WhisperRT runtime with its license.
It excludes analysis code, original data examples, voice recordings and
transcripts, models, results, environments, caches, tests containing local
artifacts, submodule working trees, and Git metadata. External repositories are
downloaded separately at recorded revisions by the release setup script.

Release adjustments use offline experiment tracking and a local-only demo by
default, remove personal voice presets, and replace the evaluation call into the
excluded analysis directory with a direct MetricX evaluation entry point.
README examples describe the actual SimEvolve entry points and link to the
released model repository; the paper link is intentionally omitted.

The release checker validates syntax, private path/credential patterns, excluded
files, and the file checksum manifest. These checks do not replace GPU training
or inference with separately prepared models and datasets. Upstream attribution
and license notices are retained, including WhisperRT's noncommercial terms.
