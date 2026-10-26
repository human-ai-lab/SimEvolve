#!/usr/bin/env python3
"""Export a public source snapshot without development history or local files."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PACKAGING = ROOT / "packaging"
TOP_FILES = {".gitignore", ".python-version", "LICENSE", "pyproject.toml", "uv.lock"}
PREFIXES = (
    "src/rl_post/", "src/st_backbone/", "src/simul_eval/", "src/stream_eval/",
    "src/tts/", "src/utils/", "demo/", "scripts/", "third_party/WhisperRT-Streaming/",
)


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def replace(root: Path, filename: str, old: str, new: str) -> None:
    path = root / filename
    text = path.read_text()
    if old not in text:
        raise RuntimeError(f"Release transformation no longer matches: {filename}")
    path.write_text(text.replace(old, new))


def build(output: Path) -> None:
    revision = git("rev-parse", "HEAD").decode().strip()
    for entry in git("ls-tree", "-rz", revision).split(b"\0"):
        if not entry:
            continue
        metadata, raw_path = entry.split(b"\t", 1)
        mode, kind, blob = metadata.decode().split()
        name = raw_path.decode()
        if kind != "blob" or mode not in {"100644", "100755"}:
            continue
        if name not in TOP_FILES and not name.startswith(PREFIXES):
            continue
        if name.startswith("src/tts/prompt/"):
            continue
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(git("cat-file", "blob", blob))
        path.chmod(int(mode[-3:], 8))

    # Preserve the rest of the processor configuration while removing recordings.
    config = output / "demo/config/processor_vad.yaml"
    text = config.read_text()
    start = text.index("      - id: Frieda\n")
    end = text.index("  cosyvoice3:\n", start)
    text = text[:start] + text[end:]
    text = text.replace("checkpoints/multilingual/rl_stream_comet_mono_ngram/best",
                        "checkpoints/multilingual/rl_stream/best")
    text = text.replace("# checkpoint: checkpoints/multilingual/ja_en/best\n", "")
    config.write_text(text)

    for path in (output / "src").rglob("*.sh"):
        text = path.read_text().replace("${WANDB_MODE:-online}", "${WANDB_MODE:-offline}")
        text = text.replace("WANDB_MODE                          Default: online",
                            "WANDB_MODE                          Default: offline")
        path.write_text(text)
    for name in ("src/rl_post/config.yaml", "src/rl_post/offline_config.yaml"):
        path = output / name
        path.write_text(path.read_text().replace("wandb:\n  enabled: true", "wandb:\n  enabled: false"))
    replace(output, "src/st_backbone/config.yaml", "    wandb:\n      enabled: true",
            "    wandb:\n      enabled: false")
    replace(output, "demo/config/server.yaml", "metrics:\n  enabled: true",
            "metrics:\n  enabled: false")
    replace(output, "demo/run_demo.sh", "${CLOUDFLARE_TUNNEL:-true}",
            "${CLOUDFLARE_TUNNEL:-false}")
    replace(output, "demo/run_demo.sh",
            "Cloudflare quick tunnel is enabled by default and exposes one public link for UI, ST websocket, and TTS audio websocket. Set CLOUDFLARE_TUNNEL=false for local-only mode.",
            "The demo is local-only by default. Set CLOUDFLARE_TUNNEL=true to create a public link.")
    replace(output, "src/stream_eval/run_omnisteval_longform.sh",
            'zsh "${ROOT_PATH}/src/analysis/run_metricx_eval.sh"',
            'bash "${ROOT_PATH}/scripts/evaluate_metricx.sh"')
    replace(output, "scripts/setup_env.sh",
            'run_step "Initialize git submodules" git submodule update --init --recursive',
            'run_step "Fetch pinned third-party sources" bash scripts/fetch_third_party.sh')
    replace(output, "scripts/setup_env.sh", "${SKIP_CLOUDFLARED:-0}", "${SKIP_CLOUDFLARED:-1}")
    replace(output, "scripts/setup_env.sh", 'uv sync\n', 'uv sync --frozen\n')
    replace(output, "scripts/setup_cosyvoice_env.sh",
            "Run git submodule update --init --recursive third_party/CosyVoice first.",
            "Run bash scripts/fetch_third_party.sh first.")
    path = output / "scripts/setup_cosyvoice_env.sh"
    text = path.read_text()
    text = text[:text.index('echo "Generate the official sample with:')]
    path.write_text(text)

    # No gitlinks or submodule worktrees enter the release archive.
    dependencies = []
    urls = {
        "MAGIC-TTS": "https://github.com/yongaifadian1/MAGIC-TTS.git",
        "awesome-align": "https://github.com/neulab/awesome-align.git",
        "CosyVoice": "https://github.com/FunAudioLLM/CosyVoice.git",
    }
    for name, url in urls.items():
        tree = git("ls-tree", revision, f"third_party/{name}").decode().split()
        if tree[:2] != ["160000", "commit"]:
            raise RuntimeError(f"Expected pinned submodule: {name}")
        dependencies.append({"path": f"third_party/{name}", "url": url, "revision": tree[2]})
    (output / "third_party/sources.json").write_text(json.dumps(dependencies, indent=2) + "\n")
    with (output / ".gitignore").open("a") as stream:
        stream.write("\n# Fetched upstream repositories and private runtime inputs\n"
                     "third_party/MAGIC-TTS/\nthird_party/awesome-align/\nthird_party/CosyVoice/\n"
                     "OmniSTEval/\nsrc/tts/prompt/\n*.wav\n*.mp3\n*.flac\n")
    for source in (PACKAGING / "overrides").rglob("*"):
        if source.is_file():
            target = output / source.relative_to(PACKAGING / "overrides")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            target.chmod(0o755 if target.suffix == ".sh" else 0o644)
    manifest = {
        str(path.relative_to(output)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(output.rglob("*")) if path.is_file()
    }
    (output / "RELEASE_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    output = PACKAGING / "SimPOTrans"
    if output.exists():
        raise SystemExit("packaging/SimPOTrans already exists; move it aside before rebuilding.")
    with tempfile.TemporaryDirectory(prefix="simpotrans-release-") as temporary:
        stage = Path(temporary) / "SimPOTrans"
        stage.mkdir()
        build(stage)
        subprocess.run(["python3", str(stage / "scripts/check_release.py")], cwd=stage, check=True)
        shutil.copytree(stage, output)
    archive = PACKAGING / "SimPOTrans-source.tar.gz"
    # Fixed ordering/timestamps and anonymous owners make archives reproducible.
    with archive.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as tar:
            for path in sorted(output.rglob("*")):
                if not path.is_file():
                    continue
                content = path.read_bytes()
                info = tarfile.TarInfo("SimPOTrans/" + str(path.relative_to(output)))
                info.size = len(content)
                info.mode = path.stat().st_mode & 0o777
                tar.addfile(info, io.BytesIO(content))
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    (PACKAGING / "SHA256SUMS").write_text(f"{digest}  {archive.name}\n")
    print(f"Release ready: {output.name}/ ({len(list(output.rglob('*')))} entries)")
    print(f"Archive: {archive.name}; SHA256: {digest}")


if __name__ == "__main__":
    main()
