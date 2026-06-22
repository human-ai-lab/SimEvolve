#!/usr/bin/env bash
set -euo pipefail

ROOT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"

SKIP_SUBMODULES="${SKIP_SUBMODULES:-0}"
SKIP_MAIN_SYNC="${SKIP_MAIN_SYNC:-0}"
SKIP_COMET="${SKIP_COMET:-0}"
SKIP_OMNISTEVAL="${SKIP_OMNISTEVAL:-0}"
SKIP_COSYVOICE="${SKIP_COSYVOICE:-0}"
SKIP_COSYVOICE_MODEL="${SKIP_COSYVOICE_MODEL:-0}"

run_step() {
  local title="$1"
  shift
  echo
  echo "==> ${title}"
  "$@"
}

is_enabled_skip() {
  local value
  value="$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')"
  case "${value}" in
    1|true|yes|on) return 0 ;;
    *) return 1 ;;
  esac
}

require_command() {
  local command_name="$1"
  if ! command -v "${command_name}" >/dev/null 2>&1; then
    echo "Required command not found: ${command_name}" >&2
    exit 1
  fi
}

cd "${ROOT_PATH}"

require_command git
require_command uv

export PYTHON_VERSION

echo "SwiftST environment setup"
echo "Root: ${ROOT_PATH}"
echo "Python: ${PYTHON_VERSION}"

if ! is_enabled_skip "${SKIP_SUBMODULES}"; then
  run_step "Initialize git submodules" git submodule update --init --recursive
else
  echo "Skipping submodule initialization."
fi

if ! is_enabled_skip "${SKIP_MAIN_SYNC}"; then
  run_step "Sync main uv environment" uv sync
else
  echo "Skipping main uv environment sync."
fi

if ! is_enabled_skip "${SKIP_COMET}"; then
  run_step "Set up COMET environment" bash scripts/setup_comet_env.sh
else
  echo "Skipping COMET environment setup."
fi

if ! is_enabled_skip "${SKIP_OMNISTEVAL}"; then
  run_step "Set up OmniSTEval environment" bash scripts/setup_omnisteval_env.sh
else
  echo "Skipping OmniSTEval environment setup."
fi

if ! is_enabled_skip "${SKIP_COSYVOICE}"; then
  run_step "Set up CosyVoice environment" bash scripts/setup_cosyvoice_env.sh

  if ! is_enabled_skip "${SKIP_COSYVOICE_MODEL}"; then
    run_step "Download CosyVoice 3 model" uv run python scripts/download_cosyvoice3.py
  else
    echo "Skipping CosyVoice 3 model download."
  fi
else
  echo "Skipping CosyVoice environment setup."
fi

echo
echo "Environment setup complete."
echo "Useful overrides:"
echo "  PYTHON_VERSION=3.10 bash scripts/setup_env.sh"
echo "  SKIP_COSYVOICE_MODEL=1 bash scripts/setup_env.sh"
echo "  SKIP_COMET=1 SKIP_OMNISTEVAL=1 SKIP_COSYVOICE=1 bash scripts/setup_env.sh"
