#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
export PIP_CACHE_DIR="$PWD/.cache/pip"
export HF_HOME="$PWD/.cache/huggingface"
mkdir -p vendor artifacts
"$PY" -m pip install wandb
# Preserve the exact revision installed so future runs can use the same source.
if [[ ! -d vendor/aihwkit-lightning/.git ]]; then
  git clone https://github.com/IBM/aihwkit-lightning.git vendor/aihwkit-lightning
fi
git -C vendor/aihwkit-lightning rev-parse HEAD > artifacts/aihwkit-revision.txt
"$PY" -m pip install ./vendor/aihwkit-lightning
"$PY" -c 'from huggingface_hub import snapshot_download; snapshot_download("HuggingFaceTB/SmolLM2-135M-Instruct")'
"$PY" -m pip check
"$PY" -m pip freeze > artifacts/requirements-installed.txt
"$PY" scripts/check_environment.py
