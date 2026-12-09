#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
export HF_HOME="$PWD/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE AIHWKIT_USE_TRITON
if ! "$PY" -c 'import datasets' 2>/dev/null; then
  "$PY" -m pip install datasets
fi
"$PY" prepare_fineweb.py
"$PY" offline_suite.py --corpus fineweb --execute
