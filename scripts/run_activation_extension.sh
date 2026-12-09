#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="$PWD/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
unset AIHWKIT_USE_TRITON
mkdir -p runs/base-offline-100m-activation-extension-v1
exec flock -n runs/base-offline-100m-activation-extension-v1/.suite.lock "${PY:-python}" -u activation_extension.py "$@"
