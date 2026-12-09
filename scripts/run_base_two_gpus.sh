#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
export HF_HOME="$PWD/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE AIHWKIT_USE_TRITON
if ! "$PY" -c 'import datasets' 2>/dev/null; then "$PY" -m pip install datasets; fi
"$PY" -u long_offline_suite.py --gpus "${GPU0:-0}" "${GPU1:-1}" \
  --train-blocks "${TRAIN_BLOCKS:-24576}" --epochs "${EPOCHS:-1}" \
  --data-root "${DATA_ROOT:-data/base-fineweb-wikitext-100m-v1}" \
  --run-root "${RUN_ROOT:-runs/base-offline-100m-1ep-v1}"
