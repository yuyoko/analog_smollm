#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="$PWD/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE="${WANDB_MODE:-offline}"
unset AIHWKIT_USE_TRITON
PY="${PY:-python}"
export GPU0="${GPU0:-0}" GPU1="${GPU1:-1}"
"$PY" -u long_offline_suite.py --gpus "$GPU0" "$GPU1"
"$PY" -u activation_sigma_sweep.py --gpus "$GPU0" "$GPU1" --run-root runs/base-offline-100m-1ep-v1 --data-root data/base-fineweb-wikitext-100m-v1
bash scripts/run_activation_extension.sh
bash scripts/render_final_report.sh
