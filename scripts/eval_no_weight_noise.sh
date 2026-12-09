#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
export HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
unset AIHWKIT_USE_TRITON
# sigma=0 disables extra weight perturbations; analog I/O quantization stays on.
# No stochastic weight noise remains, so a single seed suffices.
"$PY" smollm_analog.py eval \
  --checkpoint runs/smollm-kd-4m \
  --data data/smollm-kd-4m.pt \
  --eval-noise gaussian --eval-sigmas 0 --eval-seeds 0 \
  --report-name evaluation-no-weight-noise.json \
  --wandb-project analog-smollm \
  --wandb-name smollm135m-kl-kd-4m-no-weight-noise
