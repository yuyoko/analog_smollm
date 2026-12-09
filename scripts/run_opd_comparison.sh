#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
export HF_HOME="$PWD/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
unset AIHWKIT_USE_TRITON
# Controlled extension, not the original paper protocol. Both arms start fresh.
# Default pilot: 128 x 512 train tokens; full original held-out evaluation.
# Set STEPS=2048 TRAIN_SEQ_LEN=4096 for the prior run's training-token budget.
TAG="${TAG:-$(date +%Y%m%d-%H%M%S)}"
for POLICY in offline on-policy; do
  OUT="runs/smollm-${POLICY}-noclip-${TAG}"
  "$PY" smollm_analog.py train \
    --data data/smollm-kd-4m.pt --output "$OUT" \
    --data-policy "$POLICY" --weight-clipping off --precalibrate-ranges \
    --steps "${STEPS:-128}" --train-seq-len "${TRAIN_SEQ_LEN:-512}" \
    --range-init-batches 0 --baseline-calibration-batches 32 \
    --noise-std 0.03 --lr 5e-7 --lr-end 1e-7 --seed 0 \
    --eval-noise pcm --eval-seeds 0 1 2 3 4 5 6 7 8 9 \
    --wandb-name "smollm-${POLICY}-noclip-${TAG}"
  "$PY" smollm_analog.py eval --checkpoint "$OUT" --data data/smollm-kd-4m.pt \
    --eval-noise gaussian --eval-sigmas 0 --eval-seeds 0 \
    --report-name evaluation-no-weight-noise.json \
    --wandb-name "smollm-${POLICY}-noclip-${TAG}-zero-noise"
done
