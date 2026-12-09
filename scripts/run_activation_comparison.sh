#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
export HF_HOME="$PWD/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
unset AIHWKIT_USE_TRITON
TAG="${TAG:-$(date +%Y%m%d-%H%M%S)}"
read -r -a MODES_ARRAY <<< "${MODES:-ideal noise_only analog_curve analog_full}"
read -r -a POLICIES_ARRAY <<< "${POLICIES:-offline on-policy}"
for MODE in "${MODES_ARRAY[@]}"; do
  for POLICY in "${POLICIES_ARRAY[@]}"; do
    OUT="runs/activation-${MODE}-${POLICY}-${TAG}"
    "$PY" smollm_analog.py train \
      --data data/smollm-kd-4m.pt --output "$OUT" \
      --data-policy "$POLICY" --weight-clipping off --precalibrate-ranges \
      --steps "${STEPS:-128}" --train-seq-len "${TRAIN_SEQ_LEN:-512}" \
      --range-init-batches 0 --baseline-calibration-batches 32 \
      --noise-std 0.03 --lr "${LR:-5e-7}" --lr-end 1e-7 --seed 0 \
      --activation-mode "$MODE" --activation-layers "${LAYERS:-all}" \
      --activation-noise "${ACT_NOISE:-0.01}" --activation-segments "${SEGMENTS:-16}" \
      --activation-gain-std "${GAIN_STD:-0.01}" --activation-offset-std "${OFFSET_STD:-0.005}" \
      --activation-range-rms "${RANGE_RMS:-6}" --activation-output-bound "${OUTPUT_BOUND:-8}" \
      --eval-noise pcm --eval-seeds 0 1 2 3 4 5 6 7 8 9 \
      --wandb-name "activation-${MODE}-${POLICY}-${TAG}"
    "$PY" smollm_analog.py eval --checkpoint "$OUT" --data data/smollm-kd-4m.pt \
      --eval-noise gaussian --eval-sigmas 0 --eval-seeds 0 1 2 3 4 5 6 7 8 9 \
      --report-name evaluation-no-weight-noise.json \
      --wandb-name "activation-${MODE}-${POLICY}-${TAG}-zero-weight-noise"
  done
done
"$PY" scripts/summarize_activations.py --pattern "runs/activation-*-${TAG}" \
  --output "diagnostics/activation-comparison-${TAG}"
