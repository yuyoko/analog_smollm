#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
export HF_HOME="$PWD/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
unset AIHWKIT_USE_TRITON
"$PY" scripts/check_environment.py
# Smaller DATA BUDGET, with the paper's 4096-token sequence length.
# 1024 blocks = 4,194,304 train tokens; 32 held-out blocks are not trained on.
if [[ -f data/smollm-kd-4m.pt ]]; then
  "$PY" - <<'PY'
import torch
path = 'data/smollm-kd-4m.pt'
data = torch.load(path, map_location='cpu', weights_only=True)
if data.get('model') != 'HuggingFaceTB/SmolLM2-135M-Instruct':
    raise ValueError('Existing dataset belongs to a different model')
for split, expected in [('train', (1024, 4096)), ('eval', (32, 4096))]:
    if tuple(data[split].shape) != expected:
        raise ValueError(f'Unexpected {split} shape: {data[split].shape}, expected {expected}')
    if data[split].dtype not in (torch.int32, torch.int64):
        raise ValueError(f'Expected integer token IDs in {split}')
print(f'Reusing validated dataset: {path}', flush=True)
PY
else
  "$PY" smollm_analog.py generate \
    --seq-len 4096 --train-blocks 1024 --eval-blocks 32 \
    --generation-batch-size "${GENERATION_BATCH_SIZE:-8}" \
    --output data/smollm-kd-4m.pt
fi
# Frozen clean teacher + noisy student, pure KL, T=1, 2 dataset passes.
"$PY" smollm_analog.py train \
  --data data/smollm-kd-4m.pt \
  --output runs/smollm-kd-4m \
  --steps 2048 --accumulation 1 \
  --noise-std 0.03 \
  --range-init-batches 500 --baseline-calibration-batches 32 \
  --lr 5e-7 --warmup-ratio 0.016 --lr-end 1e-7 \
  --wandb-project analog-smollm --wandb-name smollm135m-kl-kd-4m
