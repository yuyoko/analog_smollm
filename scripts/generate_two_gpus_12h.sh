#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
OUT="${OUT:-data/smollm-expansion-$(date +%Y%m%d-%H%M%S)}"
echo "Saving shards and merged dataset to: $OUT"
"$PWD/.conda/smollm-analog/bin/python" scripts/generate_budget.py \
  --gpus 0,1 --hours "${HOURS:-12}" --batch-size "${GENERATION_BATCH_SIZE:-32}" \
  --shard-blocks 256 --output "$OUT"
