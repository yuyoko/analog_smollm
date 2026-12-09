#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="$PWD/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
unset AIHWKIT_USE_TRITON
"$PWD/.conda/smollm-analog/bin/python" offline_suite.py --execute
