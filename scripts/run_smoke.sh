#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
export HF_HOME="$PWD/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
# Pure PyTorch AIHWKIT backend; the string "0" is truthy in some upstream versions.
unset AIHWKIT_USE_TRITON
"$PY" scripts/check_environment.py
"$PY" -m unittest discover -s tests -v
"$PY" smollm_analog.py generate
"$PY" smollm_analog.py train --eval-seeds 0 1 2
"$PY" smollm_analog.py infer
