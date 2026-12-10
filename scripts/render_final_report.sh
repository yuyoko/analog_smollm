#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
"$PY" scripts/sample_silu_curves.py --output artifacts/silu-noise-curves --sigmas 0 .01 .03 .1
"$PY" scripts/sample_silu_curves.py --output artifacts/silu-noise-curves-high --sigmas .2 .5 .7 1
"$PY" scripts/render_final_report.py
