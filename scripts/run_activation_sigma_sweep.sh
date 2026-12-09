#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
export HF_HOME="$PWD/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
unset AIHWKIT_USE_TRITON
RUN_ROOT="${RUN_ROOT:-runs/base-offline-100m-1ep-v1}"
DATA_ROOT="${DATA_ROOT:-data/base-fineweb-wikitext-100m-v1}"
# Prefer the existing plotting Python without changing the training environment.
PLOT_PY="${PLOT_PY:-python}"
if ! "$PLOT_PY" -c 'import matplotlib,numpy' >/dev/null 2>&1; then
  PLOT_PY="$PY"
  if ! "$PLOT_PY" -c 'import matplotlib,numpy' >/dev/null 2>&1; then
    "$PLOT_PY" -m pip install matplotlib
  fi
fi
"$PY" -u activation_sigma_sweep.py --run-root "$RUN_ROOT" --data-root "$DATA_ROOT" --gpus "${GPU0:-0}" "${GPU1:-1}"
"$PLOT_PY" scripts/plot_activation_sigma_sweep.py --input "$RUN_ROOT/activation-sigma-sweep"
# Record automated PDF QA results alongside the figures.
"$PLOT_PY" - "$RUN_ROOT/activation-sigma-sweep/figures" <<'PY'
from pathlib import Path
import subprocess,sys
root=Path(sys.argv[1]);skill=Path.home()/'.codex/skills/nature-figure/scripts'
for pdf in root.glob('*.pdf'):
    for name,script,args in [('text','audit_pdf_text.py',['--min-pt','5']),('collision','audit_figure_collisions.py',[])]:
        result=subprocess.run([sys.executable,str(skill/script),str(pdf),*args],capture_output=True,text=True)
        pdf.with_suffix(f'.{name}-audit.txt').write_text(result.stdout+result.stderr)
        if result.returncode:print(f'{pdf.name}: {name} audit needs review; see saved audit log.')
PY
