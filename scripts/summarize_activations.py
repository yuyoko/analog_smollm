"""Collect finished activation experiments without re-running evaluation."""
import argparse
import csv
import glob
import json
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--pattern',default='runs/activation-*')
p.add_argument('--output',default='diagnostics/activation-comparison')
a=p.parse_args()
rows=[]
for directory in sorted(glob.glob(a.pattern)):
    run=Path(directory)
    for filename in ('metrics.json','evaluation-no-weight-noise.json'):
        path=run/filename
        if not path.exists(): continue
        report=json.loads(path.read_text())
        for r in report.get('summary',[]):
            rows.append(dict(run=run.name,report=filename,**r))
if not rows: raise SystemExit('No completed reports matched')
out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
with out.with_suffix('.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
lines=['# Activation experiment comparison','',
       'Each seed is a paired hardware/noise instance. Teacher is deterministic. SD is sample SD.',
       'Only compare runs with matching training/evaluation/calibration budgets; see individual run configs.','',
       '| Run | Weight noise | Model | Seeds | NLL mean ± SD | PPL mean ± SD |',
       '|---|---|---|---:|---:|---:|']
def fmt(v): return 'NA' if v is None else f'{v:.4f}'
for r in rows:
    noise=r['noise_model'] if r['sigma'] is None else f"{r['noise_model']} σ={r['sigma']}"
    lines.append(f"| {r['run']} | {noise} | {r['model']} | {r['seeds']} | {fmt(r['nll_mean'])} ± {fmt(r['nll_std'])} | {fmt(r['perplexity_mean'])} ± {fmt(r['perplexity_std'])} |")
out.with_suffix('.md').write_text('\n'.join(lines)+'\n')
print(out.with_suffix('.md'))
