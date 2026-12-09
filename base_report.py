import argparse,csv,json
from pathlib import Path
from base_offline_suite import MODES
p=argparse.ArgumentParser();p.add_argument('--tag',choices=['noclip','clip25'],default='noclip');a=p.parse_args()
rows=[];examples=[]
for mode in MODES:
    root=Path(f'runs/base-fineweb-{mode}-{a.tag}-v1')
    for kind in ['last','best']:
        for noise in ['pcm','gaussian']:
            f=root/f'wikitext-{kind}-{noise}.json'
            if not f.exists():continue
            report=json.loads(f.read_text())
            for r in report['summary']:rows.append(dict(mode=mode,weights=kind,**r))
    f=root/'examples.json'
    if f.exists():examples.append((mode,json.loads(f.read_text())))
out=Path(f'diagnostics/base-wikitext-{a.tag}');out.parent.mkdir(exist_ok=True)
lines=['# SmolLM2-135M base: WikiText-2 raw test','',
       'FineWeb-only KD and checkpoint selection. WikiText test is not used to select best. 10 paired hardware seeds; mean ± sample SD. Context 4096, stride 4095, all test tokens except the first scored once; tail retained.',
       '', '| Mode | Checkpoint | Weight noise | Model | NLL | PPL |', '|---|---|---|---|---:|---:|']
for r in rows:
    n=f"{r['nll_mean']:.4f} ± {r['nll_std']:.4f}"
    pp='NA' if r['perplexity_mean'] is None else f"{r['perplexity_mean']:.4f} ± {r['perplexity_std']:.4f}"
    lines.append(f"| {r['mode']} | {r['weights']} | {r['noise_model']} | {r['model']} | {n} | {pp} |")
if rows:
    with out.with_suffix('.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
else:lines+=['','Results pending.']
for mode,ex in examples:
    lines+=['',f'## {mode}: base-model text continuation']
    for r in ex['rows']:lines+=['',f"{r['model']} / {r['weight_noise']}: {r['prompt']}",'',r['response']]
out.with_suffix('.md').write_text('\n'.join(lines)+'\n');print(out.with_suffix('.md'))
