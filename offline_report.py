"""One table of all offline results; pending and unrecoverable values stay explicit."""
import csv,json,statistics
from pathlib import Path
from offline_suite import RUNS,audit,export_legacy_last


def main():
    import argparse,offline_suite
    p=argparse.ArgumentParser()
    p.add_argument('--corpus',choices=['synthetic','fineweb'],default='synthetic')
    args=p.parse_args()
    offline_suite.configure_corpus(args.corpus)
    runs=offline_suite.RUNS
    rows=[];examples=[]
    for mode,directory in runs.items():
        root=Path(directory)
        if not (root/'metrics.json').exists():
            rows.append(dict(mode=mode,weights='last/best',condition='pending',model='pending',seeds=0,nll_mean=None,nll_std=None,ppl_mean=None,ppl_std=None,status='not trained'))
            continue
        audit(json.loads((root/'run_config.json').read_text()),mode)
        export_legacy_last(root)
        for kind in ['last','best']:
            if not (root/f'{kind}_model.pt').exists():
                rows.append(dict(mode=mode,weights=kind,condition='unavailable',model='student_after',seeds=0,nll_mean=None,nll_std=None,ppl_mean=None,ppl_std=None,status='historical checkpoints not saved; not reconstructed'))
                continue
            for condition in ['pcm','gaussian']:
                fn=('metrics.json' if condition=='pcm' else 'evaluation-no-weight-noise.json') if kind=='last' else f'evaluation-best-{condition}.json'
                if not (root/fn).exists():
                    rows.append(dict(mode=mode,weights=kind,condition=condition,model='pending',seeds=0,nll_mean=None,nll_std=None,ppl_mean=None,ppl_std=None,status='evaluation pending'));continue
                report=json.loads((root/fn).read_text())
                for group in ['teacher_digital','student_before','student_analog']:
                    r=report[group];r=r if isinstance(r,list) else [r]
                    deterministic=group=='teacher_digital' or (mode=='ideal' and condition=='gaussian')
                    if len(r)==1 and deterministic:r=[dict(r[0],seed=i) for i in range(10)]
                    if len(r)!=10 or any(x['tokens']!=131040 for x in r):raise ValueError(f'Wrong full test protocol in {root/fn}')
                    if not deterministic and sorted(x['seed'] for x in r)!=list(range(10)):raise ValueError('Nonpaired seeds')
                    nll=[x['nll'] for x in r];ppl=[x['perplexity'] for x in r]
                    if any(x is None for x in ppl):raise ValueError('Nonfinite PPL: inspect report')
                    rows.append(dict(mode=mode,weights=kind,condition=condition,model=group,seeds=10,
                         nll_mean=statistics.mean(nll),nll_std=statistics.stdev(nll),
                         ppl_mean=statistics.mean(ppl),ppl_std=statistics.stdev(ppl),
                         status='deterministic result reused' if deterministic else 'measured paired hardware seeds'))
        for fn in ['examples.json','examples-cpu.json']:
            if (root/fn).exists():
                ex=json.loads((root/fn).read_text())
                examples.append((mode,ex));break
    out=Path(offline_suite.REPORT);out.parent.mkdir(exist_ok=True)
    with out.with_suffix('.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lines=[f'# Offline KD ({args.corpus}): current full-test results','',
      'Same 32×4096 held-out tokens (131040 scored), paired hardware seeds 0–9, mean ± sample SD. Gaussian means sigma=0 (no additional weight noise); activation errors and linear quantization remain. Teacher and deterministic zero-noise ideal results are reused across seed rows.',
      'Last-model comparison is the primary fair comparison. Historical best is unavailable; new best is selected on separate generated validation tokens with PCM seeds 100–109. Do not interpret historical last versus new best as a matched checkpoint-selection experiment.','',
      '| Mode | Weights | Weight noise | Model | NLL mean ± SD | PPL mean ± SD | Status |',
      '|---|---|---|---|---:|---:|---|']
    for r in rows:
        n='—' if r['nll_mean'] is None else f"{r['nll_mean']:.4f} ± {r['nll_std']:.4f}"
        p='—' if r['ppl_mean'] is None else f"{r['ppl_mean']:.4f} ± {r['ppl_std']:.4f}"
        lines.append(f"| {r['mode']} | {r['weights']} | {r['condition']} | {r['model']} | {n} | {p} | {r['status']} |")
    lines+=['','## Fixed generation examples','','Greedy decoding, 48 new tokens maximum; hardware seed 0. Examples can be truncated and are not benchmark scores.','', 'Outputs are reproduced verbatim, including errors and empty responses. Current samples exhibit repetition and instruction failures: improved synthetic-token PPL is not proof of restored instruction following.']
    for mode,ex in examples:
        lines+=['',f"### {mode} ({ex['device']}, {ex['precision']})"]
        for r in ex['rows']:
            lines+=['',f"**{r['model']} / {r['weight_noise']}**",'',f"Prompt: {r['prompt']}",'',r['response']]
    if not examples:lines+=['','Generation examples pending.']
    if args.corpus=='fineweb':
        lines.insert(2,'FineWeb document-disjoint KD train/validation/test splits; not guaranteed unseen during teacher pretraining. These scores are not directly comparable to synthetic-test PPL.')
        lines=[line.replace('Last-model comparison is the primary fair comparison. Historical best is unavailable; new best is selected on separate generated validation tokens with PCM seeds 100–109. Do not interpret historical last versus new best as a matched checkpoint-selection experiment.',
            'All four modes use the same fixed FineWeb splits and training budget. Last models are the primary comparison. Best models are selected only on the separate FineWeb validation documents with PCM seeds 100–109.') for line in lines]
    out.with_suffix('.md').write_text('\n'.join(lines)+'\n');print(out.with_suffix('.md'))

if __name__=='__main__':main()
