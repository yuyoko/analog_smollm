"""Paired hardware-seed reports; teacher is deterministic, not independent replicas."""
import csv
import statistics
from pathlib import Path


def enrich_report(report, cfg):
    seeds = sorted({r['seed'] for r in report['student_before']})
    report['seed_protocol'] = 'Paired hardware/noise seeds, not independent fine-tuning runs. Digital teacher computed once and reused.'
    report['activation_config'] = {k:v for k,v in cfg.items() if k.startswith('activation_')}
    report['teacher_by_seed'] = [dict(seed=seed, **report['teacher_digital']) for seed in seeds]
    rows = []
    before = {(r['noise_model'],r['sigma'],r['seed']):r for r in report['student_before']}
    for after in report['student_analog']:
        key = after['noise_model'],after['sigma'],after['seed']
        base = before[key]
        for name, scores in [('teacher',report['teacher_digital']), ('student_before',base),('student_after',after)]:
            rows.append(dict(model=name, noise_model=key[0], sigma=key[1], seed=key[2],
                             **{k:scores[k] for k in ('nll','perplexity','tokens')}))
    report['paired_comparison'] = rows
    summary = []
    conditions = list(dict.fromkeys((r['model'],r['noise_model'],r['sigma']) for r in rows))
    for model,noise,sigma in conditions:
        group = [r for r in rows if (r['model'],r['noise_model'],r['sigma'])==(model,noise,sigma)]
        item = dict(model=model,noise_model=noise,sigma=sigma,seeds=len(group))
        for metric in ['nll','perplexity']:
            vals=[r[metric] for r in group if r[metric] is not None]
            item[metric+'_valid_seeds']=len(vals)
            item[metric+'_mean']=statistics.mean(vals) if vals else None
            item[metric+'_std']=statistics.stdev(vals) if len(vals)>1 else (0. if vals else None)
        summary.append(item)
    report['summary']=summary


def save_tables(stem, report):
    stem=Path(stem)
    with stem.with_suffix('.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(report['paired_comparison'][0]))
        writer.writeheader();writer.writerows(report['paired_comparison'])
    lines=['# NLL / PPL comparison','',report['seed_protocol'],'',
           'Standard deviations are sample SD across hardware/noise seeds. PPL is averaged per seed, not exp(mean NLL).','',
           '| Model | Weight noise | Sigma | Seeds | NLL mean ± SD | PPL mean ± SD |',
           '|---|---|---|---:|---:|---:|']
    def fmt(v): return 'NA' if v is None else f'{v:.6f}'
    for r in report['summary']:
        lines.append(f"| {r['model']} | {r['noise_model']} | {r['sigma']} | {r['seeds']} | {fmt(r['nll_mean'])} ± {fmt(r['nll_std'])} | {fmt(r['perplexity_mean'])} ± {fmt(r['perplexity_std'])} |")
    stem.with_suffix('.md').write_text('\n'.join(lines)+'\n')
