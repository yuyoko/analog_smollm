"""Two independent GPU workers, equal data/step budgets, then full transfer matrix."""
import argparse, csv, json, os, statistics, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from offline_suite import COMMON, ACT
from prepare_base_corpus import MODEL
from cross_activation_eval import MODES, digest, save


def train_command(mode, root, data, steps):
    settings=dict(COMMON,**ACT,steps=steps,model=MODEL,data=str(data/'fineweb.pt'),output=str(root),
                  activation_mode=mode,save_every=500,validation_every=4096,keep_checkpoints=2,
                  selection_from_eval=True,wandb_name=f'{root.parent.name}-{mode}')
    args=[sys.executable,'smollm_analog.py','train']
    for k,v in settings.items():
        flag='--'+k.replace('_','-')
        if isinstance(v,bool):
            if v:args.append(flag)
        else:args.extend([flag,str(v)])
    args+=['--eval-noise','pcm','--eval-seeds',*map(str,range(10))]
    return args,settings


def run_command(command,gpu,log):
    log.parent.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu))
    print(f'GPU {gpu}: {" ".join(map(str,command))}\nLog: {log}',flush=True)
    with log.open('a') as stream:
        subprocess.run(list(map(str,command)),env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)


def parallel_workers(gpus,func):
    # Only one model per GPU; each worker processes two modes sequentially.
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(lambda gpu,modes: [func(gpu,m) for m in modes],gpu,MODES[i::2]) for i,gpu in enumerate(gpus)]
        for f in futures:f.result()


def report(output):
    baseline=json.loads((output/'baseline.json').read_text());rows=[];examples=[]
    def add(group,kind,split,mode,noise,scores):
        row=dict(train_mode=group,checkpoint=kind,split=split,eval_mode=mode,weight_noise=noise,seeds=len(scores))
        for metric in ['nll','perplexity']:
            values=[x[metric] for x in scores]
            valid=all(v is not None and __import__('math').isfinite(v) for v in values)
            row[metric+'_mean']=statistics.mean(values) if valid else None
            row[metric+'_std']=statistics.stdev(values) if valid and len(values)>1 else (0. if valid else None)
        rows.append(row)
    for split,score in baseline['teacher'].items():add('teacher','digital',split,'digital','none',[score]*10)
    for item in baseline['before']:
        k=item['identity'];add('before','initial',k['split'],k['eval_mode'],k['weight_noise'],item['rows'])
        if 'examples' in item:examples.append(dict(model='before',condition=k,examples=item['examples']))
    for mode in MODES:
        if not (output/mode/'complete.json').exists():raise RuntimeError(f'Missing completed evaluation: {mode}')
        for kind in ['last','best']:
            for file in sorted((output/mode/kind).glob('*.json')):
                item=json.loads(file.read_text());k=item['identity']
                add(mode,kind,k['split'],k['eval_mode'],k['weight_noise'],item['rows'])
                if 'examples' in item:examples.append(dict(model=mode,checkpoint=kind,condition=k,examples=item['examples']))
    with (output/'metrics.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    save(output/'examples.json',dict(teacher=baseline['teacher_examples'],students=examples,hardware_seed=0,decoding='greedy',max_new_tokens=48))
    lines=['# SmolLM2-135M offline KD: cross-condition evaluation','',
           'Each cell is mean ± sample SD across hardware seeds 0–9. Teacher is deterministic and evaluated once.',
           'FineWeb is validation (used to choose best); WikiText is external test. PPL is averaged per seed, not exp(mean NLL).',
           'A=ideal SiLU, B=analog_curve, C=analog_full, D=noise_only. All student conditions retain analog linear layers.','']
    def fmt(row,metric):
        mean=row[metric+'_mean'];sd=row[metric+'_std']
        return f'{mean:.4f} ± {sd:.4f}' if mean is not None else 'nonfinite (see raw JSON)'
    for split in ['fineweb','wikitext']:
        teacher=baseline['teacher'][split];lines+= [f'## {split}',f"Digital teacher: NLL={teacher['nll']:.4f}, PPL={teacher['perplexity']:.4f}.",'']
        for kind in ['last','best']:
            for noise in ['gaussian','pcm']:
                for metric in ['nll','perplexity']:
                    lines += [f'### {kind} / {noise} (Gaussian σ=0) / {metric}' if noise=='gaussian' else f'### {kind} / PCM / {metric}',
                              '', '| Trained model ↓ / deployment → | A | B | C | D |','|---|---|---|---|---|']
                    for group in ['before',*MODES]:
                        selected=[next(r for r in rows if r['train_mode']==group and r['split']==split and r['weight_noise']==noise and r['eval_mode']==m and r['checkpoint']==('initial' if group=='before' else kind)) for m in MODES]
                        lines.append('| '+group+' | '+' | '.join(fmt(r,metric) for r in selected)+' |')
                    lines.append('')
    (output/'metrics.md').write_text('\n'.join(lines))
    print(f'Final tables: {output}/metrics.md and metrics.csv; generations: examples.json',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpus',nargs=2,default=['0','1'])
    p.add_argument('--data-root',type=Path,default=Path('data/base-fineweb-wikitext-100m-v1'))
    p.add_argument('--run-root',type=Path,default=Path('runs/base-offline-100m-1ep-v1'))
    p.add_argument('--train-blocks',type=int,default=24576)
    p.add_argument('--epochs',type=int,default=1)
    p.add_argument('--dry-run',action='store_true',help='Print training commands without preparing data or running models')
    a=p.parse_args()
    if min(a.train_blocks,a.epochs)<1 or a.gpus[0]==a.gpus[1]:p.error('Positive budgets and two distinct GPUs required')
    steps=a.train_blocks*a.epochs
    if a.dry_run:
        for i,mode in enumerate(MODES):print(f'CUDA_VISIBLE_DEVICES={a.gpus[i%2]} '+ ' '.join(train_command(mode,a.run_root/mode,a.data_root,steps)[0]))
        return
    import fcntl
    a.run_root.mkdir(parents=True,exist_ok=True)
    with (a.run_root/'.suite.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        subprocess.run([sys.executable,'prepare_base_corpus.py','--output',str(a.data_root),'--train-blocks',str(a.train_blocks)],check=True)
        contract=dict(model=MODEL,steps=steps,train_blocks=a.train_blocks,epochs=a.epochs,
                      data_manifest_sha256=digest(a.data_root/'manifest.json'),common=COMMON,activation=ACT,
                      save_every=500,validation_every=4096,selection_seeds=list(range(100,110)),test_seeds=list(range(10)))
        manifest=a.run_root/'suite.json'
        if manifest.exists() and json.loads(manifest.read_text())!=contract:raise ValueError('Existing run budget/protocol differs; choose a new run-root')
        save(manifest,contract)
        def training(gpu,mode):
            root=a.run_root/mode;cmd,settings=train_command(mode,root,a.data_root,steps)
            if root.exists():
                cfg=json.loads((root/'run_config.json').read_text())
                if any(cfg.get(k)!=v for k,v in settings.items()):raise ValueError(f'Existing configuration differs: {root}')
                if not (root/'metrics.json').exists():raise RuntimeError(f'Partial run {root}; saved last/full checkpoints preserved. Refusing to retrain from scratch.')
                if not all((root/f'{k}_model.pt').exists() for k in ['last','best']):raise RuntimeError(f'Missing saved weights: {root}')
                print(f'Reusing completed training: {root}',flush=True);return
            run_command(cmd,gpu,a.run_root/'logs'/f'train-{mode}.log')
        parallel_workers(a.gpus,training)
        output=a.run_root/'cross-eval'
        def eval_command(mode):return [sys.executable,'cross_activation_eval.py','--checkpoint',a.run_root/mode,'--data-root',a.data_root,'--output',output]
        run_command([*eval_command('ideal'),'--baseline'],a.gpus[0],a.run_root/'logs'/'eval-baseline.log')
        def evaluating(gpu,mode):
            run_command(eval_command(mode),gpu,a.run_root/'logs'/f'eval-{mode}.log')
        parallel_workers(a.gpus,evaluating)
        report(output)

if __name__=='__main__':main()
