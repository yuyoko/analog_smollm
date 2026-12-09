"""Eight additional offline KD runs and twelve-way frozen deployment evaluation."""
import argparse
import csv
import json
import os
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from long_offline_suite import train_command, run_command
from cross_activation_eval import MODES, SEEDS, save

OLD = Path('runs/base-offline-100m-1ep-v1')
ROOT = Path('runs/base-offline-100m-activation-extension-v1')
DATA = Path('data/base-fineweb-wikitext-100m-v1')
# name -> (activation, dynamic noise, narrow range)
ARMS = {mode: (mode, .01, False) for mode in MODES}
for sigma in (.1, 1.):
    for mode in ('noise_only', 'analog_full'):
        ARMS[f'{mode}-s{sigma:g}'] = (mode, sigma, False)
ARMS['narrow-curve'] = ('analog_curve', .01, True)
for sigma in (.01, .1, 1.):
    ARMS[f'narrow-full-s{sigma:g}'] = ('analog_full', sigma, True)


def checkpoint(name):
    return (OLD if name in MODES else ROOT) / name


def read(path):
    return json.loads(path.read_text())


def training(name, gpu, preview):
    mode, sigma, narrow = ARMS[name]
    directory = checkpoint(name)
    args, settings = train_command(mode, directory, DATA, 24576)
    changes = dict(activation_noise=sigma, activation_segments=32 if narrow else 16,
                   activation_range_rms=3. if narrow else 6., activation_output_bound=4. if narrow else 8.,
                   wandb_name=f'{ROOT.name}-{name}')
    for key, value in changes.items():
        args[args.index('--'+key.replace('_','-'))+1] = str(value)
    if preview:
        print(gpu, name, changes)
    elif directory.exists():
        cfg = read(directory/'run_config.json')
        if any(cfg.get(k) != v for k,v in (settings | changes).items()):
            raise ValueError(f'Configuration mismatch: {directory}')
        for file in ('best_model.pt','last_model.pt','metrics.json'):
            if not (directory/file).is_file():
                raise RuntimeError(f'Incomplete run: {directory}; missing {file}')
    else:
        run_command(args, gpu, ROOT/'logs'/f'train-{name}.log')


def evaluate(name):
    import torch
    from analog_silu import calibrate, modules
    from smollm_analog import load_base, analogize, calibrate_for_baseline, restore, evaluate_noise
    device = torch.device('cuda')
    torch.set_num_threads(4)
    directory = checkpoint('ideal' if name == 'before' else name)
    cfg = read(directory/'run_config.json')
    ds = {s: torch.load(DATA/f, weights_only=True, map_location='cpu')
          for s,f in [('fineweb','fineweb.pt'),('wikitext','wikitext-test.pt')]}
    for kind in (['initial'] if name=='before' else ['best','last']):
        state = directory/f'{kind}_model.pt'
        if name=='before':
            torch.manual_seed(cfg['seed'])
            teacher = load_base(cfg['model'],device,cfg['model_commit']).eval()
            model = load_base(cfg['model'],device,cfg['model_commit'])
            analogize(model,cfg)
            tokens = ds['fineweb']['train']
            calibrate(model,teacher,tokens,device,32,6.)
            calibrate_for_baseline(model,tokens,device,32)
            del teacher
            model.eval()
        else:
            model,_ = restore(directory,device,state.name)
        scales = [(a,a.input_scale.clone()) for a in modules(model)]
        for deploy,(mode,sigma,narrow) in ARMS.items():
            for act,scale in scales:
                act.mode,act.noise = mode,sigma
                act.segments,act.output_bound = (32,4.) if narrow else (16,8.)
                act.input_scale.copy_(scale*((3. if narrow else 6.)/cfg['activation_range_rms']))
            for split,data in ds.items():
                for weight in ('gaussian','pcm'):
                    filename = f'{split}-{deploy}-{weight}.json'
                    out = ROOT/'evaluation'/name/kind/filename
                    if out.exists():
                        continue
                    original = OLD/'cross-eval'/('before' if name=='before' else name)
                    if name!='before':
                        original = original/kind
                    if (name in MODES or name=='before') and deploy in MODES:
                        rows = read(original/filename)['rows']
                    elif name in MODES and kind=='last' and not narrow:
                        folder = OLD/'activation-sigma-sweep'/name/f'{split}-{mode}-{weight}-activation-{sigma:g}'
                        rows = [read(folder/f'seed-{s}.json')['row'] for s in SEEDS]
                    else:
                        rows = evaluate_noise(model,data['eval'],device,[0.],SEEDS,weight,cfg['pcm_tile_size'])
                    save(out,rows)
        del model, scales


def report():
    table = []
    for path in sorted((ROOT/'evaluation').glob('*/*/*.json')):
        train,kind,file = path.relative_to(ROOT/'evaluation').parts
        split,rest = Path(file).stem.split('-',1)
        deploy,weight = rest.rsplit('-',1)
        rows = read(path)
        record = [train,kind,split,deploy,weight]
        for metric in ('nll','perplexity'):
            values = [r[metric] for r in rows]
            record.extend((statistics.mean(values),statistics.stdev(values)) if all(v is not None for v in values) else (None,None))
        table.append(record)
    teacher = read(OLD/'cross-eval'/'baseline.json')['teacher']
    for split,r in teacher.items():
        table.append(['teacher','digital',split,'digital','none',r['nll'],0,r['perplexity'],0])
    with (ROOT/'metrics.csv').open('w') as f:
        w=csv.writer(f)
        columns = 'trained checkpoint split deployment weights nll_mean nll_sd ppl_mean ppl_sd'.split()
        w.writerow(columns)
        w.writerows(table)
    import wandb
    with wandb.init(project=os.getenv('WANDB_PROJECT','analog-smollm'), name=ROOT.name+'-evaluation',
                    dir='runs/wandb-logs', job_type='cross-evaluation') as run:
        run.log({'cross_evaluation': wandb.Table(columns=columns, data=table)})


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--worker',choices=['before',*ARMS])
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    if args.worker:
        evaluate(args.worker)
        return
    gpus=[os.getenv('GPU0','0'),os.getenv('GPU1','1')]
    if gpus[0]==gpus[1]:
        p.error('Two distinct GPUs required')
    queues=[['noise_only-s0.1','analog_full-s0.1','narrow-curve','narrow-full-s0.1'],
            ['noise_only-s1','analog_full-s1','narrow-full-s0.01','narrow-full-s1']]
    def worker(i):
        for name in queues[i]:
            training(name,gpus[i],args.dry_run)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(worker,range(2)))
        if args.dry_run:
            return
        def testing(i):
            for name in ['before',*ARMS][i::2]:
                run_command([sys.executable,__file__,'--worker',name],gpus[i],ROOT/'logs'/f'eval-{name}.log')
        list(pool.map(testing,range(2)))
    report()

if __name__=='__main__':
    main()
