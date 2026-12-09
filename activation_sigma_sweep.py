"""Paired activation-noise sweep of frozen checkpoints; cache each seed atomically."""
import argparse,csv,gc,json,math,os,statistics,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from cross_activation_eval import MODES,SEEDS,digest,save,set_mode

SIGMAS=[.01,.1,.5,1.]
SPLITS=['wikitext','fineweb']
WEIGHTS=['gaussian','pcm']


def cells():
    for split in SPLITS:
        for deploy in MODES:
            for weight in WEIGHTS:
                for sigma in SIGMAS:yield split,deploy,weight,sigma


def protocol(root,data,mode):
    cfg=json.loads((root/mode/'run_config.json').read_text())
    if cfg['activation_mode']!=mode or cfg['activation_noise']!=.01:raise ValueError('Unexpected trained activation configuration')
    key=dict(data_manifest_sha256=digest(data/'manifest.json'),model_commit=cfg['model_commit'],seeds=SEEDS,
             activation={k:v for k,v in cfg.items() if k.startswith('activation_') and k!='activation_mode'},
             baseline_calibration_batches=cfg['baseline_calibration_batches'],noise_std=cfg['noise_std'],
             clip_sigma=cfg['clip_sigma'],pcm_tile_size=cfg['pcm_tile_size'],
             weights_sha256=digest(root/mode/'last_model.pt'),train_mode=mode,checkpoint='last')
    return cfg,key


def cell_key(key,split,deploy,weight,sigma):
    return dict(key,split=split,eval_mode=deploy,weight_noise=weight,activation_sigma=sigma)


def cell_dir(output,mode,split,deploy,weight,sigma):
    return output/mode/f'{split}-{deploy}-{weight}-activation-{sigma:g}'


def reuse_source(root,mode,split,deploy,weight,sigma,key):
    # A and B ignore dynamic activation sigma. Reusing their results is exact,
    # not an extrapolation of a noisy model. C/D can reuse only sigma=.01.
    if sigma!=.01 and deploy not in ['ideal','analog_curve']:return None
    p=root/'cross-eval'/mode/'last'/f'{split}-{deploy}-{weight}.json'
    item=json.loads(p.read_text())
    expected=dict(key,split=split,eval_mode=deploy,weight_noise=weight)
    if item['identity']!=expected:raise ValueError(f'Cached original protocol differs: {p}')
    if [r['seed'] for r in item['rows']]!=SEEDS:raise ValueError(f'Unexpected seed set: {p}')
    return item['rows'],str(p),('sigma_invariant_activation' if sigma!=.01 else 'existing_sigma_0.01')


def existing(path,identity,seed):
    if not path.exists():return None
    record=json.loads(path.read_text())
    if record['identity']!=identity or record['row']['seed']!=seed:raise ValueError(f'Stale result: {path}')
    return record


def prepare(root,data,output):
    meta=json.loads((data/'manifest.json').read_text())
    for name,sha in meta['sha256'].items():
        if digest(data/name)!=sha:raise ValueError(f'Dataset changed: {name}')
    expected=dict(model=meta['model'],model_commit=meta['model_revision'],data_manifest_sha256=digest(data/'manifest.json'),
                  sigmas=SIGMAS,seeds=SEEDS,train_modes=MODES,deploy_modes=MODES,splits=SPLITS,
                  weight_noise=WEIGHTS,checkpoint='last',dynamic_noise_only=True,
                  note='C static mismatch unchanged; no optimization or recalibration. Gaussian weight sigma=0; PCM conductance dependent.')
    manifest=output/'protocol.json'
    if manifest.exists() and json.loads(manifest.read_text())!=expected:raise ValueError('Sweep protocol changed')
    save(manifest,expected)
    missing=0
    for mode in MODES:
        cfg,key=protocol(root,data,mode)
        if cfg['model']!=meta['model'] or cfg['model_commit']!=meta['model_revision']:raise ValueError('Data/checkpoint revision mismatch')
        for split,deploy,weight,sigma in cells():
            identity=cell_key(key,split,deploy,weight,sigma)
            reused=reuse_source(root,mode,split,deploy,weight,sigma,key)
            directory=cell_dir(output,mode,split,deploy,weight,sigma)
            for seed in SEEDS:
                path=directory/f'seed-{seed}.json'
                if existing(path,identity,seed):continue
                if reused:
                    rows,source,reason=reused
                    save(path,dict(identity=identity,row=rows[seed],source=source,reuse_reason=reason))
                else:missing+=1
    baseline=json.loads((root/'cross-eval'/'baseline.json').read_text())
    if baseline['protocol']['data_manifest_sha256']!=expected['data_manifest_sha256'] or baseline['protocol']['model_commit']!=expected['model_commit']:
        raise ValueError('Teacher baseline differs')
    save(output/'teacher.json',baseline['teacher'])
    print(f'Cache prepared: {missing} new per-seed evaluations remain (C/D at 0.1, 0.5, 1.0).',flush=True)
    return missing


def configure_deployment(model,deploy,sigma):
    from analog_silu import modules
    set_mode(model,deploy)
    for act in modules(model):act.noise=sigma


def evaluate_cell(model,tokens,device,cfg,identity,directory):
    from smollm_analog import evaluate_noise
    configure_deployment(model,identity['eval_mode'],identity['activation_sigma'])
    for seed in SEEDS:
        path=directory/f'seed-{seed}.json'
        if existing(path,identity,seed):continue
        rows=evaluate_noise(model,tokens,device,[0.], [seed],identity['weight_noise'],cfg['pcm_tile_size'])
        save(path,dict(identity=identity,row=rows[0],source=f'new_{device.type}_evaluation',reuse_reason=None))
        print(json.dumps(dict(train_mode=identity['train_mode'],split=identity['split'],deploy=identity['eval_mode'],
                              weight_noise=identity['weight_noise'],activation_sigma=identity['activation_sigma'],
                              seed=seed,nll=rows[0]['nll'],ppl=rows[0]['perplexity'])),flush=True)


def worker(root,data,output,modes):
    import torch
    from smollm_analog import device_or_fail,restore
    device=device_or_fail('cuda');torch.set_num_threads(4)
    datasets={split:torch.load(data/name,map_location='cpu',weights_only=True)['eval']
              for split,name in [('wikitext','wikitext-test.pt'),('fineweb','fineweb.pt')]}
    for mode in modes:
        cfg,key=protocol(root,data,mode);model=None
        for split,deploy,weight,sigma in cells():
            identity=cell_key(key,split,deploy,weight,sigma)
            directory=cell_dir(output,mode,split,deploy,weight,sigma)
            if all(existing(directory/f'seed-{seed}.json',identity,seed) for seed in SEEDS):continue
            if model is None:model,_=restore(root/mode,device,'last_model.pt')
            evaluate_cell(model,datasets[split],device,cfg,identity,directory)
        del model;gc.collect();torch.cuda.empty_cache()


def report(output,require_complete=True):
    rows=[];summary=[];missing=[]
    for mode in MODES:
        for split,deploy,weight,sigma in cells():
            directory=cell_dir(output,mode,split,deploy,weight,sigma)
            cell=[]
            for seed in SEEDS:
                path=directory/f'seed-{seed}.json'
                if not path.exists():missing.append(str(path));continue
                item=json.loads(path.read_text());r=item['row']
                row=dict(train_mode=mode,split=split,eval_mode=deploy,weight_noise=weight,activation_sigma=sigma,
                         seed=seed,nll=r['nll'],perplexity=r['perplexity'],tokens=r['tokens'],reuse_reason=item['reuse_reason'])
                rows.append(row);cell.append(row)
            if len(cell)!=10:continue
            s={k:cell[0][k] for k in ['train_mode','split','eval_mode','weight_noise','activation_sigma']};s['seeds']=10
            for metric in ['nll','perplexity']:
                values=[v[metric] for v in cell];valid=all(v is not None and math.isfinite(v) for v in values)
                s[metric+'_mean']=statistics.mean(values) if valid else None
                s[metric+'_std']=statistics.stdev(values) if valid else None
            summary.append(s)
    save(output/'status.json',dict(complete=not missing,available_seed_rows=len(rows),missing_seed_rows=len(missing)))
    for name,records in [('per_seed.csv',rows),('summary.csv',summary)]:
        if records:
            with (output/name).open('w') as f:
                w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    if missing and require_complete:raise RuntimeError(f'{len(missing)} per-seed evaluations missing. Partial CSV exported; no full plot claimed.')
    return rows,summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root',type=Path,default=Path('runs/base-offline-100m-1ep-v1'))
    p.add_argument('--data-root',type=Path,default=Path('data/base-fineweb-wikitext-100m-v1'))
    p.add_argument('--gpus',nargs=2,default=['0','1'])
    p.add_argument('--worker',nargs='+',choices=MODES)
    p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args();output=a.run_root/'activation-sigma-sweep'
    if a.worker:worker(a.run_root,a.data_root,output,a.worker);return
    if a.gpus[0]==a.gpus[1]:p.error('Two distinct GPUs required')
    import fcntl
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        missing=prepare(a.run_root,a.data_root,output)
        if a.prepare_only:report(output,False);return
        def launch(i):
            log=output/f'gpu-{a.gpus[i]}.log'
            cmd=[sys.executable,__file__,'--run-root',str(a.run_root),'--data-root',str(a.data_root),'--worker',*MODES[i::2]]
            print(f'GPU {a.gpus[i]}: {MODES[i::2]}; log={log}',flush=True)
            with log.open('a') as f:subprocess.run(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpus[i]),stdout=f,stderr=subprocess.STDOUT,check=True)
        if missing:
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures=[pool.submit(launch,i) for i in range(2)]
                for f in futures:f.result()
        rows,summary=report(output)
        import wandb
        with wandb.init(project=os.environ.get('WANDB_PROJECT','analog-smollm'),entity=os.environ.get('WANDB_ENTITY'),
                        mode=os.environ.get('WANDB_MODE','online'),dir='runs/wandb-logs',name=a.run_root.name+'-activation-sigma-sweep',
                        job_type='evaluation',config=json.loads((output/'protocol.json').read_text())) as run:
            for name,records in [('activation_sigma/per_seed',rows),('activation_sigma/summary',summary)]:
                cols=list(records[0]);run.log({name:wandb.Table(columns=cols,data=[[r[c] for c in cols] for r in records])})
        print(f'Complete: {output}/summary.csv',flush=True)

if __name__=='__main__':main()
