"""Frozen-checkpoint transfer evaluation: training mode x deployed SiLU mode.

No recalibration or optimization on evaluation data. Ten paired device seeds;
FineWeb is selection validation, WikiText is the external test.
"""
import argparse, gc, hashlib, json, os, statistics
from pathlib import Path
import torch
from analog_silu import modules, calibrate
from smollm_analog import (load_base, analogize, calibrate_for_baseline, restore,
                          perplexity, evaluate_noise, device_or_fail, amp)
from offline_examples import hardware

MODES = ['ideal', 'analog_curve', 'analog_full', 'noise_only']
SEEDS = list(range(10))
PROMPTS = ['The sky appears blue because', 'After selling five of the twelve apples, the shop has']


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def save(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False));tmp.replace(path)


def set_mode(model, mode):
    if mode not in MODES:raise ValueError(mode)
    acts=modules(model)
    if not acts:raise ValueError('Checkpoint has no calibrated SiLU modules')
    for act in acts:act.mode=mode
    # Deliberately retain calibrated scales and all learned linear input ranges.


def examples(model, tok, device, noise):
    rows=[]
    for prompt in PROMPTS:
        encoded=tok(prompt,return_tensors='pt',add_special_tokens=True).to(device)
        with hardware(model,noise,device),torch.inference_mode(),amp(device):
            ids=model.generate(**encoded,do_sample=False,max_new_tokens=48,use_cache=True,
                               pad_token_id=tok.eos_token_id)
        rows.append(dict(prompt=prompt,response=tok.decode(ids[0,encoded['input_ids'].shape[1]:],skip_special_tokens=True)))
    return rows


def evaluate_conditions(model, datasets, cfg, device, tok, directory, identity):
    results=[]
    for mode in MODES:
        set_mode(model,mode)
        for noise in ['gaussian','pcm']:
            for split,ds in datasets.items():
                path=directory/f'{split}-{mode}-{noise}.json'
                key=dict(identity,split=split,eval_mode=mode,weight_noise=noise,seeds=SEEDS)
                if path.exists():
                    item=json.loads(path.read_text())
                    if item['identity']!=key:raise ValueError(f'Stale evaluation: {path}')
                else:
                    print(f'Evaluate {directory.name}: {split}, {mode}, {noise}',flush=True)
                    scores=evaluate_noise(model,ds['eval'],device,[0.],SEEDS,noise,cfg['pcm_tile_size'])
                    item=dict(identity=key,rows=scores)
                    if split=='wikitext':item['examples']=examples(model,tok,device,noise)
                    save(path,item)
                results.append(item)
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--data-root',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--baseline',action='store_true')
    p.add_argument('--device',default='cuda',choices=['cuda','cpu'])
    a=p.parse_args();device=device_or_fail(a.device);torch.set_num_threads(4)
    cfg=json.loads((a.checkpoint/'run_config.json').read_text())
    data_hash=digest(a.data_root/'manifest.json')
    datasets={name:torch.load(a.data_root/file,map_location='cpu',weights_only=True)
              for name,file in [('fineweb','fineweb.pt'),('wikitext','wikitext-test.pt')]}
    for ds in datasets.values():
        if ds['model']!=cfg['model'] or ds['model_commit']!=cfg['model_commit']:raise ValueError('Model revision differs from dataset')
    # Evaluation only needs the calibration prefix; release the large training tensor.
    for ds in datasets.values():ds['train']=ds['train'][:cfg['baseline_calibration_batches']].clone()
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(cfg['model'],revision=cfg['model_commit'])
    protocol=dict(data_manifest_sha256=data_hash,model_commit=cfg['model_commit'],seeds=SEEDS,
                  activation={k:v for k,v in cfg.items() if k.startswith('activation_') and k!='activation_mode'},
                  baseline_calibration_batches=cfg['baseline_calibration_batches'],
                  noise_std=cfg['noise_std'],clip_sigma=cfg['clip_sigma'],pcm_tile_size=cfg['pcm_tile_size'])
    baseline_path=a.output/'baseline.json'
    if a.baseline:
        if baseline_path.exists():
            if json.loads(baseline_path.read_text())['protocol']!=protocol:raise ValueError('Baseline protocol differs')
            print(f'Reusing {baseline_path}');return
        torch.manual_seed(cfg['seed'])
        teacher=load_base(cfg['model'],device,cfg['model_commit']).eval().requires_grad_(False)
        teacher_rows={name:perplexity(teacher,ds['eval'],device) for name,ds in datasets.items()}
        teacher_examples=examples(teacher,tok,device,'digital')
        student=load_base(cfg['model'],device,cfg['model_commit'])
        analogize(student,cfg)
        calibrate(student,teacher,datasets['fineweb']['train'],device,cfg['baseline_calibration_batches'],cfg['activation_range_rms'])
        calibrate_for_baseline(student,datasets['fineweb']['train'],device,cfg['baseline_calibration_batches'])
        del teacher;gc.collect()
        rows=evaluate_conditions(student,datasets,cfg,device,tok,a.output/'before',protocol)
        save(baseline_path,dict(protocol=protocol,teacher=teacher_rows,teacher_examples=teacher_examples,before=rows))
        return
    baseline=json.loads(baseline_path.read_text())
    if baseline['protocol']!=protocol:raise ValueError('Shared baseline settings differ')
    all_results=[]
    for kind in ['last','best']:
        identity=dict(protocol,weights_sha256=digest(a.checkpoint/f'{kind}_model.pt'),train_mode=cfg['activation_mode'],checkpoint=kind)
        student,_=restore(a.checkpoint,device,f'{kind}_model.pt')
        rows=evaluate_conditions(student,datasets,cfg,device,tok,a.output/cfg['activation_mode']/kind,identity)
        all_results.extend(rows)
        del student;gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()
    import wandb
    logdir=Path('runs/wandb-logs');logdir.mkdir(parents=True,exist_ok=True)
    with wandb.init(project=os.environ.get('WANDB_PROJECT','analog-smollm'),entity=os.environ.get('WANDB_ENTITY'),
                    mode=os.environ.get('WANDB_MODE','online'),dir=str(logdir),
                    name=f'{a.checkpoint.parent.name}-{a.checkpoint.name}-cross-eval',job_type='cross-evaluation',config=cfg) as run:
        columns=['split','train_mode','checkpoint','eval_mode','weight_noise','seed','teacher_nll','teacher_ppl','before_nll','before_ppl','after_nll','after_ppl']
        table=[]
        for result in all_results:
            k=result['identity'];before=next(x for x in baseline['before'] if all(x['identity'][f]==k[f] for f in ['split','eval_mode','weight_noise']))
            teacher=baseline['teacher'][k['split']]
            for b,r in zip(before['rows'],result['rows'],strict=True):
                assert b['seed']==r['seed']
                table.append([k[f] for f in columns[:5]]+[r['seed'],teacher['nll'],teacher['perplexity'],b['nll'],b['perplexity'],r['nll'],r['perplexity']])
        run.log({'cross_evaluation':wandb.Table(columns=columns,data=table)})
    save(a.output/cfg['activation_mode']/'complete.json',dict(protocol=protocol,results=len(all_results)))

if __name__=='__main__':main()
