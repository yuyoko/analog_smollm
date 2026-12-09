"""Idempotent offline-only suite: reuse completed runs, never silently retrain partial runs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

RUNS={
 'ideal':'runs/smollm-offline-noclip-20261116-152153',
 'noise_only':'runs/activation-noise_only-offline-20261116-172939',
 'analog_curve':'runs/offline-kd-analog_curve-v1',
 'analog_full':'runs/offline-kd-analog_full-v1',
}
COMMON=dict(steps=2048,train_seq_len=4096,accumulation=1,lr=5e-7,lr_end=1e-7,
 warmup_ratio=.016,seed=0,noise_std=.03,clip_sigma=2.5,range_init_batches=0,
 baseline_calibration_batches=32,weight_clipping='off',precalibrate_ranges=True,
 data_policy='offline',loss='kl',pcm_tile_size=-1)
ACT=dict(activation_layers='all',activation_noise=.01,activation_segments=16,
 activation_gain_std=.01,activation_offset_std=.005,activation_range_rms=6.,activation_output_bound=8.)
DATA='data/smollm-kd-4m.pt'
VALIDATION='data/offline-kd-selection.pt'


REPORT='diagnostics/offline-kd-comparison'
MANIFEST='diagnostics/offline-suite-manifest.json'

def configure_corpus(corpus):
    global RUNS,DATA,VALIDATION,REPORT,MANIFEST
    if corpus=='fineweb':
        RUNS={mode:f'runs/fineweb-kd-{mode}-v1' for mode in ['ideal','noise_only','analog_curve','analog_full']}
        DATA='data/fineweb-kd-v1/dataset.pt'
        VALIDATION='data/fineweb-kd-v1/validation.pt'
        REPORT='diagnostics/fineweb-kd-comparison'
        MANIFEST='diagnostics/fineweb-suite-manifest.json'


def audit(cfg,mode):
    if cfg.get('model') != 'HuggingFaceTB/SmolLM2-135M-Instruct': raise ValueError('Model differs')
    for k,v in COMMON.items():
        if cfg.get(k)!=v: raise ValueError(f'{mode}: unfair configuration {k}={cfg.get(k)!r}, expected {v!r}')
    if Path(cfg['data']).resolve()!=Path(DATA).resolve(): raise ValueError('Training dataset path differs')
    if cfg.get('eval_seq_len') or cfg.get('max_eval_blocks'): raise ValueError('Subset evaluation run cannot be reused')
    if cfg.get('activation_mode','ideal')!=mode: raise ValueError('Wrong activation mode')
    if mode!='ideal':
        for k,v in ACT.items():
            if cfg.get(k)!=v: raise ValueError(f'{mode}: activation configuration differs at {k}')


def export_legacy_last(root):
    if not (root/'last_model.pt').exists():
        os.link(root/'analog_state.pt',root/'last_model.pt')
        (root/'last_model.json').write_text(json.dumps(dict(step=2048,complete=True,source='existing completed analog_state.pt; no retraining')))


def call(*args):
    subprocess.run([sys.executable,*map(str,args)],check=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true',help='Train only missing offline modes, evaluate, generate examples')
    p.add_argument('--corpus',choices=['synthetic','fineweb'],default='synthetic')
    a=p.parse_args()
    configure_corpus(a.corpus)
    manifest={'data':DATA,'data_sha256':hashlib.sha256(Path(DATA).read_bytes()).hexdigest(),
              'training':COMMON,'validation_data':VALIDATION,'test_seeds':list(range(10)),
              'selection_seeds':list(range(100,110)),'runs':{}}
    for mode,path in RUNS.items():
        root=Path(path)
        status='missing'
        if root.exists():
            if not (root/'metrics.json').exists():
                marker=root/'last_model.json'
                if marker.exists() and json.loads(marker.read_text()).get('complete') and (root/'last_model.pt').exists():
                    audit(json.loads((root/'run_config.json').read_text()),mode)
                    status='trained_needs_evaluation'
                else:
                    status='partial'
                    if a.execute: raise RuntimeError(f'{root}: partial run exists; refusing to restart/retrain. Inspect saved checkpoints first.')
            else:
                cfg=json.loads((root/'run_config.json').read_text());audit(cfg,mode)
                status='completed_reuse'
        manifest['runs'][mode]={'path':path,'status':status,'best_available':(root/'best_model.pt').exists()}
    Path('diagnostics').mkdir(exist_ok=True)
    Path(MANIFEST).write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest['runs'],indent=2),flush=True)
    if not a.execute:return
    import torch
    if not torch.cuda.is_available():raise RuntimeError('Host CUDA required; no CPU training or duplicate run will be launched.')
    if not Path(VALIDATION).exists():
        if a.corpus=='fineweb':raise FileNotFoundError('Run prepare_fineweb.py first')
        call('smollm_analog.py','generate','--seq-len',512,'--train-blocks',4,'--eval-blocks',1,
             '--generation-batch-size',5,'--seed',271828,'--output',VALIDATION)
    val=torch.load(VALIDATION,map_location='cpu',weights_only=True)
    if val.get('model')!='HuggingFaceTB/SmolLM2-135M-Instruct' or val.get('seed')!=(42 if a.corpus=='fineweb' else 271828) or tuple(val['train'].shape)!=(4,512):
        raise ValueError('Cached validation data does not match fixed selection protocol')
    manifest['validation_sha256']=hashlib.sha256(Path(VALIDATION).read_bytes()).hexdigest()
    Path(MANIFEST).write_text(json.dumps(manifest,indent=2))
    for mode,path in RUNS.items():
        root=Path(path)
        if not root.exists():
            args=['smollm_analog.py','train','--data',DATA,'--output',path,
                  '--validation-data',VALIDATION,'--save-every','100','--keep-checkpoints','2',
                  '--activation-mode',mode,'--wandb-name',f'{a.corpus}-kd-{mode}-v1']
            for k,v in {**COMMON,**ACT}.items():
                if isinstance(v,bool):
                    if v:args.append('--'+k.replace('_','-'))
                else:args.extend(['--'+k.replace('_','-'),str(v)])
            args+=['--eval-noise','pcm','--eval-seeds',*[str(i) for i in range(10)]]
            call(*args)
        export_legacy_last(root)
        for kind in ['last','best']:
            if not (root/f'{kind}_model.pt').exists():continue
            for noise in ['pcm','gaussian']:
                # Existing final evaluations are already on identical test data.
                report=('metrics.json' if noise=='pcm' else 'evaluation-no-weight-noise.json') if kind=='last' else f'evaluation-best-{noise}.json'
                if (root/report).exists():continue
                args=['smollm_analog.py','eval','--checkpoint',path,'--weights',f'{kind}_model.pt',
                      '--data',DATA,'--eval-noise',noise,'--eval-sigmas','0',
                      '--eval-seeds',*[str(i) for i in range(10)],'--report-name',report,
                      '--wandb-name',f'{a.corpus}-kd-{mode}-{kind}-{noise}']
                call(*args)
        call('offline_examples.py','--checkpoint',path,'--device','cuda')
    call('offline_report.py','--corpus',a.corpus)

if __name__=='__main__':main()
