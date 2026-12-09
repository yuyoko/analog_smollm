"""Sample the actual activation implementation with saved calibration buffers."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import torch
from analog_silu import AnalogSiLU

ROOT=Path('runs/base-offline-100m-1ep-v1')
OUT=Path('artifacts/silu-noise-curves')
MODES=['analog_curve','analog_full','noise_only']
LAYERS=[0,15,29]
SIGMAS=[0.,.01,.03,.1]
REPEATS=128

def main():
 global OUT,SIGMAS
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--output',type=Path,default=OUT)
 parser.add_argument('--sigmas',type=float,nargs=4,default=SIGMAS)
 args=parser.parse_args()
 if not all(np.isfinite(s) and s>=0 for s in args.sigmas):parser.error('Sigmas must be finite and nonnegative')
 OUT=args.output;SIGMAS=args.sigmas;OUT.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(4)
 states={m:torch.load(ROOT/m/'last_model.pt',map_location='cpu',weights_only=True,mmap=True) for m in MODES}
 cfg=json.loads((ROOT/'analog_full'/'run_config.json').read_text())
 scales={}
 for layer in LAYERS:
  prefix=f'model.layers.{layer}.mlp.act_fn.'
  scales[layer]={k:float(states['analog_full'][prefix+k]) for k in ['input_scale','output_scale']}
  for m in MODES:
   for k in scales[layer]:assert float(states[m][prefix+k])==scales[layer][k]
   assert float(states[m][prefix+'calibrated'])==1.
 manifest=dict(source_run=str(ROOT),implementation_sha256=hashlib.sha256(Path('analog_silu.py').read_bytes()).hexdigest(),
   layers=scales,noise_values=SIGMAS,hardware_seeds=list(range(10)),repeats_per_device=REPEATS,
   activation_config={k:v for k,v in cfg.items() if k.startswith('activation_')},
   protocol='Dynamic activation sigma sweep only. C static mismatch fixed: gain SD .01, offset SD .005. No linear layer noise.',
   center='mean over 10 devices x 128 draws',band='pointwise sample standard deviation, not confidence interval',precision='CPU float32')
 arrays={}
 for layer,view in [(0,'full'),(15,'full'),(29,'full'),(15,'zoom')]:
  scale=scales[layer]
  low,high=(-2.,1.) if view=='zoom' else (-1.25*scale['input_scale'],1.25*scale['input_scale'])
  x=torch.linspace(low,high,601);name=f'layer{layer}_{view}'
  arrays[name+'_x']=x.numpy();arrays[name+'_ideal']=torch.nn.functional.silu(x).numpy()
  for mode in MODES:
   act=AnalogSiLU(dict(cfg,activation_mode=mode),layer)
   act.input_scale.fill_(scale['input_scale']);act.output_scale.fill_(scale['output_scale']);act.calibrated.fill_(1)
   deterministic=[]
   for j,sigma in enumerate(SIGMAS):
    act.noise=sigma;draws=[];single=None
    for seed in range(10):
     act.sample_device(seed)
     with torch.no_grad():y=act(x.repeat(REPEATS,1))
     if seed==0:single=y[0].clone()
     draws.append(y)
    y=torch.cat(draws);key=f'{name}_{mode}_{j}'
    arrays[key+'_mean']=y.mean(0).numpy();arrays[key+'_sd']=y.std(0,unbiased=True).numpy()
    arrays[key+'_trace']=single.numpy()
    if mode=='analog_curve':deterministic.append(single)
    # Save per-device centers so shared-device uncertainty can be inspected separately.
    arrays[key+'_device_mean']=torch.stack([z.mean(0) for z in draws]).numpy()
   if mode=='analog_curve':
    assert all(torch.equal(v,deterministic[0]) for v in deterministic)
  print(name,scale,flush=True)
 np.savez_compressed(OUT/'curve_samples.npz',**arrays)
 (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))

if __name__=='__main__':main()
