"""Two independent GPU generation workers, atomic shards, fixed wall-clock budget."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time


def worker(gpu, index, args, deadline, seed_base, stop):
    root=Path(args.output); shard=0
    while not stop.is_set() and time.monotonic()<deadline:
        stem=f'gpu{gpu}-shard{shard:05d}'
        target=root/(stem+'.pt')
        if target.exists():shard+=1;continue
        partial=root/(stem+'.partial.pt')
        if partial.exists():partial.unlink()
        seed=seed_base+shard*len(args.gpus)+index
        command=[sys.executable,'smollm_analog.py','generate','--device','cuda','--seq-len','4096',
                 '--train-blocks',str(args.shard_blocks-1),'--eval-blocks','1',
                 '--generation-batch-size',str(args.batch_size),'--seed',str(seed),'--output',str(partial)]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu)
        with (root/(stem+'.log')).open('a') as log:
            process=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
            try:
                while process.poll() is None:
                    if stop.is_set() or time.monotonic()>=deadline:
                        process.terminate()
                        try:process.wait(timeout=10)
                        except subprocess.TimeoutExpired:process.kill();process.wait()
                        partial.unlink(missing_ok=True)
                        return
                    time.sleep(.5)
                if process.returncode:
                    stop.set()
                    raise RuntimeError(f'GPU {gpu}: generation failed; inspect {root/(stem+".log")}')
                partial.replace(target)
                print(f'GPU {gpu}: saved {target}',flush=True)
            finally:
                if process.poll() is None:process.terminate();process.wait()
        shard+=1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hours',type=float,default=12,help='0 means unlimited; Ctrl+C stops workers and merges completed shards')
    p.add_argument('--gpus',default='0,1')
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--shard-blocks',type=int,default=256)
    p.add_argument('--output',required=True)
    p.add_argument('--original',default='data/smollm-kd-4m.pt')
    a=p.parse_args();a.gpus=a.gpus.split(',')
    if a.hours<0 or a.batch_size<1 or a.shard_blocks<2 or len(set(a.gpus))!=len(a.gpus):p.error('Invalid budget/batch/shard/GPU setting')
    root=Path(a.output);root.mkdir(parents=True,exist_ok=True)
    # Advisory lock prevents accidental simultaneous writers into the same dataset.
    import fcntl
    lock=(root/'.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=root/'generation_config.json'
    config=dict(gpus=a.gpus,batch_size=a.batch_size,shard_blocks=a.shard_blocks,seq_len=4096,original=a.original)
    if manifest.exists():
        saved=json.loads(manifest.read_text())
        if any(saved[k]!=v for k,v in config.items()):raise ValueError('Existing shard configuration differs')
        seed_base=saved['seed_base']
    else:
        seed_base=time.time_ns()//1000
        manifest.write_text(json.dumps(dict(config,seed_base=seed_base),indent=2))
    deadline=time.monotonic()+a.hours*3600 if a.hours else float("inf")
    stop=threading.Event()
    with ThreadPoolExecutor(max_workers=len(a.gpus)) as pool:
        futures=[pool.submit(worker,g,i,a,deadline,seed_base,stop) for i,g in enumerate(a.gpus)]
        try:
            for f in futures:f.result()
        except KeyboardInterrupt:
            print("Stopping workers; preserving and merging completed shards. Please wait.",flush=True)
            stop.set()
        except BaseException:
            stop.set()
            raise
    # Preserve the ORIGINAL held-out test set. New shard eval rows stay held out.
    import torch
    original=torch.load(a.original,map_location='cpu',weights_only=True)
    train=[original['train']];paths=sorted(root.glob('gpu*-shard[0-9][0-9][0-9][0-9][0-9].pt'))
    for path in paths:
        d=torch.load(path,map_location='cpu',weights_only=True)
        if d['model']!=original['model'] or tuple(d['train'].shape)!=(a.shard_blocks-1,4096):raise ValueError(f'Shard mismatch: {path}')
        train.append(d['train'])
    merged=dict(original,train=torch.cat(train),source_shards=[str(p) for p in paths],
                dataset_note='Original train + new shard train; original eval unchanged. Per-shard eval excluded.')
    temporary=root/'merged.partial.pt';torch.save(merged,temporary);temporary.replace(root/'merged.pt')
    summary=dict(completed_shards=len(paths),new_train_sequences=len(merged['train'])-len(original['train']),
                 total_train_sequences=len(merged['train']),train_tokens=merged['train'].numel(),
                 merged_bytes=(root/'merged.pt').stat().st_size)
    (root/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
