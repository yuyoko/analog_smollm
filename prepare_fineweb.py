"""Stream a fixed FineWeb-Edu subset; split documents BEFORE token packing."""
import argparse,hashlib,json,os,tempfile,shutil
from pathlib import Path

MODEL='HuggingFaceTB/SmolLM2-135M-Instruct'
DATASET='HuggingFaceTB/smollm-corpus'
CONFIG='fineweb-edu-dedup'


def document_key(text):
    return hashlib.sha256(' '.join(text.split()).encode()).hexdigest()


def split_for(key,seed):
    bucket=int(hashlib.sha256(f'{seed}:{key}'.encode()).hexdigest()[:16],16)%1000
    return 'eval' if bucket<50 else ('validation' if bucket<60 else 'train')


def pack_documents(rows,tokenizer,targets,seed=42,split_assignment=split_for):
    """targets maps split -> (number of blocks, block length)."""
    buffers={k:[] for k in targets};blocks={k:[] for k in targets};docs={k:[] for k in targets}
    seen=set();seen_ids=set();duplicates=0
    for row in rows:
        text=row.get('text','')
        if not isinstance(text,str) or not text.strip():continue
        key=document_key(text);identity=row.get('id')
        if key in seen or (identity is not None and identity in seen_ids):
            duplicates+=1;continue
        seen.add(key)
        if identity is not None:seen_ids.add(identity)
        split=split_assignment(key,seed)
        if split not in targets:continue
        count,length=targets[split]
        if len(blocks[split])>=count:continue
        ids=tokenizer.encode(text,add_special_tokens=False)
        if not ids:continue
        docs[split].append(dict(id=identity,sha256=key))
        # EOS separates source documents; BOS starts each fixed-length block.
        buffers[split].extend(ids+[tokenizer.eos_token_id])
        while len(buffers[split])>=length-1 and len(blocks[split])<count:
            blocks[split].append([tokenizer.bos_token_id]+buffers[split][:length-1])
            del buffers[split][:length-1]
        if all(len(blocks[k])==targets[k][0] for k in targets):
            return blocks,docs,duplicates
    raise RuntimeError('Source exhausted before all fixed split budgets were filled')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',default='data/fineweb-kd-v1')
    p.add_argument('--train-blocks',type=int,default=1024)
    p.add_argument('--eval-blocks',type=int,default=32)
    p.add_argument('--validation-blocks',type=int,default=4)
    p.add_argument('--seq-len',type=int,default=4096)
    p.add_argument('--validation-seq-len',type=int,default=512)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args();out=Path(a.output)
    if min(a.train_blocks,a.eval_blocks,a.validation_blocks)<1 or min(a.seq_len,a.validation_seq_len)<2:p.error('Positive split budgets and lengths >=2 required')
    requested=dict(train_blocks=a.train_blocks,eval_blocks=a.eval_blocks,validation_blocks=a.validation_blocks,
                   seq_len=a.seq_len,validation_seq_len=a.validation_seq_len,seed=a.seed)
    if out.exists():
        meta=json.loads((out/'manifest.json').read_text())
        if meta['requested']!=requested:raise ValueError('Existing dataset has different budgets; choose a new output directory')
        for name,digest in meta['files_sha256'].items():
            if hashlib.sha256((out/name).read_bytes()).hexdigest()!=digest:raise ValueError('Cached dataset checksum mismatch')
        print(f'Reusing verified fixed splits: {out}');return
    import torch
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer
    api=HfApi();revision=api.dataset_info(DATASET).sha;model_revision=api.model_info(MODEL).sha
    tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=model_revision)
    if tokenizer.bos_token_id is None or tokenizer.eos_token_id is None:raise ValueError('Missing BOS/EOS')
    stream=load_dataset(DATASET,CONFIG,split='train',revision=revision,streaming=True)
    stream=stream.shuffle(seed=a.seed,buffer_size=10000)
    targets=dict(train=(a.train_blocks,a.seq_len),eval=(a.eval_blocks,a.seq_len),validation=(a.validation_blocks,a.validation_seq_len))
    print('Streaming documents, deduplicating and packing disjoint splits...',flush=True)
    blocks,docs,duplicates=pack_documents(stream,tokenizer,targets,a.seed)
    source=f'{DATASET}/{CONFIG}@{revision}'
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix='.fineweb-',dir=out.parent))
    try:
        common=dict(model=MODEL,model_commit=model_revision,source=source,seed=a.seed,
                    split_protocol='normalized-text SHA256 document split before EOS/BOS token packing; 94/1/5 hash partitions')
        torch.save(dict(common,train=torch.tensor(blocks['train'],dtype=torch.int32),eval=torch.tensor(blocks['eval'],dtype=torch.int32)),tmp/'dataset.pt')
        torch.save(dict(common,train=torch.tensor(blocks['validation'],dtype=torch.int32),purpose='validation only; never optimization'),tmp/'validation.pt')
        meta=dict(requested=requested,source=source,dataset_revision=revision,model_revision=model_revision,
                  documents=docs,duplicates_skipped=duplicates,
                  caveat='Held out from this KD run, not guaranteed unseen during teacher pretraining. Near-duplicate passages are not exhaustively removed.',
                  files_sha256={n:hashlib.sha256((tmp/n).read_bytes()).hexdigest() for n in ['dataset.pt','validation.pt']})
        (tmp/'manifest.json').write_text(json.dumps(meta,indent=2));tmp.rename(out)
    except BaseException:shutil.rmtree(tmp);raise
    print(json.dumps({k:list(v) for k,v in targets.items()},indent=2));print(out)

if __name__=='__main__':main()
