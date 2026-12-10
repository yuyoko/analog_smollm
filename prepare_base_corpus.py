"""Base SmolLM2: FineWeb KD train/validation; external full WikiText-2 raw test."""
import argparse,hashlib,json,shutil,tempfile
from pathlib import Path
from prepare_fineweb import pack_documents,split_for,DATASET,CONFIG

MODEL='HuggingFaceTB/SmolLM2-135M'
ROOT=Path('data/base-fineweb-wikitext-v1')


def fineweb_partition(key,seed):
    return "eval" if split_for(key,seed)=="eval" else "train"


def test_windows(ids,context=4096):
    """Score every token except the first once. One-token overlap; preserve tail."""
    if context<2 or len(ids)<2:raise ValueError('At least two tokens required')
    return [ids[start:start+context] for start in range(0,len(ids)-1,context-1)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT)
    p.add_argument('--train-blocks',type=int,default=1024)
    p.add_argument('--eval-blocks',type=int,default=32)
    a=p.parse_args()
    if min(a.train_blocks,a.eval_blocks)<1:p.error('Positive block counts required')
    root=a.output
    if root.exists():
        meta=json.loads((root/'manifest.json').read_text())
        if meta['train_shape']!=[a.train_blocks,4096] or meta['validation_shape']!=[a.eval_blocks,4096]:
            raise ValueError('Existing dataset budget differs; use a new output directory')
        for name,digest in meta['sha256'].items():
            if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:raise ValueError('Dataset checksum changed')
        print(f'Reusing {root}');return
    import torch
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer
    model_rev='93efa2f097d58c2a74874c7e644dbc9b0cee75a2'
    fineweb_rev='3ba9d605774198c5868892d7a8deda78031a781f';wiki_rev='b08601e04326c79dfdd32d625aee71d232d685c3'
    tok=AutoTokenizer.from_pretrained(MODEL,revision=model_rev)
    rows=load_dataset(DATASET,CONFIG,revision=fineweb_rev,split='train',streaming=True).shuffle(seed=42,buffer_size=10000)
    print(f'Packing {a.train_blocks * 4096:,} training tokens from FineWeb (streaming)...',flush=True)
    blocks,docs,dups=pack_documents(rows,tok,{'train':(a.train_blocks,4096),'eval':(a.eval_blocks,4096)},42,split_assignment=fineweb_partition)
    wiki=load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',revision=wiki_rev,split='test')
    # Preserve all rows, including empty rows, and use the same joining protocol for every model.
    text='\n\n'.join(wiki['text']);ids=tok.encode(text,add_special_tokens=False)
    windows=test_windows(ids)
    common=dict(model=MODEL,model_commit=model_rev,seed=42)
    train=torch.tensor(blocks['train'],dtype=torch.int32)
    root.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix='.base-corpus-',dir=root.parent))
    try:
        torch.save(dict(common,source=f'{DATASET}/{CONFIG}@{fineweb_rev}; eval is validation only',
                        train=train,eval=torch.tensor(blocks['eval'],dtype=torch.int32)),tmp/'fineweb.pt')
        torch.save(dict(common,source=f'Salesforce/wikitext/wikitext-2-raw-v1/test@{wiki_rev}',
                        train=train[:32].clone(),eval=[torch.tensor(row,dtype=torch.int32) for row in windows],
                        test_protocol='join all rows with two newlines; no added special tokens; context 4096, stride 4095; retain tail',
                        expected_scored_tokens=len(ids)-1),tmp/'wikitext-test.pt')
        meta=dict(model=MODEL,model_revision=model_rev,fineweb_revision=fineweb_rev,wikitext_revision=wiki_rev,
                  documents=docs,duplicates_skipped=dups,train_shape=[a.train_blocks,4096],validation_shape=[a.eval_blocks,4096],
                  wikitext_rows=len(wiki),wikitext_scored_tokens=len(ids)-1,
                  warning='FineWeb train/validation are document-disjoint for this KD run; pretraining overlap and cross-corpus near-duplicates are not ruled out.',
                  sha256={n:hashlib.sha256((tmp/n).read_bytes()).hexdigest() for n in ['fineweb.pt','wikitext-test.pt']})
        (tmp/'manifest.json').write_text(json.dumps(meta,indent=2));tmp.rename(root)
    except BaseException:shutil.rmtree(tmp);raise
    print(json.dumps({k:v for k,v in meta.items() if k!='documents'},indent=2))

if __name__=='__main__':main()
