"""Fixed prompts and greedy decoding; illustrative outputs, not an accuracy metric."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import torch
from transformers import AutoTokenizer
from analog_silu import evaluation_device
from smollm_analog import restore,load_base,analog_layers,amp,device_or_fail
from pcm_noise import pcm_weights

PROMPTS=['Explain why the sky is blue in two sentences.',
         'A shop has 12 apples and sells 5. How many apples remain? Explain briefly.']

@contextmanager
def hardware(model,condition,device):
    layers=analog_layers(model)
    saved=[(m,m.weight.detach().clone()) for _,m in layers] if condition=='pcm' else []
    try:
        if saved:
            g=torch.Generator(device=device).manual_seed(0)
            with torch.no_grad():
                for m,w in saved:m.weight.copy_(pcm_weights(w,g,-1))
        with evaluation_device(model,0):yield
    finally:
        with torch.no_grad():
            for m,w in saved:m.weight.copy_(w)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--output-name',default='examples.json')
    a=p.parse_args();root=Path(a.checkpoint);path=root/a.output_name
    if path.exists():
        if json.loads(path.read_text()).get('complete'):print(f'Reusing {path}');return
        raise RuntimeError(f'Partial example file: {path}; inspect before replacing')
    d=device_or_fail(a.device);torch.set_num_threads(4)
    cfg=json.loads((root/'run_config.json').read_text())
    tok=AutoTokenizer.from_pretrained(cfg['model'],revision=cfg.get('model_commit'))
    prompts=PROMPTS if cfg['model'].endswith('-Instruct') else ['The sky appears blue because', 'After selling five of the twelve apples, the shop has']
    report=dict(complete=False,device=a.device,precision='BF16 autocast' if a.device=='cuda' else 'FP32',
                decoding='greedy',max_new_tokens=48,hardware_seed=0,prompts=prompts,rows=[])
    for kind in ['teacher','last','best']:
        weights=f'{kind}_model.pt'
        if kind!='teacher' and not (root/weights).exists():continue
        model=load_base(cfg['model'],d,cfg.get('model_commit')).eval() if kind=='teacher' else restore(root,d,weights)[0]
        for condition in (['digital'] if kind=='teacher' else ['zero_weight_noise','pcm']):
            for prompt in prompts:
                encoded=tok.apply_chat_template([{'role':'user','content':prompt}],add_generation_prompt=True,
                    return_tensors='pt',return_dict=True).to(d) if cfg['model'].endswith('-Instruct') else tok(prompt,return_tensors='pt',add_special_tokens=True).to(d)
                with hardware(model,condition,d),torch.inference_mode(),amp(d):
                    ids=model.generate(**encoded,do_sample=False,max_new_tokens=48,use_cache=True,
                                       pad_token_id=tok.eos_token_id)
                report['rows'].append(dict(model=kind,weight_noise=condition,prompt=prompt,
                    response=tok.decode(ids[0,encoded['input_ids'].shape[1]:],skip_special_tokens=True)))
                path.write_text(json.dumps(report,indent=2,ensure_ascii=False))
        del model
    report['complete']=True;path.write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(path)

if __name__=='__main__':main()
