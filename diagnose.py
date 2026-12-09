"""Isolate conversion, quantization, clipping and trained weights without training."""
import argparse
import copy
import json
from pathlib import Path
import torch
from smollm_analog import (load_base, analogize, analog_layers, restore, perplexity,
                           calibrate_for_baseline, write_json, amp, device_or_fail)


def digitalize(model):
    from aihwkit_lightning.nn import AnalogLinear
    for name, layer in analog_layers(model):
        parent, _, leaf = name.rpartition('.')
        setattr(model.get_submodule(parent), leaf, AnalogLinear.to_digital(layer))
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    p.add_argument('--seq-len', type=int, default=512)
    p.add_argument('--eval-blocks', type=int, default=2)
    p.add_argument('--checkpoint', default='runs/smollm-kd-4m')
    p.add_argument('--data', default='data/smollm-kd-4m.pt')
    p.add_argument('--output', default='diagnostics/ablation-cpu.json')
    a = p.parse_args()
    if Path(a.output).exists():
        raise FileExistsError(a.output)
    torch.set_num_threads(4)
    d = device_or_fail(a.device)
    cfg = json.loads((Path(a.checkpoint)/'run_config.json').read_text())
    ds = torch.load(a.data, weights_only=True, map_location='cpu')
    data = ds['eval'][:a.eval_blocks, :a.seq_len]
    calibration = ds['train'][:, :a.seq_len]
    results = {'device': a.device, 'precision': 'BF16 autocast' if a.device=='cuda' else 'FP32',
               'eval_blocks':len(data), 'seq_len':data.shape[1], 'cases':{},
               'note':'Subset diagnosis, not interchangeable with full-evaluation scores'}
    def evaluate(name, model):
        results['cases'][name] = perplexity(model, data, d)
        print(name, results['cases'][name], flush=True)
        write_json(a.output, results)

    original = load_base(cfg['model'], d, cfg.get('model_commit')).eval()
    evaluate('original_digital', original)
    probe = data[0:1,:32].to(device=d,dtype=torch.long)
    with torch.no_grad(), amp(d):
        ref = original(probe).logits.detach().cpu()
    analogize(original,cfg)
    original.eval()
    ideal_cfgs=[]
    for _, layer in analog_layers(original):
        ideal_cfgs.append((layer,copy.deepcopy(layer.rpu_config)))
        layer.rpu_config.pre_post.input_range.enable=False
        layer.rpu_config.forward.inp_res=-1
        layer.rpu_config.forward.out_res=-1
        layer.rpu_config.forward.out_bound=-1
    with torch.no_grad(), amp(d):
        ideal = original(probe).logits.detach().cpu()
    results['conversion_max_abs_logit_error'] = (ref-ideal).abs().max().item()
    evaluate('original_ideal_analog', original)
    for layer, rpu in ideal_cfgs: layer.rpu_config=rpu
    calibrate_for_baseline(original,calibration,d,cfg['baseline_calibration_batches'])
    evaluate('original_quantized_calibrated', original)
    # One clipping operation, no optimizer update; ranges stay fixed to isolate clipping.
    with torch.no_grad():
        for _, layer in analog_layers(original): layer.clip_weights()
    evaluate('original_after_one_clip_quantized', original)
    digitalize(original)
    evaluate('original_after_one_clip_digital', original)
    del original, ideal_cfgs
    trained, _ = restore(a.checkpoint,d)
    evaluate('trained_quantized',trained)
    # Preserve checkpoint's learned ranges while examining re-calibration separately.
    before={n:m.input_range.detach().cpu().clone() for n,m in analog_layers(trained)}
    for _,m in analog_layers(trained): m.input_range_update_idx.zero_()
    calibrate_for_baseline(trained,calibration,d,cfg['baseline_calibration_batches'])
    evaluate('trained_quantized_recalibrated',trained)
    results['range_recalibration_ratios']={n:(m.input_range.detach().cpu()/before[n]).tolist()
                                           for n,m in analog_layers(trained)}
    digitalize(trained)
    evaluate('trained_digital',trained)
    write_json(a.output,results)


if __name__=='__main__': main()
