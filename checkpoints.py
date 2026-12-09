"""Atomic, evaluable periodic snapshots with optimizer and RNG state."""
import json
import shutil
import tempfile
from pathlib import Path
import torch


def save_checkpoint(out, step, student, cfg, optimizer, scheduler, history,
                    order, cursor, order_rng, keep=2):
    root = Path(out) / 'checkpoints'
    root.mkdir(parents=True, exist_ok=True)
    target = root / f'step-{step:08d}'
    if target.exists():
        raise FileExistsError(target)
    tmp = Path(tempfile.mkdtemp(prefix='.pending-', dir=root))
    try:
        student.config.save_pretrained(tmp)
        (tmp / 'run_config.json').write_text(json.dumps(dict(cfg, checkpoint_step=step), indent=2))
        torch.save({k:v.detach().cpu() for k,v in student.state_dict().items()}, tmp/'analog_state.pt')
        torch.save(dict(step=step, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                        history=history, order=order, cursor=cursor,
                        order_rng=order_rng.get_state(), torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []),
                   tmp/'training_state.pt')
        (tmp/'checkpoint.json').write_text(json.dumps(dict(format='smollm-periodic-v1',step=step)))
        tmp.rename(target)
    except BaseException:
        shutil.rmtree(tmp)
        raise
    snapshots=[]
    for p in root.glob('step-*'):
        marker=p/'checkpoint.json'
        if marker.exists() and json.loads(marker.read_text()).get('format')=='smollm-periodic-v1':
            snapshots.append(p)
    for old in sorted(snapshots)[:-keep]:
        shutil.rmtree(old)
    return target


def save_weights_atomic(model, path):
    """Evaluation-only .pt with all parameters and buffers, atomically replaced."""
    import os
    path=Path(path)
    fd,name=tempfile.mkstemp(prefix='.weights-',suffix='.pt',dir=path.parent)
    os.close(fd)
    try:
        torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},name)
        os.replace(name,path)
    finally:
        if Path(name).exists(): Path(name).unlink()


def validation_score(model, tokens, device, seeds):
    # Use separate validation seeds; preserve training RNG/mode and all noise state.
    from smollm_analog import evaluate_noise
    import statistics
    was_training=model.training
    try:
        with torch.random.fork_rng(devices=[device.index or 0] if device.type=='cuda' else []):
            rows=evaluate_noise(model,tokens,device,[0.],seeds,'pcm',-1)
        return statistics.mean(r['nll'] for r in rows),rows
    finally:
        model.train(was_training)
