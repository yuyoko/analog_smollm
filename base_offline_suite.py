"""Fresh base-model experiment; no Instruct checkpoints or OPD."""
import argparse,json
from pathlib import Path
from offline_suite import COMMON,ACT,call
from prepare_base_corpus import MODEL,ROOT

MODES=['ideal','analog_curve','analog_full','noise_only']


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--weight-clipping',choices=['off','on'],default='off')
    a=p.parse_args()
    tag='noclip' if a.weight_clipping=='off' else 'clip25'
    settings=dict(COMMON,weight_clipping=a.weight_clipping)
    data=str(ROOT/'fineweb.pt');test=str(ROOT/'wikitext-test.pt')
    for mode in MODES:
        root=Path(f'runs/base-fineweb-{mode}-{tag}-v1')
        if root.exists():
            if not (root/'metrics.json').exists():raise RuntimeError(f'Partial run {root}: refusing to restart and discard progress')
            cfg=json.loads((root/'run_config.json').read_text())
            expected=dict(settings,**ACT,activation_mode=mode,model=MODEL,data=data,selection_from_eval=True)
            if any(cfg.get(k)!=v for k,v in expected.items()):raise ValueError(f'Configuration mismatch: {root}')
        else:
            args=['smollm_analog.py','train','--model',MODEL,'--data',data,'--output',str(root),
                  '--activation-mode',mode,'--selection-from-eval','--save-every','100','--keep-checkpoints','2',
                  '--eval-noise','pcm','--eval-seeds',*[str(i) for i in range(10)],'--wandb-name',root.name]
            for k,v in {**settings,**ACT}.items():
                if isinstance(v,bool):
                    if v:args.append('--'+k.replace('_','-'))
                else:args+=['--'+k.replace('_','-'),str(v)]
            call(*args)
    # Test only after all configurations finish training/selection.
    for mode in MODES:
        root=Path(f'runs/base-fineweb-{mode}-{tag}-v1')
        for kind in ['last','best']:
            for noise in ['pcm','gaussian']:
                report=f'wikitext-{kind}-{noise}.json'
                if (root/report).exists():continue
                call('smollm_analog.py','eval','--checkpoint',root,'--weights',f'{kind}_model.pt',
                     '--data',test,'--eval-noise',noise,'--eval-sigmas','0','--eval-seeds',*[str(i) for i in range(10)],
                     '--report-name',report,'--wandb-name',f'{root.name}-test-{kind}-{noise}')
        call('offline_examples.py','--checkpoint',root)
    call('base_report.py','--tag',tag)

if __name__=='__main__':main()
