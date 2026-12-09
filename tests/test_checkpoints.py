import json
import tempfile
import unittest
from pathlib import Path
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from checkpoints import save_checkpoint
from smollm_analog import analogize, restore

class CheckpointTests(unittest.TestCase):
    def test_evaluable_atomic_snapshot_and_retention(self):
        torch.set_num_threads(2)
        model=LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=16,intermediate_size=32,
            num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2)).eval()
        cfg=dict(clip_sigma=2.5,noise_std=.03,range_init_batches=0)
        analogize(model,cfg)
        optimizer=torch.optim.AdamW(model.parameters())
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda _:1.)
        x=torch.tensor([[1,2,3]])
        model(x).logits.sum().backward();optimizer.step();scheduler.step()
        rng=torch.Generator().manual_seed(3)
        with tempfile.TemporaryDirectory() as d:
            for step in [1,2,3]:
                path=save_checkpoint(d,step,model,cfg,optimizer,scheduler,[],torch.arange(2),1,rng)
            self.assertEqual(len(list((Path(d)/'checkpoints').glob('step-*'))),2)
            loaded,_=restore(path,torch.device('cpu'))
            torch.testing.assert_close(loaded(x).logits,model(x).logits)
            state=torch.load(path/'training_state.pt',weights_only=True)
            self.assertEqual(state['step'],3)
            self.assertTrue(state['optimizer']['state'])
            self.assertEqual(list((Path(d)/'checkpoints').glob('.pending-*')),[])

if __name__=='__main__': unittest.main()
