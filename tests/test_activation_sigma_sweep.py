import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import torch
from transformers import LlamaConfig,LlamaForCausalLM
from analog_silu import modules
from offline_suite import COMMON,ACT
from smollm_analog import analogize
from activation_sigma_sweep import configure_deployment,evaluate_cell,reuse_source,cell_key
from cross_activation_eval import save

class SigmaSweepTests(unittest.TestCase):
    def model(self):
        torch.set_num_threads(2)
        m=LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=16,intermediate_size=32,
            num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2))
        analogize(m,dict(COMMON,**ACT,activation_mode='analog_full'))
        return m

    def test_deployment_switch_preserves_weights_and_calibration(self):
        m=self.model();before=copy.deepcopy(m.state_dict())
        for mode in ['ideal','analog_curve','analog_full','noise_only']:
            for sigma in [.01,.1,.5,1.]:
                configure_deployment(m,mode,sigma)
                self.assertTrue(all(a.mode==mode and a.noise==sigma for a in modules(m)))
                for k,v in m.state_dict().items():torch.testing.assert_close(v,before[k],rtol=0,atol=0)

    def test_each_seed_is_saved_and_completed_seeds_are_not_rerun(self):
        m=self.model();tokens=torch.randint(0,32,(2,8));cfg=dict(COMMON,**ACT)
        identity=dict(eval_mode='analog_full',activation_sigma=.5,weight_noise='pcm',train_mode='ideal',split='tiny')
        with tempfile.TemporaryDirectory() as tmp,patch('activation_sigma_sweep.SEEDS',[0,1]):
            root=Path(tmp)
            evaluate_cell(m,tokens,torch.device('cpu'),cfg,identity,root)
            for seed in [0,1]:
                row=json.loads((root/f'seed-{seed}.json').read_text())['row']
                self.assertEqual(row['seed'],seed);self.assertEqual(row['tokens'],14)
            with patch('smollm_analog.evaluate_noise',side_effect=AssertionError('duplicate inference')):
                evaluate_cell(m,tokens,torch.device('cpu'),cfg,identity,root)
            changed=dict(identity,activation_sigma=1.)
            with self.assertRaises(ValueError):evaluate_cell(m,tokens,torch.device('cpu'),cfg,changed,root)

    def test_only_noise_invariant_modes_can_reuse_other_sigmas(self):
        with tempfile.TemporaryDirectory() as tmp,patch('activation_sigma_sweep.SEEDS',[0,1]):
            root=Path(tmp);key={'checkpoint':'last','train_mode':'ideal'}
            for deploy in ['ideal','analog_curve','analog_full','noise_only']:
                identity=dict(key,split='wikitext',eval_mode=deploy,weight_noise='pcm')
                path=root/'cross-eval'/'ideal'/'last'/f'wikitext-{deploy}-pcm.json'
                save(path,dict(identity=identity,rows=[{'seed':0},{'seed':1}]))
                self.assertIsNotNone(reuse_source(root,'ideal','wikitext',deploy,'pcm',.01,key))
                result=reuse_source(root,'ideal','wikitext',deploy,'pcm',1.,key)
                self.assertEqual(result is not None,deploy in ['ideal','analog_curve'])
            with self.assertRaises(ValueError):reuse_source(root,'ideal','wikitext','ideal','pcm',.01,dict(key,weights_sha256='changed'))

if __name__=='__main__':unittest.main()
