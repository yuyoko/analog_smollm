import copy,json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch,MagicMock
import torch
from transformers import LlamaConfig,LlamaForCausalLM
from offline_suite import COMMON,ACT,DATA,audit
from checkpoints import validation_score
from smollm_analog import analogize,main,restore

class OfflineWorkflowTests(unittest.TestCase):
    def test_fairness_rejects_changed_budget(self):
        cfg=dict(COMMON,**ACT,data=DATA,model='HuggingFaceTB/SmolLM2-135M-Instruct',activation_mode='analog_curve')
        audit(cfg,'analog_curve')
        cfg['steps']=100
        with self.assertRaises(ValueError):audit(cfg,'analog_curve')

    def test_validation_does_not_change_training_rng_weights_or_mode(self):
        torch.set_num_threads(2)
        model=LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=16,intermediate_size=32,
            num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2))
        analogize(model,dict(clip_sigma=2.5,noise_std=.03,range_init_batches=0))
        before={k:v.clone() for k,v in model.state_dict().items()}
        tokens=torch.randint(0,32,(1,8));rng=torch.get_rng_state().clone()
        score,rows=validation_score(model,tokens,torch.device('cpu'),[100,101])
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        for k,v in model.state_dict().items():torch.testing.assert_close(v,before[k],rtol=0,atol=0)
        self.assertEqual(len(rows),2)

    def test_offline_end_to_end_last_best_evaluable(self):
        self._run_checkpoint_test(False)

    def test_base_protocol_selects_only_from_fineweb_eval(self):
        self._run_checkpoint_test(True)

    def _run_checkpoint_test(self, selection_from_eval):
        torch.set_num_threads(2)
        base=LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=16,intermediate_size=32,
            num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2,tie_word_embeddings=True))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);data=root/'data.pt';val=root/'validation.pt';out=root/'run'
            torch.save(dict(model='tiny-test',train=torch.randint(0,32,(3,16)),eval=torch.randint(0,32,(1,16))),data)
            torch.save(dict(model='tiny-test',train=torch.randint(0,32,(1,8))),val)
            argv=['smollm_analog.py','train','--model','tiny-test','--device','cpu','--data',str(data),
              '--output',str(out),'--steps','3','--save-every','1','--range-init-batches','0',
              '--baseline-calibration-batches','2','--precalibrate-ranges','--weight-clipping','off',
              '--validation-data',str(val),'--activation-mode','analog_full','--eval-noise','gaussian',
              '--eval-sigmas','0','--eval-seeds','0','1','--wandb-mode','disabled','--wandb-dir',str(root/'wandb')]
            if selection_from_eval:
                i=argv.index('--validation-data');del argv[i:i+2];argv.extend(['--selection-from-eval','--validation-every','2'])
            with patch.object(sys,'argv',argv),patch('smollm_analog.load_base',side_effect=lambda *a,**kw:copy.deepcopy(base)),patch('smollm_analog.AutoTokenizer.from_pretrained',return_value=MagicMock()):
                main()
            self.assertTrue((out/'last_model.pt').exists());self.assertTrue((out/'best_model.pt').exists())
            last,_=restore(out,torch.device('cpu'),'last_model.pt')
            best,_=restore(out,torch.device('cpu'),'best_model.pt')
            history=[json.loads(l) for l in (out/'validation_history.jsonl').read_text().splitlines()]
            if selection_from_eval:self.assertEqual([r['step'] for r in history],[2,3])
            selected=json.loads((out/'best_model.json').read_text())
            self.assertAlmostEqual(selected['validation_nll'],min(r['nll'] for r in history))
            self.assertEqual(json.loads((out/'last_model.json').read_text())['step'],3)
            saved=torch.load(out/'analog_state.pt',weights_only=True)
            for k,v in last.state_dict().items():torch.testing.assert_close(v,saved[k],rtol=0,atol=0)

if __name__=='__main__':unittest.main()
