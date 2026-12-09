import copy,json,tempfile,unittest,sys,os
from pathlib import Path
from unittest.mock import patch,MagicMock
import torch
from transformers import LlamaConfig,LlamaForCausalLM
from analog_silu import modules
from smollm_analog import analogize
from offline_suite import COMMON,ACT
from cross_activation_eval import set_mode,evaluate_conditions,MODES
from long_offline_suite import train_command

class CrossActivationTests(unittest.TestCase):
    def test_switch_preserves_weights_ranges_and_scales(self):
        torch.set_num_threads(2)
        model=LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=16,intermediate_size=32,
                num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2))
        analogize(model,dict(COMMON,**ACT,activation_mode='ideal'))
        before=copy.deepcopy(model.state_dict())
        for mode in MODES:
            set_mode(model,mode)
            self.assertTrue(all(m.mode==mode for m in modules(model)))
            for k,v in model.state_dict().items():torch.testing.assert_close(v,before[k],rtol=0,atol=0)
        tokens=torch.randint(0,32,(1,8))
        with tempfile.TemporaryDirectory() as d,patch('cross_activation_eval.examples',return_value=[]):
            args=(model,{'wikitext':{'eval':tokens}},dict(COMMON,**ACT),torch.device('cpu'),None,Path(d),{'weights_sha256':'tiny'})
            results=evaluate_conditions(*args)
            self.assertEqual(len(results),8)
            for r in results:
                self.assertEqual([x['seed'] for x in r['rows']],list(range(10)))
                self.assertTrue(all(x['tokens']==7 for x in r['rows']))
            # A completed condition must not run model forwards again.
            with patch('cross_activation_eval.evaluate_noise',side_effect=AssertionError('duplicate evaluation')):
                self.assertEqual(evaluate_conditions(*args),results)
            with self.assertRaises(ValueError):evaluate_conditions(*args[:-1],{'weights_sha256':'changed'})
        for k,v in model.state_dict().items():torch.testing.assert_close(v,before[k],rtol=0,atol=0)

    def test_complete_cross_matrix_and_report_on_tiny_models(self):
        from cross_activation_eval import main,save
        from long_offline_suite import report
        torch.set_num_threads(2)
        clean=LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=16,intermediate_size=32,
            num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'data';data.mkdir();out=root/'evaluation'
            ds=dict(model='tiny',model_commit='tiny-rev',train=torch.randint(0,32,(2,8)),eval=torch.randint(0,32,(1,8)))
            for file in ['fineweb.pt','wikitext-test.pt']:torch.save(ds,data/file)
            save(data/'manifest.json',dict(test=True))
            for mode in MODES:
                path=root/mode;path.mkdir()
                cfg=dict(COMMON,**ACT,activation_mode=mode,model='tiny',model_commit='tiny-rev',baseline_calibration_batches=2)
                student=copy.deepcopy(clean);analogize(student,cfg)
                student.config.save_pretrained(path);save(path/'run_config.json',cfg)
                from checkpoints import save_weights_atomic
                for kind in ['last','best']:save_weights_atomic(student,path/f'{kind}_model.pt')
            args=['cross_activation_eval.py','--data-root',str(data),'--output',str(out),'--device','cpu','--checkpoint']
            with patch('cross_activation_eval.load_base',side_effect=lambda *a,**kw:copy.deepcopy(clean)),patch('transformers.AutoTokenizer.from_pretrained',return_value=MagicMock()),patch('cross_activation_eval.examples',return_value=[]),patch.dict(os.environ,{'WANDB_MODE':'disabled'}):
                with patch.object(sys,'argv',args+[str(root/'ideal'),'--baseline']):main()
                for mode in MODES:
                    with patch.object(sys,'argv',args+[str(root/mode)]):main()
            report(out)
            import csv
            with (out/'metrics.csv').open() as f:rows=list(csv.DictReader(f))
            # 2 teacher + 16 before + 4 trained x 2 checkpoints x 4 modes x 2 noise x 2 datasets.
            self.assertEqual(len(rows),146)
            self.assertTrue((out/'examples.json').exists())
            self.assertIn('Trained model', (out/'metrics.md').read_text())

    def test_all_modes_have_identical_training_budget(self):
        settings=[train_command(mode,Path('runs/test')/mode,Path('data/test'),49152)[1] for mode in MODES]
        for cfg in settings:
            for k in ['activation_mode','output','wandb_name']:cfg.pop(k)
        self.assertTrue(all(cfg==settings[0] for cfg in settings))
        self.assertEqual(settings[0]['validation_every'],4096)
        self.assertEqual(settings[0]['save_every'],500)

if __name__=='__main__':unittest.main()
