import copy
import unittest
import torch
from torch.nn import functional as F
from transformers import LlamaConfig, LlamaForCausalLM
from analog_silu import AnalogSiLU, install, modules, calibrate, evaluation_device, select_layers
from comparison_report import enrich_report

class AnalogSiLUTests(unittest.TestCase):
    def setUp(self): torch.set_num_threads(2)
    def test_ideal_exact_and_curve_knots_and_gradients(self):
        a=AnalogSiLU({'activation_mode':'ideal'},0)
        x=torch.linspace(-1,1,17,requires_grad=True)
        torch.testing.assert_close(a(x),F.silu(x),rtol=0,atol=0)
        a.mode='analog_curve'
        torch.testing.assert_close(a(x),F.silu(x),rtol=1e-5,atol=1e-7)
        a(x).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        torch.testing.assert_close(a(torch.tensor([-10.,10.])),F.silu(torch.tensor([-1.,1.])))

    def test_dynamic_rms_static_mismatch_and_seed_restore(self):
        a=AnalogSiLU(dict(activation_mode='noise_only',activation_noise=.02),1)
        a.output_scale.fill_(3.)
        model=torch.nn.Sequential(a)
        x=torch.zeros(100000)
        with evaluation_device(model,3):
            first=a(x);second=a(x)
        with evaluation_device(model,3): torch.testing.assert_close(a(x),first,rtol=0,atol=0)
        self.assertFalse(torch.equal(first,second))
        self.assertAlmostEqual(first.std().item(),.06,delta=.001)
        self.assertIsNone(a.generator)
        b=AnalogSiLU(dict(activation_mode='analog_full',activation_noise=0.,activation_gain_std=.1),0)
        b.sample_device(3)
        torch.testing.assert_close(b(x[:5]),b(x[:5]))
        old=b.gain_in.clone();b.sample_device(4)
        self.assertFalse(torch.equal(old,b.gain_in))

    def test_calibration_selection_checkpoint_and_full_model(self):
        teacher=LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=16,intermediate_size=32,
            num_hidden_layers=3,num_attention_heads=2,num_key_value_heads=2)).eval()
        student=copy.deepcopy(teacher)
        cfg=dict(activation_mode='analog_full',activation_layers='0,2',activation_noise=.01)
        install(student,cfg)
        data=torch.randint(0,32,(2,8))
        calibrate(student,teacher,data,torch.device('cpu'),2)
        self.assertEqual([a.index for a in modules(student)],[0,2])
        self.assertTrue(all(a.calibrated==1 and a.output_scale>0 for a in modules(student)))
        restored=copy.deepcopy(teacher);install(restored,cfg);restored.load_state_dict(student.state_dict())
        with evaluation_device(student,9): expected=student(data).logits
        with evaluation_device(restored,9): actual=restored(data).logits
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        student(data).logits.sum().backward()
        self.assertTrue(student.model.layers[0].mlp.gate_proj.weight.grad.abs().sum()>0)
        self.assertEqual(select_layers('first:2',3),{0,1})
        with self.assertRaises(ValueError): select_layers('3',3)

    def test_paired_ten_seed_summary(self):
        teacher=dict(nll=1.,perplexity=2.718,tokens=7)
        rows=[dict(seed=i,noise_model='pcm',sigma=None,nll=2+i/10,perplexity=7+i,tokens=7) for i in range(10)]
        r=dict(teacher_digital=teacher,student_before=rows,student_analog=copy.deepcopy(rows))
        enrich_report(r,{})
        self.assertEqual(len(r['paired_comparison']),30)
        self.assertEqual(len(r['teacher_by_seed']),10)
        self.assertEqual(r['summary'][0]['nll_std'],0.)
        self.assertEqual(r['summary'][1]['seeds'],10)

if __name__=='__main__': unittest.main()
