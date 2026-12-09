import copy
import unittest
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from smollm_analog import analogize, analog_layers, student_rollout, kd_loss

class OPDTests(unittest.TestCase):
    def test_rollout_freezes_buffers_restores_mode_and_supports_kd(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        teacher = LlamaForCausalLM(LlamaConfig(
            vocab_size=32, hidden_size=32, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
            bos_token_id=1, eos_token_id=2, tie_word_embeddings=True)).eval()
        student = copy.deepcopy(teacher)
        analogize(student, dict(clip_sigma=2.5, noise_std=.03, range_init_batches=2))
        self.assertTrue(all(not m.training for _,m in analog_layers(student)))
        # Ideal analog conversion must preserve digital logits exactly.
        saved = []
        for _,m in analog_layers(student):
            saved.append(copy.deepcopy(m.rpu_config))
            m.rpu_config.pre_post.input_range.enable=False
            m.rpu_config.forward.inp_res=-1
            m.rpu_config.forward.out_res=-1
            m.rpu_config.forward.out_bound=-1
        probe = torch.tensor([[1,3,4]])
        torch.testing.assert_close(student(probe).logits, teacher(probe).logits)
        for (_,m),cfg in zip(analog_layers(student),saved): m.rpu_config=cfg
        student.train()
        state = {k:v.clone() for k,v in student.state_dict().items()}
        x = student_rollout(student, 1, 8, torch.device('cpu'))
        self.assertEqual(tuple(x.shape), (1,8))
        self.assertEqual(x[0,0].item(), 1)
        self.assertTrue(student.training)
        for k,v in student.state_dict().items(): torch.testing.assert_close(v,state[k])
        self.assertTrue(all(p.grad is None for p in student.parameters()))
        kd_loss(student(x).logits, teacher(x).logits).backward()
        self.assertTrue(any(p.grad is not None for p in student.parameters()))
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))

if __name__ == '__main__': unittest.main()
