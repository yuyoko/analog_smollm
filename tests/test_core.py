import copy
import importlib.util
import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM
from smollm_analog import analogize, analog_layers, evaluate_noise, kd_loss, make_scheduler


class DistillationTests(unittest.TestCase):
    def test_polynomial_schedule_warmup_peak_and_end(self):
        optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=5e-7)
        scheduler = make_scheduler(optimizer, 100, 0.02, 1e-7)
        self.assertEqual(optimizer.param_groups[0]['lr'], 0)
        rates = []
        for _ in range(100):
            optimizer.step()
            scheduler.step()
            rates.append(optimizer.param_groups[0]['lr'])
        self.assertAlmostEqual(rates[1], 5e-7, places=12)
        self.assertAlmostEqual(rates[-1], 1e-7, places=12)
        self.assertGreater(rates[1], rates[50])

    def test_identical_distribution_zero_and_teacher_frozen(self):
        teacher = torch.randn(2, 3, 17, requires_grad=True)
        student = teacher.detach().clone().requires_grad_()
        loss = kd_loss(student, teacher)
        self.assertLess(abs(loss.item()), 1e-6)
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertLess(student.grad.abs().max().item(), 1e-6)

    def test_kl_matches_explicit_teacher_student_definition(self):
        teacher = torch.randn(2, 3, 17)
        student = torch.randn(2, 3, 17, requires_grad=True)
        p = teacher.softmax(-1)
        expected = (p * (teacher.log_softmax(-1) - student.log_softmax(-1))).sum() / 6
        torch.testing.assert_close(kd_loss(student, teacher), expected)
        kd_loss(student, teacher).backward()
        self.assertTrue(torch.isfinite(student.grad).all())


@unittest.skipUnless(importlib.util.find_spec("aihwkit_lightning"), "Official AIHWKIT not installed")
class AnalogIntegrationTests(unittest.TestCase):
    def test_tied_weights_training_noise_and_restore(self):
        torch.manual_seed(0)
        cfg = LlamaConfig(vocab_size=32, hidden_size=32, intermediate_size=64,
                          num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                          tie_word_embeddings=True, use_cache=False)
        teacher = LlamaForCausalLM(cfg).eval()
        student = copy.deepcopy(teacher)
        names = analogize(student, {"clip_sigma": 2.5, "noise_std": 0.03, "range_init_batches": 1})
        self.assertEqual(len(names), 7)
        self.assertIs(student.lm_head.weight, student.model.embed_tokens.weight)
        x = torch.randint(0, 32, (1, 16))
        optimizer = torch.optim.AdamW(student.parameters(), lr=1e-4)
        for _ in range(3):
            student.train()
            optimizer.zero_grad()
            kd_loss(student(x).logits, teacher(x).logits).backward()
            self.assertTrue(any(p.grad is not None for n,p in student.named_parameters() if n.endswith('input_range')))
            optimizer.step()
            with torch.no_grad():
                for _, layer in analog_layers(student): layer.clip_weights()
        student.eval()
        before = student(x).logits.detach()
        saved = {n: m.weight.detach().clone() for n,m in analog_layers(student)}
        report = evaluate_noise(student, x.cpu(), torch.device('cpu'), [0, 0.03], [0, 1])
        self.assertEqual(len(report), 4)
        for n,m in analog_layers(student): torch.testing.assert_close(m.weight, saved[n], rtol=0, atol=0)
        torch.testing.assert_close(student(x).logits, before)


if __name__ == '__main__':
    unittest.main()
