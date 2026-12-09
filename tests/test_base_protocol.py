import unittest
import torch
from prepare_base_corpus import test_windows,MODEL
from smollm_analog import perplexity
from types import SimpleNamespace

class UniformModel(torch.nn.Module):
    def forward(self,x):return SimpleNamespace(logits=torch.zeros(*x.shape,16))

class BaseProtocolTests(unittest.TestCase):
    def test_base_model_is_not_instruct(self):
        self.assertEqual(MODEL,'HuggingFaceTB/SmolLM2-135M')
    def test_every_target_once_tail_retained(self):
        for count in [2,7,8,9,15,16,17,22]:
            ids=list(range(count));windows=test_windows(ids,8)
            self.assertEqual([t for row in windows for t in row[1:]],ids[1:])
            self.assertTrue(all(2<=len(row)<=8 for row in windows))
    def test_ragged_test_ppl_counts_all_targets(self):
        tokens=[torch.tensor(row) for row in test_windows([i%16 for i in range(22)],8)]
        report=perplexity(UniformModel(),tokens,torch.device('cpu'))
        self.assertEqual(report['tokens'],21)
        self.assertAlmostEqual(report['perplexity'],16.,places=4)

if __name__=='__main__':unittest.main()
