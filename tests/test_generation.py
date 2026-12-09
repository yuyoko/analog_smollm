import argparse
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import LlamaConfig, LlamaForCausalLM
from smollm_analog import generate


class BatchedGenerationTests(unittest.TestCase):
    def test_oom_retries_without_losing_completed_batches(self):
        model = LlamaForCausalLM(LlamaConfig(
            vocab_size=16, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1))
        attempts = []
        def sample(**kwargs):
            batch = kwargs['input_ids'].shape[0]
            attempts.append(batch)
            if len(attempts) == 2:
                raise torch.cuda.OutOfMemoryError('injected OOM after completed batch')
            return torch.full((batch, 8), len(attempts), dtype=torch.long)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'data.pt'
            args = argparse.Namespace(device='cpu', output=str(path), seed=0,
                                      model='test-fixture', seq_len=8, train_blocks=7,
                                      eval_blocks=2, generation_batch_size=4)
            with patch('smollm_analog.load_base', return_value=model), \
                 patch('smollm_analog.AutoTokenizer.from_pretrained', return_value=SimpleNamespace(bos_token_id=1, eos_token_id=2)), \
                 patch.object(model, 'generate', side_effect=sample):
                generate(args)
            ds = torch.load(path, weights_only=True)
            self.assertEqual(attempts, [4, 4, 2, 2, 1])
            self.assertEqual(ds['completed_batch_sizes'], [4, 2, 2, 1])
            self.assertEqual(ds['train'].shape, (7, 8))
            self.assertEqual(ds['eval'].shape, (2, 8))
            self.assertTrue((ds['train'][:4] == 1).all())

    def test_partial_final_batch_preserves_counts_and_fixed_length(self):
        model = LlamaForCausalLM(LlamaConfig(
            vocab_size=16, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            bos_token_id=1, eos_token_id=2))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'data.pt'
            args = argparse.Namespace(device='cpu', output=str(path), seed=0,
                                      model='test-fixture', seq_len=8, train_blocks=5,
                                      eval_blocks=2, generation_batch_size=3)
            with patch('smollm_analog.load_base', return_value=model), \
                 patch('smollm_analog.AutoTokenizer.from_pretrained', return_value=SimpleNamespace(bos_token_id=1, eos_token_id=2)), \
                 patch.object(model, 'generate', wraps=model.generate) as calls:
                generate(args)
            self.assertEqual([c.kwargs['input_ids'].shape[0] for c in calls.call_args_list], [3, 3, 1])
            ds = torch.load(path, weights_only=True)
            self.assertEqual(ds['train'].shape, (5, 8))
            self.assertEqual(ds['eval'].shape, (2, 8))
            self.assertTrue((ds['train'][:, 0] == 1).all())
            self.assertEqual(ds['generation_batch_size'], 3)
            self.assertIsNone(ds['sampling']['eos_token_id'])
