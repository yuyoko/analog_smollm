import unittest
import torch
from pcm_noise import pcm_weights, noise_std, OD, TD


class PCMTests(unittest.TestCase):
    def test_zero_weights_finite_deterministic_and_no_mutation(self):
        w = torch.tensor([[0., 0., 0.], [0.1, -0.4, 1.]])
        original = w.clone()
        a = pcm_weights(w, torch.Generator().manual_seed(0))
        b = pcm_weights(w, torch.Generator().manual_seed(0))
        c = pcm_weights(w, torch.Generator().manual_seed(1))
        self.assertTrue(torch.isfinite(a).all())
        torch.testing.assert_close(a[0], torch.zeros(3), rtol=0, atol=0)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(w, original, rtol=0, atol=0)
        self.assertFalse(torch.equal(a, c))

    def test_empirical_noise_matches_low_and_high_conductance_branches(self):
        # Conductances ~18, 72, 180 exercise both sides of the 52.5 threshold.
        torch.set_num_threads(1)
        row = torch.tensor([0., 0.1, 0.4, 1.])
        w = row.repeat(20000, 1)
        actual = pcm_weights(w, torch.Generator().manual_seed(12))
        scale = 1 / (1 + torch.finfo(torch.float16).tiny)
        g = row * scale * 180
        expected_std = torch.where(g > 52.5, noise_std(g, TD), noise_std(g, OD)).float() / 180 / scale
        torch.testing.assert_close(actual[:, 1:].std(0), expected_std[1:], rtol=0.04, atol=0)
        torch.testing.assert_close(actual[:, 1:].mean(0), row[1:], rtol=0, atol=0.002)

    def test_tiling_and_channel_scaling(self):
        w = torch.tensor([[1., .1, .001, .0001, 0.]])
        a = pcm_weights(w, torch.Generator().manual_seed(0), 2)
        b = pcm_weights(w, torch.Generator().manual_seed(0), -1)
        self.assertEqual(a.shape, w.shape)
        self.assertTrue(torch.isfinite(a).all())
        self.assertFalse(torch.equal(a, b))
