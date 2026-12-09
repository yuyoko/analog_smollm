import unittest
import wandb
from tracking import log_final, log_comparison


class TrackingTests(unittest.TestCase):
    def test_pcm_is_not_labeled_as_a_gaussian_percentage(self):
        with wandb.init(mode="disabled") as run:
            row = {"noise_model": "pcm", "sigma": None, "seed": 0,
                   "nll": 2., "perplexity": 7.4, "tokens": 10}
            report = {"teacher_digital": {"nll": 1., "perplexity": 2.7, "tokens": 10},
                      "student_before": [row], "student_analog": [row], "evaluation": "PCM test fixture"}
            log_comparison(run, report)
            self.assertEqual(run.summary['eval/student_before/pcm/nll_mean'], 2.)
            self.assertEqual(run.summary['eval/student_after/pcm/nll_mean'], 2.)

    def test_seed_aggregation_and_missing_perplexity(self):
        # Disabled mode exercises SDK types without network or background sockets.
        with wandb.init(mode="disabled") as run:
            report = {
                "teacher_digital": {"nll": 1.0, "perplexity": 2.7, "tokens": 10},
                "student_analog": [
                    {"sigma": 0.03, "seed": 0, "nll": 1.0, "perplexity": 2.0, "tokens": 10},
                    {"sigma": 0.03, "seed": 1, "nll": 3.0, "perplexity": None, "tokens": 10},
                ],
                "train_tokens": 10, "train_seconds": 1.0,
                "train_tokens_per_second": 10.0, "peak_allocated_gb": None,
                "analog_layers": 7, "input_range_gradient_observed": True,
                "reload_verified": True, "evaluation": "unit-test fixture, not model results",
            }
            log_final(run, report)
            self.assertEqual(run.summary["eval/student_after/sigma_0.03/nll_mean"], 2.0)
            self.assertAlmostEqual(run.summary["eval/student_after/sigma_0.03/nll_std"], 2 ** 0.5)
            self.assertEqual(run.summary["eval/student_after/sigma_0.03/perplexity_valid_runs"], 1)
            self.assertEqual(run.summary["status"], "completed")
