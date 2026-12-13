import unittest
import csv
import json
import tempfile
from pathlib import Path

from aqualora_sd21.audit import load_and_validate_prompts
from aqualora_sd21.aggregate import assemble
from aqualora_sd21.environment import ensure_runtimes, pinned_packages
from aqualora_sd21.lora_compat import wrap_legacy_target
from aqualora_sd21.metrics import binomial_tail, score_counts, threshold_for_fpr


class ThresholdTests(unittest.TestCase):
    def test_requested_threshold_boundaries(self):
        self.assertEqual(threshold_for_fpr(48, 0.01)[0], 33)
        self.assertEqual(threshold_for_fpr(48, 1e-6)[0], 41)
        self.assertGreater(binomial_tail(48, 32), 0.01)
        self.assertLessEqual(binomial_tail(48, 33), 0.01)
        self.assertGreater(binomial_tail(48, 40), 1e-6)
        self.assertLessEqual(binomial_tail(48, 41), 1e-6)
        self.assertAlmostEqual(binomial_tail(48, 33), 0.006641640781122507, places=14)
        self.assertAlmostEqual(binomial_tail(48, 41), 3.1202042194422596e-7, places=19)

    def test_scores_use_image_level_decisions_and_reuse_counts(self):
        result = score_counts([32, 33, 40, 41])
        self.assertEqual(result["n"], 4)
        self.assertAlmostEqual(result["mean_bit_accuracy"], sum([32, 33, 40, 41]) / (4 * 48))
        self.assertEqual(result["tpr_0.01"], 0.75)
        self.assertEqual(result["tpr_native"], 0.25)

    def test_rejects_invalid_scores(self):
        with self.assertRaises(ValueError):
            score_counts([])
        with self.assertRaises(ValueError):
            score_counts([49])


class ArtifactTests(unittest.TestCase):
    def test_canonical_prompts_are_hash_pinned_and_calibration_is_excluded(self):
        path = Path(__file__).parents[1] / "data" / "prompts.json"
        result = load_and_validate_prompts(path)
        self.assertEqual(result["counts"], {"train": 5000, "validation": 1000, "test": 1000})
        self.assertEqual(result["excluded_split"], "calibration")

    def test_missing_scores_remain_pending_and_tables_have_seventeen_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            summary = assemble(root / "scores", root / "results")
            self.assertEqual(summary["positive_rows"], 17)
            self.assertEqual(summary["clean_controls"], 5)
            self.assertFalse(summary["overall_complete"])
            with (root / "results" / "summary_long.csv").open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 17)
            self.assertEqual(rows[0]["status"], "pending")
            self.assertEqual(rows[0]["mean_bit_accuracy"], "")
            with (root / "results" / "main_table_tpr_1pct.csv").open(newline="", encoding="utf-8") as stream:
                table = list(csv.DictReader(stream))
            self.assertEqual(len(table), 1)
            self.assertEqual(len(table[0]), 18)


class LegacyLoraCompatibilityTests(unittest.TestCase):
    def test_conv_wrapper_preserves_parameters_training_state_and_forward(self):
        import torch

        class LegacyConv(torch.nn.Conv2d):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.lora_layer = None

        source = torch.nn.Conv2d(2, 3, 3, padding=1)
        source.eval()
        sample = torch.randn(1, 2, 5, 5)
        expected = source(sample)
        wrapped = wrap_legacy_target(source, LegacyConv, torch.nn.Linear)
        self.assertIsInstance(wrapped, LegacyConv)
        self.assertIs(wrapped.weight, source.weight)
        self.assertIs(wrapped.bias, source.bias)
        self.assertFalse(wrapped.training)
        self.assertEqual(set(wrapped.state_dict()), set(source.state_dict()))
        torch.testing.assert_close(wrapped(sample), expected, rtol=0, atol=0)

    def test_linear_wrapper_preserves_parameters_and_output(self):
        import torch

        class LegacyLinear(torch.nn.Linear):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.lora_layer = None

        source = torch.nn.Linear(5, 3)
        sample = torch.randn(4, 5)
        expected = source(sample)
        wrapped = wrap_legacy_target(source, torch.nn.Conv2d, LegacyLinear)
        self.assertIsInstance(wrapped, LegacyLinear)
        self.assertIs(wrapped.weight, source.weight)
        self.assertIs(wrapped.bias, source.bias)
        self.assertEqual(set(wrapped.state_dict()), set(source.state_dict()))
        torch.testing.assert_close(wrapped(sample), expected, rtol=0, atol=0)


class SharedRuntimeTests(unittest.TestCase):
    def test_one_manifest_pins_shared_diffusion_stack(self):
        manifest = Path(__file__).parents[1] / "requirements.txt"
        pins = pinned_packages(manifest)
        self.assertEqual(pins["torch"], "2.5.1")
        self.assertEqual(pins["torchvision"], "0.20.1")
        self.assertEqual(pins["diffusers"], "0.32.2")
        self.assertEqual(pins["transformers"], "4.44.2")
        self.assertFalse((manifest.parent / "requirements-teacher.txt").exists())
        self.assertFalse((manifest.parent / "requirements-student.txt").exists())

    def test_all_stages_share_the_active_python(self):
        import sys
        from unittest.mock import patch

        with patch("aqualora_sd21.environment.validate_active_runtime", return_value=Path(sys.executable)):
            teacher, student = ensure_runtimes()
        self.assertEqual(teacher, student)
        self.assertEqual(teacher, Path(sys.executable))


if __name__ == "__main__":
    unittest.main()
