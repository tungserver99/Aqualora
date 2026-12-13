import unittest
import csv
import json
import tempfile
from pathlib import Path

from aqualora_sd21.audit import load_and_validate_prompts
from aqualora_sd21.aggregate import assemble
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


if __name__ == "__main__":
    unittest.main()
