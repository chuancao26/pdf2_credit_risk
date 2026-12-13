"""Métricas binarias con decisiones válidas y abstenciones."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from credit_xai.evaluation.detection import binary_metrics


class DetectionMetricsTest(unittest.TestCase):
    def test_metrics_include_abstentions_and_correct_positive_orientation(self):
        m = binary_metrics([(True, True), (True, False), (True, None), (False, False), (False, True), (False, None)])
        self.assertEqual([m[k] for k in ("tp", "tn", "fp", "fn", "abstain_positive", "abstain_negative")], [1]*6)
        self.assertAlmostEqual(m["error_recall_all_cases"], 1/3)
        self.assertAlmostEqual(m["strict_accuracy"], 2/6)
        self.assertAlmostEqual(m["decision_coverage"], 4/6)
        self.assertEqual(m["precision_decided"], 0.5)
        self.assertIsNone(binary_metrics([])["strict_accuracy"])


if __name__ == "__main__":
    unittest.main()
