import sys
import unittest
from pathlib import Path
from time import time

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from session_report import build_session_report


class SessionReportTests(unittest.TestCase):
    def test_confidence_summary_excludes_rule_based_samples(self) -> None:
        records = [
            {
                "timestamp": time(),
                "load_name": "Low",
                "confidence": 80.0,
                "prediction_mode": "Trained model",
            },
            {
                "timestamp": time() + 1.0,
                "load_name": "Medium",
                "confidence": None,
                "prediction_mode": "Rule-based fallback",
            },
        ]

        metrics, report = build_session_report(records, "test")

        self.assertEqual(metrics["confidence_sample_count"], 1)
        self.assertEqual(metrics["mean_confidence"], 80.0)
        self.assertIn("not calibrated", report)

    def test_confidence_is_unavailable_without_model_scores(self) -> None:
        metrics, report = build_session_report(
            [{"timestamp": time(), "load_name": "Low", "confidence": None}],
            "test",
        )

        self.assertEqual(metrics["confidence_sample_count"], 0)
        self.assertIsNone(metrics["mean_confidence"])
        self.assertIn("Not available", report)


if __name__ == "__main__":
    unittest.main()
