from __future__ import annotations

import json
import tempfile
import unittest

import pandas as pd

from erm_minmaxgap.metrics import compute_and_save_reports


class MetricsReportTest(unittest.TestCase):
    def test_fairness_report_contains_paper_gap_metrics(self):
        emotions = ["anger", "joy", "neutral"]
        df = pd.DataFrame(
            [
                {"y_true": "anger", "y_pred": "anger", "gender": "female", "lang": "en"},
                {"y_true": "joy", "y_pred": "neutral", "gender": "female", "lang": "en"},
                {"y_true": "neutral", "y_pred": "neutral", "gender": "male", "lang": "en"},
                {"y_true": "joy", "y_pred": "joy", "gender": "male", "lang": "en"},
                {"y_true": "anger", "y_pred": "joy", "gender": "female", "lang": "ja"},
                {"y_true": "neutral", "y_pred": "neutral", "gender": "male", "lang": "ja"},
            ]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            compute_and_save_reports(df, emotions, tmpdir, prefix="smoke")
            with open(f"{tmpdir}/smoke_fairness.json") as f:
                fairness = json.load(f)

        self.assertIn("weighted_f1", fairness["overall_by_gender"]["female"])
        self.assertIn("weighted_f1_gap", fairness["overall_gaps"])
        self.assertIn("avg_gap", fairness["overall_gaps"])
        self.assertIn("weighted_f1_gap", fairness["by_lang_gaps"]["en"])
        self.assertIn("avg_gap", fairness["by_lang_gaps"]["en"])


if __name__ == "__main__":
    unittest.main()
