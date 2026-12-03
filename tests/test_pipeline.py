"""Unit tests for the customer churn predictive modeling pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import joblib
import pandas as pd

from src.train_and_evaluate import add_engineered_features, train_and_evaluate


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "customer_churn_raw.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "best_churn_model.joblib"
METRICS_PATH = PROJECT_ROOT / "reports" / "model_metrics.json"
PREDS_PATH = PROJECT_ROOT / "data" / "processed" / "test_predictions.csv"


class TestChurnModelingPipeline(unittest.TestCase):
    """Verify training outputs, saved model inference, and metric thresholds."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.summary = train_and_evaluate(
            raw_csv=RAW_CSV,
            model_out_path=MODEL_PATH,
            metrics_out_path=METRICS_PATH,
            predictions_out_path=PREDS_PATH,
        )

    def test_best_model_performance_threshold(self) -> None:
        best_name = self.summary["best_model"]
        best_metrics = self.summary["models"][best_name]
        self.assertGreaterEqual(best_metrics["test_roc_auc"], 0.78)
        self.assertGreaterEqual(best_metrics["test_accuracy"], 0.72)

    def test_saved_model_inference(self) -> None:
        model = joblib.load(MODEL_PATH)
        raw_df = pd.read_csv(RAW_CSV).head(10)
        feat_df = add_engineered_features(raw_df)
        probs = model.predict_proba(feat_df)[:, 1]
        self.assertEqual(len(probs), 10)
        self.assertTrue(((probs >= 0.0) & (probs <= 1.0)).all())

    def test_predictions_file_integrity(self) -> None:
        pred_df = pd.read_csv(PREDS_PATH)
        self.assertEqual(pred_df.isna().sum().sum(), 0)
        self.assertTrue(set(pred_df["predicted_churn"]).issubset({0, 1}))
        self.assertEqual(len(pred_df), self.summary["dataset"]["test_rows"])


if __name__ == "__main__":
    unittest.main()
