"""Verification tests for the Student Performance Prediction System."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.data_pipeline import ALL_FEATURES, generate_student_dataset
from src.predictor import StudentPerformancePredictor
from src.train_models import train_all_models


class TestStudentPerformancePipeline(unittest.TestCase):
    """End-to-end verification of data generation, model training, and inference."""

    def test_end_to_end_training_and_prediction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            df = generate_student_dataset(
                n_samples=300,
                seed=7,
                save_path=root / "data" / "student_performance.csv",
            )
            self.assertEqual(len(df), 300)
            for col in ALL_FEATURES + ["final_score", "grade", "pass_status"]:
                self.assertIn(col, df.columns)

            report = train_all_models(root)
            self.assertIn("Linear Regression", report["metrics"])
            self.assertIn("Random Forest", report["metrics"])
            self.assertIn("Gradient Boosting", report["metrics"])
            self.assertIn("Deep Neural Network", report["metrics"])
            self.assertGreater(report["metrics"][report["best_model"]]["r2"], 0.75)

            predictor = StudentPerformancePredictor(root / "models")
            sample = df[ALL_FEATURES].iloc[0].to_dict()
            preds = predictor.predict_all_models(sample)
            self.assertEqual(set(preds.keys()), set(predictor.available_models()))
            for score in preds.values():
                self.assertGreaterEqual(score, 0.0)
                self.assertLessEqual(score, 100.0)

            batch_preds = predictor.predict_dataframe(df[ALL_FEATURES].head(10), report["best_model"])
            self.assertEqual(len(batch_preds), 10)


if __name__ == "__main__":
    unittest.main()
