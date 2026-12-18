"""Inference utilities for single-student and batch predictions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from src.data_pipeline import ALL_FEATURES, score_to_grade, score_to_risk

try:
    from tensorflow import keras

    HAS_TENSORFLOW = True
except ImportError:
    keras = None
    HAS_TENSORFLOW = False

MODEL_FILES = {
    "Linear Regression": "linear_regression.joblib",
    "Random Forest": "random_forest.joblib",
    "Gradient Boosting": "gradient_boosting.joblib",
}


class StudentPerformancePredictor:
    """Loads saved ML/DL artifacts and produces predictions and recommendations."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir
        self.report = self._load_report()
        self.models: Dict[str, Any] = {}
        for name, filename in MODEL_FILES.items():
            path = models_dir / filename
            if path.exists():
                self.models[name] = joblib.load(path)

        self.nn_preprocessor = None
        self.nn_model = None
        preproc_path = models_dir / "nn_preprocessor.joblib"
        if preproc_path.exists():
            self.nn_preprocessor = joblib.load(preproc_path)

        keras_path = models_dir / "neural_network.keras"
        joblib_nn_path = models_dir / "neural_network.joblib"
        if HAS_TENSORFLOW and keras_path.exists():
            self.nn_model = keras.models.load_model(keras_path)
            self.nn_is_keras = True
        elif joblib_nn_path.exists():
            self.nn_model = joblib.load(joblib_nn_path)
            self.nn_is_keras = False
        else:
            self.nn_is_keras = False

    def _load_report(self) -> Dict[str, Any]:
        report_path = self.models_dir / "training_report.json"
        if not report_path.exists():
            return {}
        with open(report_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def available_models(self) -> List[str]:
        """Return list of loaded model names."""
        names = list(self.models.keys())
        if self.nn_model is not None and self.nn_preprocessor is not None:
            names.append("Deep Neural Network")
        return names

    def predict_dataframe(self, df: pd.DataFrame, model_name: str) -> np.ndarray:
        """Predict final_score for a DataFrame of student records."""
        features = df[ALL_FEATURES].copy()
        if model_name == "Deep Neural Network":
            if self.nn_model is None or self.nn_preprocessor is None:
                raise ValueError("Deep Neural Network model is not available.")
            transformed = self.nn_preprocessor.transform(features)
            if self.nn_is_keras:
                preds = self.nn_model.predict(transformed, verbose=0).flatten()
            else:
                preds = self.nn_model.predict(transformed)
        else:
            if model_name not in self.models:
                raise ValueError(f"Unknown model: {model_name}")
            preds = self.models[model_name].predict(features)

        return np.clip(np.asarray(preds, dtype=float), 0.0, 100.0).round(2)

    def predict_all_models(self, student_record: Dict[str, Any]) -> Dict[str, float]:
        """Run every available model for one student record."""
        df = pd.DataFrame([student_record])
        results: Dict[str, float] = {}
        for name in self.available_models():
            results[name] = float(self.predict_dataframe(df, name)[0])
        return results

    @staticmethod
    def generate_recommendations(student_record: Dict[str, Any], predicted_score: float) -> List[str]:
        """Return actionable study recommendations tailored to the student inputs."""
        tips: List[str] = []
        if student_record["study_hours_per_week"] < 12:
            tips.append("Increase weekly study hours toward 14-18 hrs/week with structured blocks.")
        if student_record["attendance_rate"] < 75:
            tips.append("Improve class attendance above 85% to close core concept gaps.")
        if student_record["assignments_completed"] < 75:
            tips.append("Prioritize completing pending coursework and weekly assignments (>85%).")
        if student_record["sleep_hours"] < 6.5 or student_record["sleep_hours"] > 9.0:
            tips.append("Aim for a consistent 7-8 hours of sleep to boost retention and focus.")
        if student_record["practice_tests_taken"] < 3:
            tips.append("Take at least 3-5 timed practice tests before major exams.")
        if student_record["tutoring_sessions"] == 0 and predicted_score < 65:
            tips.append("Schedule 1-2 tutoring or peer-study sessions per month for weak topics.")
        if not tips:
            tips.append("Strong academic habits detected; maintain current study and rest routine.")
        return tips

    @staticmethod
    def summarize_prediction(score: float) -> Dict[str, str]:
        """Return grade, pass status, and academic risk category."""
        return {
            "grade": score_to_grade(score),
            "pass_status": "Pass" if score >= 50.0 else "Fail",
            "risk_level": score_to_risk(score),
        }
