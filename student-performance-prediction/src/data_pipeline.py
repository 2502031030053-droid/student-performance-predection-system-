"""Data generation, preprocessing, and feature engineering using Pandas and NumPy."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "study_hours_per_week",
    "attendance_rate",
    "previous_score",
    "assignments_completed",
    "sleep_hours",
    "tutoring_sessions",
    "practice_tests_taken",
]

CATEGORICAL_FEATURES = [
    "gender",
    "parental_education",
    "internet_access",
    "extracurricular",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "final_score"

EDU_BONUS = {
    "High School": 0.0,
    "Associate": 1.8,
    "Bachelor": 3.2,
    "Master": 4.8,
}


def score_to_grade(score: float) -> str:
    """Map numeric score (0-100) to letter grade."""
    if score >= 90:
        return "A+"
    if score >= 80:
        return "A"
    if score >= 70:
        return "B"
    if score >= 60:
        return "C"
    if score >= 50:
        return "D"
    return "F"


def score_to_risk(score: float) -> str:
    """Classify academic risk based on predicted final score."""
    if score < 50:
        return "High Risk"
    if score < 68:
        return "Moderate Risk"
    return "Low Risk"


def generate_student_dataset(
    n_samples: int = 1500,
    seed: int = 42,
    save_path: Path | None = None,
) -> pd.DataFrame:
    """Generate a realistic synthetic student performance dataset."""
    rng = np.random.default_rng(seed)

    gender = rng.choice(["Male", "Female"], size=n_samples, p=[0.49, 0.51])
    parental_education = rng.choice(
        ["High School", "Associate", "Bachelor", "Master"],
        size=n_samples,
        p=[0.28, 0.24, 0.32, 0.16],
    )
    internet_access = rng.choice(["Yes", "No"], size=n_samples, p=[0.84, 0.16])
    extracurricular = rng.choice(["Yes", "No"], size=n_samples, p=[0.55, 0.45])

    study_hours = np.clip(rng.normal(16.0, 6.5, size=n_samples), 1.0, 40.0).round(1)
    attendance = np.clip(rng.normal(82.0, 11.5, size=n_samples), 45.0, 100.0).round(1)
    previous_score = np.clip(rng.normal(69.0, 14.0, size=n_samples), 30.0, 99.0).round(1)
    assignments = np.clip(
        0.55 * attendance + rng.normal(32.0, 12.0, size=n_samples), 20.0, 100.0
    ).round(1)
    sleep_hours = np.clip(rng.normal(7.1, 1.1, size=n_samples), 4.0, 9.8).round(1)
    tutoring = np.clip(rng.poisson(1.8, size=n_samples), 0, 8)
    practice_tests = np.clip(rng.poisson(3.8, size=n_samples), 0, 10)

    edu_effect = np.array([EDU_BONUS[e] for e in parental_education])
    internet_effect = np.where(internet_access == "Yes", 2.4, -1.5)
    extra_effect = np.where(extracurricular == "Yes", 1.4, 0.0)
    sleep_penalty = -1.6 * np.abs(sleep_hours - 7.5)

    raw_score = (
        10.5
        + 0.42 * previous_score
        + 0.65 * study_hours
        + 0.18 * attendance
        + 0.16 * assignments
        + 1.05 * tutoring
        + 0.85 * practice_tests
        + edu_effect
        + internet_effect
        + extra_effect
        + sleep_penalty
        + rng.normal(0.0, 3.6, size=n_samples)
    )
    final_score = np.clip(raw_score, 15.0, 100.0).round(1)

    df = pd.DataFrame(
        {
            "student_id": [f"STU-{1001 + i}" for i in range(n_samples)],
            "gender": gender,
            "parental_education": parental_education,
            "internet_access": internet_access,
            "extracurricular": extracurricular,
            "study_hours_per_week": study_hours,
            "attendance_rate": attendance,
            "previous_score": previous_score,
            "assignments_completed": assignments,
            "sleep_hours": sleep_hours,
            "tutoring_sessions": tutoring,
            "practice_tests_taken": practice_tests,
            "final_score": final_score,
        }
    )
    df["grade"] = df["final_score"].apply(score_to_grade)
    df["pass_status"] = np.where(df["final_score"] >= 50.0, "Pass", "Fail")

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)

    return df


def load_or_create_dataset(data_path: Path) -> pd.DataFrame:
    """Load existing dataset or generate a fresh one if missing."""
    if data_path.exists():
        df = pd.read_csv(data_path)
        return clean_dataset(df)
    return generate_student_dataset(save_path=data_path)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values and enforce expected types."""
    cleaned = df.copy()
    for col in NUMERIC_FEATURES:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    for col in CATEGORICAL_FEATURES:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].fillna(cleaned[col].mode().iloc[0]).astype(str)

    if TARGET_COLUMN in cleaned.columns:
        cleaned[TARGET_COLUMN] = pd.to_numeric(cleaned[TARGET_COLUMN], errors="coerce")
        cleaned = cleaned.dropna(subset=[TARGET_COLUMN])
        cleaned["grade"] = cleaned[TARGET_COLUMN].apply(score_to_grade)
        cleaned["pass_status"] = np.where(cleaned[TARGET_COLUMN] >= 50.0, "Pass", "Fail")

    return cleaned


def build_preprocessor() -> ColumnTransformer:
    """Create Scikit-learn preprocessing ColumnTransformer for numeric & categorical data."""
    numeric_transformer = Pipeline(steps=[("scaler", StandardScaler())])
    categorical_transformer = Pipeline(
        steps=[("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def prepare_train_test(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features and target into training and test sets."""
    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COLUMN].copy()
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
