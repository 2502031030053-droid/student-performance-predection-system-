"""Train Scikit-learn ML models and TensorFlow/Keras Deep Learning model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline

from src.data_pipeline import (
    ALL_FEATURES,
    build_preprocessor,
    load_or_create_dataset,
    prepare_train_test,
    score_to_grade,
)

try:
    import tensorflow as tf
    from tensorflow import keras

    HAS_TENSORFLOW = True
except ImportError:
    tf = None
    keras = None
    HAS_TENSORFLOW = False


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute regression and derived grade/pass-fail metrics."""
    clipped = np.clip(y_pred, 0.0, 100.0)
    mae = float(mean_absolute_error(y_true, clipped))
    rmse = float(np.sqrt(mean_squared_error(y_true, clipped)))
    r2 = float(r2_score(y_true, clipped))

    true_grades = [score_to_grade(float(v)) for v in y_true]
    pred_grades = [score_to_grade(float(v)) for v in clipped]
    grade_acc = float(accuracy_score(true_grades, pred_grades))

    true_pass = [1 if v >= 50.0 else 0 for v in y_true]
    pred_pass = [1 if v >= 50.0 else 0 for v in clipped]
    pass_acc = float(accuracy_score(true_pass, pred_pass))

    return {
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "r2": round(r2, 4),
        "grade_accuracy": round(grade_acc * 100.0, 2),
        "pass_fail_accuracy": round(pass_acc * 100.0, 2),
    }


def _train_keras_nn(
    X_train_proc: np.ndarray,
    y_train: pd.Series,
    X_test_proc: np.ndarray,
    epochs: int = 80,
) -> tuple[Any, np.ndarray, Dict[str, list[float]], str]:
    """Train a TensorFlow/Keras MLP regressor."""
    tf.keras.utils.set_random_seed(42)
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(X_train_proc.shape[1],)),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dropout(0.15),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(1),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.003),
        loss="mse",
        metrics=["mae"],
    )
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
    )
    history = model.fit(
        X_train_proc,
        y_train.to_numpy(),
        validation_split=0.15,
        epochs=epochs,
        batch_size=32,
        callbacks=[early_stop],
        verbose=0,
    )
    preds = model.predict(X_test_proc, verbose=0).flatten()
    hist_dict = {
        "loss": [round(float(x), 4) for x in history.history.get("loss", [])],
        "val_loss": [round(float(x), 4) for x in history.history.get("val_loss", [])],
    }
    return model, preds, hist_dict, "TensorFlow / Keras"


def _train_sklearn_nn(
    X_train_proc: np.ndarray,
    y_train: pd.Series,
    X_test_proc: np.ndarray,
) -> tuple[Any, np.ndarray, Dict[str, list[float]], str]:
    """Fallback neural network using Scikit-learn MLPRegressor."""
    model = MLPRegressor(
        hidden_layer_sizes=(64, 32, 16),
        activation="relu",
        solver="adam",
        learning_rate_init=0.003,
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=42,
    )
    model.fit(X_train_proc, y_train.to_numpy())
    preds = model.predict(X_test_proc)
    hist_dict = {
        "loss": [round(float(x), 4) for x in getattr(model, "loss_curve_", [])],
        "val_loss": [],
    }
    return model, preds, hist_dict, "Scikit-learn MLPRegressor (TensorFlow fallback)"


def train_all_models(base_dir: Path) -> Dict[str, Any]:
    """Train all ML & DL models, save artifacts, and return evaluation summary."""
    data_path = base_dir / "data" / "student_performance.csv"
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    df = load_or_create_dataset(data_path)
    X_train, X_test, y_train, y_test = prepare_train_test(df)

    sklearn_specs = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_split=4,
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=180,
            learning_rate=0.06,
            max_depth=4,
            random_state=42,
        ),
    }

    metrics_summary: Dict[str, Dict[str, Any]] = {}
    test_predictions: Dict[str, list[float]] = {
        "actual": [round(float(v), 2) for v in y_test.tolist()]
    }
    feature_importance: list[dict[str, Any]] = []

    for name, estimator in sklearn_specs.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        preds = np.clip(pipe.predict(X_test), 0.0, 100.0)
        metrics_summary[name] = {
            **evaluate_predictions(y_test, preds),
            "backend": "Scikit-learn",
        }
        test_predictions[name] = [round(float(v), 2) for v in preds.tolist()]

        slug = name.lower().replace(" ", "_")
        joblib.dump(pipe, models_dir / f"{slug}.joblib")

        if name == "Gradient Boosting":
            preproc = pipe.named_steps["preprocessor"]
            reg = pipe.named_steps["regressor"]
            feat_names = preproc.get_feature_names_out()
            importances = reg.feature_importances_
            feature_importance = sorted(
                [
                    {
                        "feature": fn.replace("num__", "").replace("cat__", ""),
                        "importance": round(float(imp), 4),
                    }
                    for fn, imp in zip(feat_names, importances)
                ],
                key=lambda x: x["importance"],
                reverse=True,
            )

    # Fit shared preprocessor for the Deep Learning Neural Network
    nn_preprocessor = build_preprocessor()
    X_train_proc = nn_preprocessor.fit_transform(X_train)
    X_test_proc = nn_preprocessor.transform(X_test)
    joblib.dump(nn_preprocessor, models_dir / "nn_preprocessor.joblib")

    if HAS_TENSORFLOW:
        nn_model, nn_preds, nn_history, nn_backend = _train_keras_nn(
            X_train_proc, y_train, X_test_proc
        )
        nn_model.save(models_dir / "neural_network.keras")
        nn_artifact_type = "keras"
    else:
        nn_model, nn_preds, nn_history, nn_backend = _train_sklearn_nn(
            X_train_proc, y_train, X_test_proc
        )
        joblib.dump(nn_model, models_dir / "neural_network.joblib")
        nn_artifact_type = "joblib"

    nn_preds_clipped = np.clip(nn_preds, 0.0, 100.0)
    metrics_summary["Deep Neural Network"] = {
        **evaluate_predictions(y_test, nn_preds_clipped),
        "backend": nn_backend,
    }
    test_predictions["Deep Neural Network"] = [
        round(float(v), 2) for v in nn_preds_clipped.tolist()
    ]

    best_model = max(metrics_summary.items(), key=lambda item: item[1]["r2"])[0]

    report = {
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "features": ALL_FEATURES,
        "best_model": best_model,
        "nn_artifact_type": nn_artifact_type,
        "metrics": metrics_summary,
        "feature_importance": feature_importance,
        "nn_history": nn_history,
        "test_predictions": test_predictions,
    }

    with open(models_dir / "training_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    summary = train_all_models(project_root)
    print(f"Trained {len(summary['metrics'])} models on {summary['dataset_rows']} records.")
    print(f"Best model by R2: {summary['best_model']}")
    for model_name, vals in summary["metrics"].items():
        print(
            f"  - {model_name} [{vals['backend']}]: "
            f"MAE={vals['mae']}, RMSE={vals['rmse']}, R2={vals['r2']}, "
            f"PassAcc={vals['pass_fail_accuracy']}%"
        )
