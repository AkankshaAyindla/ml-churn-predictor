"""Feature pipeline, model training and evaluation for churn prediction.

Two models are compared on the same sklearn ``Pipeline``:
* Logistic Regression (linear baseline, scaled numeric features)
* Random Forest (non-linear, 200 trees)

Numeric features are standardised; categorical features are one-hot
encoded (unknown categories ignored at predict time).
"""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .etl import clean_data, split_features_target
from .generate_data import (
    CATEGORICAL_COLUMNS,
    NUMERIC_COLUMNS,
    TARGET_COLUMN,
)

RANDOM_STATE = 42
TEST_SIZE = 0.2

METRIC_NAMES = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def build_preprocessor() -> ColumnTransformer:
    """Build the feature preprocessing step (scaling + one-hot)."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLUMNS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLUMNS,
            ),
        ]
    )


def build_models() -> dict[str, Pipeline]:
    """Return the candidate models as full sklearn Pipelines."""
    preprocessor = build_preprocessor()
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocess", preprocessor),
                (
                    "model",
                    LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocess", build_preprocessor()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
                    ),
                ),
            ]
        ),
    }


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute classification metrics for a fitted model on test data."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }


def train_and_evaluate(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[dict[str, Pipeline], dict[str, dict], dict]:
    """Clean data, split, train both models and evaluate them.

    Returns:
        (models, results, split) where ``results`` maps model name to a
        metrics dict, and ``split`` holds X_train/X_test/y_train/y_test.
    """
    cleaned = clean_data(df)
    X, y = split_features_target(cleaned)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    models = build_models()
    results: dict[str, dict] = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        results[name] = evaluate_model(model, X_test, y_test)

    split = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }
    return models, results, split


def best_model_name(results: dict[str, dict]) -> str:
    """Pick the best model by F1 score (ties broken by ROC-AUC)."""
    return max(results, key=lambda name: (results[name]["f1"], results[name]["roc_auc"]))


def save_model(model: Pipeline, path: str | Path) -> Path:
    """Persist a fitted pipeline with joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_model(path: str | Path) -> Pipeline:
    """Load a fitted pipeline saved with :func:`save_model`."""
    return joblib.load(path)


def plot_confusion_matrix(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    out_path: str | Path,
    title: str = "Confusion Matrix — Random Forest",
) -> Path:
    """Save a confusion-matrix heatmap PNG."""
    cm = confusion_matrix(y_test, model.predict(X_test))
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Stayed (0)", "Churned (1)"])
    ax.set_yticklabels(["Stayed (0)", "Churned (1)"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=14)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_model_comparison(
    results: dict[str, dict],
    models: dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    out_path: str | Path,
) -> Path:
    """Save a two-panel chart: metric comparison bars + ROC curves."""
    labels = ["Logistic Regression", "Random Forest"]
    keys = ["logistic_regression", "random_forest"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Panel 1: grouped metric bars.
    x = np.arange(len(METRIC_NAMES))
    width = 0.35
    for offset, key, label in zip((-width / 2, width / 2), keys, labels):
        values = [results[key][m] for m in METRIC_NAMES]
        axes[0].bar(x + offset, values, width, label=label)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"])
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Model Comparison — Test Metrics")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    # Panel 2: ROC curves.
    for key, label in zip(keys, labels):
        y_proba = models[key].predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = results[key]["roc_auc"]
        axes[1].plot(fpr, tpr, label=f"{label} (AUC = {auc:.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", label="Chance")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title("ROC Curves")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
