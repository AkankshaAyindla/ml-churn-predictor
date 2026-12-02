"""Tests for the CLI (train + predict)."""

import json
import subprocess
import sys
from pathlib import Path

import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAIN = PROJECT_ROOT / "main.py"


def run_cli(*args: str):
    return subprocess.run(
        [sys.executable, str(MAIN), *args],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_train_cli_creates_model_and_plots(tmp_path):
    # Train on a small sample to keep the test fast; artefacts go to the
    # project folders by design, then we only assert they exist.
    result = run_cli("train", "--n", "300", "--seed", "42")
    assert result.returncode == 0, result.stderr
    assert "Best model" in result.stdout
    assert (PROJECT_ROOT / "models" / "churn_model.joblib").exists()
    assert (PROJECT_ROOT / "docs" / "confusion_matrix.svg").exists()
    assert (PROJECT_ROOT / "docs" / "model_comparison.svg").exists()
    assert (PROJECT_ROOT / "docs" / "architecture.svg").exists()
    assert (PROJECT_ROOT / "data" / "churn_synthetic.csv").exists()


def test_predict_cli_returns_valid_json():
    result = run_cli(
        "predict",
        "--tenure", "6", "--charges", "105.0", "--tickets", "6", "--usage", "5.0",
        "--contract", "month-to-month", "--payment", "electronic-check",
        "--internet", "fiber",
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["churn_prediction"] in (0, 1)
    assert 0.0 <= payload["churn_probability"] <= 1.0
    assert payload["label"] in ("churn", "stay")
