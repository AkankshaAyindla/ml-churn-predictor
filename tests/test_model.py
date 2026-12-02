"""Tests for ETL, the feature pipeline, training and evaluation."""

import numpy as np
import pandas as pd
import pytest

from churn_predictor.etl import clean_data, split_features_target
from churn_predictor.generate_data import generate_churn_data
from churn_predictor.model import (
    best_model_name,
    build_models,
    evaluate_model,
    train_and_evaluate,
)


@pytest.fixture(scope="module")
def raw_df():
    return generate_churn_data(n_customers=500, random_state=42)


def test_clean_data_removes_id_and_missing(raw_df):
    dirty = raw_df.copy()
    dirty.loc[0, "monthly_charges"] = np.nan
    dirty.loc[1, "contract_type"] = None
    cleaned = clean_data(dirty)
    assert "customer_id" not in cleaned.columns
    assert cleaned.isna().sum().sum() == 0


def test_clean_data_clips_out_of_range(raw_df):
    dirty = raw_df.copy()
    dirty.loc[0, "tenure_months"] = 999
    cleaned = clean_data(dirty)
    assert cleaned["tenure_months"].max() <= 72


def test_split_features_target(raw_df):
    X, y = split_features_target(clean_data(raw_df))
    assert "churn" not in X.columns
    assert len(X) == len(y) == 500


def test_pipeline_fits_and_predicts(raw_df):
    X, y = split_features_target(clean_data(raw_df))
    for name, model in build_models().items():
        model.fit(X, y)
        preds = model.predict(X)
        assert set(np.unique(preds)) <= {0, 1}
        proba = model.predict_proba(X)
        assert proba.shape == (len(X), 2)


def test_metrics_in_valid_range(raw_df):
    _, results, _ = train_and_evaluate(raw_df)
    assert set(results) == {"logistic_regression", "random_forest"}
    for metrics in results.values():
        for value in metrics.values():
            assert 0.0 <= value <= 1.0


def test_models_beat_chance(raw_df):
    _, results, _ = train_and_evaluate(raw_df)
    for metrics in results.values():
        assert metrics["roc_auc"] > 0.6
        assert metrics["accuracy"] > 0.6


def test_best_model_name_is_valid(raw_df):
    _, results, _ = train_and_evaluate(raw_df)
    assert best_model_name(results) in results
