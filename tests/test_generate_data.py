"""Tests for the synthetic churn dataset generator."""

import numpy as np
import pandas as pd

from churn_predictor.generate_data import (
    CATEGORICAL_COLUMNS,
    NUMERIC_COLUMNS,
    TARGET_COLUMN,
    generate_churn_data,
)


def test_generator_shape_and_columns():
    df = generate_churn_data(n_customers=1000, random_state=42)
    assert len(df) == 1000
    expected = {"customer_id"} | set(NUMERIC_COLUMNS) | set(CATEGORICAL_COLUMNS) | {TARGET_COLUMN}
    assert set(df.columns) == expected


def test_generator_is_reproducible():
    a = generate_churn_data(n_customers=200, random_state=7)
    b = generate_churn_data(n_customers=200, random_state=7)
    pd.testing.assert_frame_equal(a, b)


def test_generator_target_is_binary_and_both_classes_present():
    df = generate_churn_data(n_customers=1000, random_state=42)
    assert set(df[TARGET_COLUMN].unique()) <= {0, 1}
    assert df[TARGET_COLUMN].mean() > 0.1  # not degenerate
    assert df[TARGET_COLUMN].mean() < 0.9


def test_generator_numeric_ranges():
    df = generate_churn_data(n_customers=1000, random_state=42)
    assert df["tenure_months"].between(1, 72).all()
    assert df["monthly_charges"].between(20, 120).all()
    assert (df["support_tickets"] >= 0).all()
    assert df["usage_hours_per_week"].between(0, 40).all()


def test_churn_rule_direction():
    """Higher charges / more tickets should raise the churn rate."""
    df = generate_churn_data(n_customers=5000, random_state=1)
    high_charge = df[df["monthly_charges"] > 90]["churn"].mean()
    low_charge = df[df["monthly_charges"] < 40]["churn"].mean()
    assert high_charge > low_charge
    high_tickets = df[df["support_tickets"] >= 4]["churn"].mean()
    low_tickets = df[df["support_tickets"] == 0]["churn"].mean()
    assert high_tickets > low_tickets
