"""ETL / cleaning for the synthetic churn dataset.

Cleaning steps (all deterministic, no rows dropped silently):
1. Coerce numeric columns to numeric; clip to plausible ranges.
2. Fill missing numeric values with the column median.
3. Fill missing categorical values with the mode ("unknown" if all missing).
4. Normalise categorical strings (strip, lowercase, hyphens).
5. Drop the ``customer_id`` identifier — it carries no signal.
"""

from __future__ import annotations

import pandas as pd

from .generate_data import (
    CATEGORICAL_COLUMNS,
    NUMERIC_COLUMNS,
    TARGET_COLUMN,
)

NUMERIC_RANGES: dict[str, tuple[float, float]] = {
    "tenure_months": (0, 72),
    "monthly_charges": (0, 200),
    "support_tickets": (0, 20),
    "usage_hours_per_week": (0, 60),
}


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of a raw churn DataFrame.

    Args:
        df: Raw DataFrame, as produced by :func:`generate_churn_data`
            (or an equivalent CSV with the same columns).

    Returns:
        Cleaned DataFrame with no missing values in feature columns
        and no ``customer_id`` column.
    """
    cleaned = df.copy()

    for col in NUMERIC_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        lo, hi = NUMERIC_RANGES[col]
        cleaned[col] = cleaned[col].clip(lower=lo, upper=hi)
        cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    for col in CATEGORICAL_COLUMNS:
        cleaned[col] = (
            cleaned[col].astype(str).str.strip().str.lower().str.replace(" ", "-")
        )
        cleaned[col] = cleaned[col].replace({"nan": None, "none": None})
        mode = cleaned[col].mode(dropna=True)
        fill = mode.iloc[0] if not mode.empty else "unknown"
        cleaned[col] = cleaned[col].fillna(fill)

    if TARGET_COLUMN in cleaned.columns:
        cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)

    cleaned = cleaned.drop(columns=["customer_id"], errors="ignore")
    return cleaned


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a cleaned DataFrame into features (X) and target (y)."""
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    return X, y
