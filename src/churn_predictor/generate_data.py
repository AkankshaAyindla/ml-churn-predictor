"""Synthetic customer-churn dataset generator.

All data produced here is synthetic and generated from a fixed random seed.
No real customer data is used.

Churn rule (documented, deterministic apart from noise):
    churn_score = 0.35 * (monthly_charges / 120)
                + 0.30 * (support_tickets / 10)
                + 0.20 * (1 - tenure_months / 72)
                + 0.15 * (1 - usage_hours_per_week / 40)
    churn = 1 if churn_score + noise > 0.5 else 0
where noise ~ Normal(0, 0.08). The 0.5 threshold keeps the classes roughly
balanced while the noise makes the label non-deterministic, so no model
can achieve a perfect score.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

N_CUSTOMERS_DEFAULT = 1000
RANDOM_STATE_DEFAULT = 42

CONTRACT_TYPES = ["month-to-month", "one-year", "two-year"]
PAYMENT_METHODS = ["credit-card", "bank-transfer", "electronic-check"]
INTERNET_SERVICES = ["fiber", "dsl", "none"]

NUMERIC_COLUMNS = [
    "tenure_months",
    "monthly_charges",
    "support_tickets",
    "usage_hours_per_week",
]
CATEGORICAL_COLUMNS = ["contract_type", "payment_method", "internet_service"]
TARGET_COLUMN = "churn"


def generate_churn_data(
    n_customers: int = N_CUSTOMERS_DEFAULT,
    random_state: int = RANDOM_STATE_DEFAULT,
) -> pd.DataFrame:
    """Generate a synthetic customer-churn DataFrame.

    Args:
        n_customers: Number of synthetic customers to generate.
        random_state: Seed for reproducibility.

    Returns:
        DataFrame with numeric features, categorical features and a
        binary ``churn`` target column.
    """
    rng = np.random.default_rng(random_state)

    tenure = rng.integers(1, 73, size=n_customers).astype(float)
    monthly_charges = np.round(rng.uniform(20.0, 120.0, size=n_customers), 2)
    support_tickets = rng.poisson(lam=2.0, size=n_customers).astype(float)
    usage = np.round(rng.uniform(0.0, 40.0, size=n_customers), 1)

    contract = rng.choice(
        CONTRACT_TYPES, size=n_customers, p=[0.5, 0.3, 0.2]
    )
    payment = rng.choice(
        PAYMENT_METHODS, size=n_customers, p=[0.4, 0.3, 0.3]
    )
    internet = rng.choice(
        INTERNET_SERVICES, size=n_customers, p=[0.5, 0.3, 0.2]
    )

    # Contract type shifts churn risk in a plausible direction.
    contract_effect = np.where(
        contract == "month-to-month", 0.06,
        np.where(contract == "one-year", 0.0, -0.06),
    )

    score = (
        0.35 * (monthly_charges / 120.0)
        + 0.30 * (support_tickets / 10.0)
        + 0.20 * (1.0 - tenure / 72.0)
        + 0.15 * (1.0 - usage / 40.0)
        + contract_effect
    )
    noise = rng.normal(0.0, 0.08, size=n_customers)
    churn = (score + noise > 0.5).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:05d}" for i in range(1, n_customers + 1)],
            "tenure_months": tenure,
            "monthly_charges": monthly_charges,
            "support_tickets": support_tickets,
            "usage_hours_per_week": usage,
            "contract_type": contract,
            "payment_method": payment,
            "internet_service": internet,
            "churn": churn,
        }
    )
    return df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate synthetic churn data.")
    parser.add_argument("--n", type=int, default=N_CUSTOMERS_DEFAULT)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE_DEFAULT)
    parser.add_argument("--out", default="data/churn_synthetic.csv")
    args = parser.parse_args()

    data = generate_churn_data(n_customers=args.n, random_state=args.seed)
    data.to_csv(args.out, index=False)
    print(f"Wrote {len(data)} rows to {args.out}")
    print(f"Churn rate: {data['churn'].mean():.3f}")
