"""Synthetic-but-realistic telco churn dataset.

Generates a labeled dataset whose churn signal is driven by plausible
relationships (contract type, tenure, support calls, charges, ...), so the
modeling task is learnable but noisy — like real data, and fully reproducible
without downloading anything.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NUMERIC_FEATURES = ["tenure_months", "monthly_charges", "total_charges", "num_support_calls"]
CATEGORICAL_FEATURES = [
    "contract",
    "payment_method",
    "internet_service",
    "tech_support",
    "senior_citizen",
]
TARGET = "churned"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_churn_data(n: int = 8000, seed: int = 42) -> pd.DataFrame:
    """Return a DataFrame of `n` customers with a `churned` label."""
    rng = np.random.default_rng(seed)

    tenure = rng.integers(0, 73, size=n)
    monthly = np.round(rng.uniform(20, 120, size=n), 2)
    total = np.round(tenure * monthly * rng.uniform(0.9, 1.1, size=n), 2)
    support_calls = rng.poisson(1.5, size=n).clip(0, 10)

    contract = rng.choice(
        ["month-to-month", "one-year", "two-year"], size=n, p=[0.55, 0.25, 0.20]
    )
    payment = rng.choice(
        ["electronic-check", "mailed-check", "bank-transfer", "credit-card"],
        size=n,
        p=[0.35, 0.20, 0.22, 0.23],
    )
    internet = rng.choice(["fiber", "dsl", "none"], size=n, p=[0.45, 0.35, 0.20])
    tech_support = rng.choice(["yes", "no"], size=n, p=[0.4, 0.6])
    senior = rng.choice([0, 1], size=n, p=[0.84, 0.16])

    # Linear predictor for the log-odds of churn.
    logit = (
        -1.0
        + 1.4 * (contract == "month-to-month")
        - 0.9 * (contract == "two-year")
        + 0.8 * (payment == "electronic-check")
        + 0.6 * (internet == "fiber")
        - 0.5 * (tech_support == "yes")
        + 0.25 * support_calls
        + 0.012 * (monthly - 70)
        - 0.035 * tenure
        + 0.4 * senior
    )
    # Add irreducible noise so no model can hit AUC = 1.0.
    logit = logit + rng.normal(0, 0.6, size=n)
    churned = (rng.uniform(size=n) < _sigmoid(logit)).astype(int)

    return pd.DataFrame(
        {
            "tenure_months": tenure,
            "monthly_charges": monthly,
            "total_charges": total,
            "num_support_calls": support_calls,
            "contract": contract,
            "payment_method": payment,
            "internet_service": internet,
            "tech_support": tech_support,
            "senior_citizen": senior,
            "churned": churned,
        }
    )


if __name__ == "__main__":
    df = generate_churn_data()
    print(df.head())
    print(f"\nRows: {len(df):,}  |  churn rate: {df['churned'].mean():.1%}")
