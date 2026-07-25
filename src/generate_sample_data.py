"""
generate_sample_data.py
------------------------
Generates a synthetic, realistic telecom/SaaS customer dataset for the
CloudData-Pulse churn-prediction pipeline.

Usage:
    python src/generate_sample_data.py --n_customers 10000 --seed 42
"""

import argparse
import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

try:
    from logging_config import get_logger
except ImportError:  # pragma: no cover - allows running as a standalone script
    import sys
    sys.path.append(os.path.dirname(__file__))
    from logging_config import get_logger

logger = get_logger(__name__)

RAW_DATA_DIR = os.path.join("data", "raw")


def generate_customers(n_customers: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # Anchor signup_date generation to a single reference point, truncated to
    # day precision. Previously this called datetime.now() fresh inside the
    # per-row list comprehension below - since that's real wall-clock time
    # (not seeded), two calls made milliseconds apart (e.g. in a
    # reproducibility test) produced different signup_date values even with
    # an identical seed. Computing it once, and dropping time-of-day, makes
    # output reproducible for repeated calls within the same day.
    reference_now = datetime.combine(datetime.now().date(), datetime.min.time())

    customer_ids = [f"CUST-{i:06d}" for i in range(1, n_customers + 1)]

    genders = rng.choice(["Male", "Female", "Other"], size=n_customers, p=[0.48, 0.48, 0.04])
    senior_citizen = rng.choice([0, 1], size=n_customers, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], size=n_customers, p=[0.52, 0.48])
    dependents = rng.choice(["Yes", "No"], size=n_customers, p=[0.30, 0.70])

    tenure_months = rng.integers(0, 73, size=n_customers)

    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_customers,
        p=[0.55, 0.24, 0.21],
    )

    payment_method = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        size=n_customers,
        p=[0.34, 0.19, 0.22, 0.25],
    )

    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"], size=n_customers, p=[0.35, 0.45, 0.20]
    )

    monthly_charges = np.round(
        rng.normal(loc=64.5, scale=30.0, size=n_customers).clip(18.0, 120.0), 2
    )
    total_charges = np.round(monthly_charges * tenure_months * rng.uniform(0.9, 1.1, n_customers), 2)

    tech_support = rng.choice(["Yes", "No", "No internet service"], size=n_customers, p=[0.30, 0.50, 0.20])
    online_security = rng.choice(["Yes", "No", "No internet service"], size=n_customers, p=[0.28, 0.52, 0.20])
    streaming_tv = rng.choice(["Yes", "No", "No internet service"], size=n_customers, p=[0.38, 0.42, 0.20])
    paperless_billing = rng.choice(["Yes", "No"], size=n_customers, p=[0.59, 0.41])

    num_support_tickets = rng.poisson(lam=1.3, size=n_customers)
    avg_monthly_usage_gb = np.round(rng.gamma(shape=4.0, scale=15.0, size=n_customers), 1)
    satisfaction_score = rng.integers(1, 6, size=n_customers)  # 1-5 survey score

    # ---- Churn probability model (ground truth signal for realistic labels) ----
    churn_logit = (
        -1.2
        + 1.4 * (contract == "Month-to-month")
        - 0.9 * (contract == "Two year")
        + 0.015 * monthly_charges
        - 0.05 * tenure_months
        + 0.35 * (payment_method == "Electronic check")
        + 0.25 * num_support_tickets
        - 0.30 * (tech_support == "Yes")
        - 0.20 * (online_security == "Yes")
        - 0.25 * satisfaction_score
        + 0.4 * (internet_service == "Fiber optic")
    )
    churn_prob = 1 / (1 + np.exp(-churn_logit))
    churn = (rng.uniform(0, 1, n_customers) < churn_prob).astype(int)
    churn_label = np.where(churn == 1, "Yes", "No")

    signup_date = [
        (reference_now - timedelta(days=int(t * 30 + rng.integers(0, 29))))
        for t in tenure_months
    ]

    df = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "gender": genders,
            "senior_citizen": senior_citizen,
            "partner": partner,
            "dependents": dependents,
            "tenure_months": tenure_months,
            "signup_date": signup_date,
            "contract": contract,
            "payment_method": payment_method,
            "internet_service": internet_service,
            "online_security": online_security,
            "tech_support": tech_support,
            "streaming_tv": streaming_tv,
            "paperless_billing": paperless_billing,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "num_support_tickets": num_support_tickets,
            "avg_monthly_usage_gb": avg_monthly_usage_gb,
            "satisfaction_score": satisfaction_score,
            "churn": churn_label,
        }
    )
    return df


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic customer churn dataset")
    parser.add_argument("--n_customers", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=os.path.join(RAW_DATA_DIR, "customers.csv"))
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    logger.info("Generating %s synthetic customer records (seed=%s) ...", f"{args.n_customers:,}", args.seed)
    df = generate_customers(args.n_customers, args.seed)
    df.to_csv(args.out, index=False)

    churn_rate = (df["churn"] == "Yes").mean()
    logger.info("Generated %s customer records -> %s", f"{len(df):,}", args.out)
    logger.info("Churn rate: %.2f%%", churn_rate * 100)
    print(f"Generated {len(df):,} customer records -> {args.out}")
    print(f"Churn rate: {churn_rate:.2%}")


if __name__ == "__main__":
    main()