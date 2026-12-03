"""Generate a realistic customer churn dataset for predictive modeling."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


SEED = 42


def generate_churn_dataset(n_samples: int = 1500, seed: int = SEED) -> pd.DataFrame:
    """Generate synthetic customer subscription records with realistic churn signals."""
    rng = np.random.default_rng(seed)

    customer_id = [f"CUST-{10001 + i}" for i in range(n_samples)]
    tenure_months = rng.integers(1, 73, size=n_samples)
    contract_type = rng.choice(
        ["Month-to-Month", "One Year", "Two Year"],
        size=n_samples,
        p=[0.52, 0.26, 0.22],
    )
    payment_method = rng.choice(
        ["Electronic Check", "Credit Card", "Bank Transfer", "Mailed Check"],
        size=n_samples,
        p=[0.35, 0.28, 0.22, 0.15],
    )
    paperless_billing = rng.choice(["Yes", "No"], size=n_samples, p=[0.62, 0.38])
    has_tech_support = rng.choice(["Yes", "No"], size=n_samples, p=[0.42, 0.58])
    senior_citizen = rng.choice([0, 1], size=n_samples, p=[0.82, 0.18])

    # Base monthly charges depend loosely on contract type and usage
    base_charge = np.where(
        contract_type == "Month-to-Month",
        rng.normal(76, 18, size=n_samples),
        np.where(
            contract_type == "One Year",
            rng.normal(64, 16, size=n_samples),
            rng.normal(58, 15, size=n_samples),
        ),
    )
    monthly_charges = np.round(np.clip(base_charge, 20.0, 125.0), 2)
    total_charges = np.round(monthly_charges * tenure_months * rng.uniform(0.94, 1.06, size=n_samples), 2)

    avg_monthly_usage_gb = np.round(
        np.clip(rng.normal(42, 20, size=n_samples) + (monthly_charges - 60) * 0.35, 5.0, 140.0),
        1,
    )

    # Support tickets correlated with dissatisfaction
    support_tickets_90d = rng.poisson(
        lam=np.where(has_tech_support == "No", 1.7, 0.9),
        size=n_samples,
    )

    # Log-odds model for realistic churn probability
    logit = (
        -1.35
        + 1.35 * (contract_type == "Month-to-Month")
        - 0.65 * (contract_type == "Two Year")
        - 0.038 * tenure_months
        + 0.024 * (monthly_charges - 65.0)
        + 0.42 * support_tickets_90d
        + 0.55 * (has_tech_support == "No")
        + 0.35 * (payment_method == "Electronic Check")
        + 0.25 * (paperless_billing == "Yes")
        + 0.22 * senior_citizen
        - 0.012 * (avg_monthly_usage_gb - 40.0)
        + rng.normal(0, 0.35, size=n_samples)
    )
    churn_prob = 1.0 / (1.0 + np.exp(-logit))
    churn = (rng.random(n_samples) < churn_prob).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": customer_id,
            "tenure_months": tenure_months,
            "contract_type": contract_type,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "avg_monthly_usage_gb": avg_monthly_usage_gb,
            "support_tickets_90d": support_tickets_90d,
            "payment_method": payment_method,
            "paperless_billing": paperless_billing,
            "has_tech_support": has_tech_support,
            "senior_citizen": senior_citizen,
            "churn": churn,
        }
    )

    # Inject small realistic missingness (~2.5%) for pipeline imputation
    missing_tc_idx = rng.choice(n_samples, size=int(0.025 * n_samples), replace=False)
    missing_usage_idx = rng.choice(n_samples, size=int(0.02 * n_samples), replace=False)
    df.loc[missing_tc_idx, "total_charges"] = np.nan
    df.loc[missing_usage_idx, "avg_monthly_usage_gb"] = np.nan

    return df


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_path = root / "data" / "raw" / "customer_churn_raw.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_churn_dataset()
    df.to_csv(out_path, index=False)
    churn_rate = df["churn"].mean() * 100
    print(f"Generated dataset: {out_path} ({len(df)} rows, churn rate: {churn_rate:.2f}%)")


if __name__ == "__main__":
    main()
