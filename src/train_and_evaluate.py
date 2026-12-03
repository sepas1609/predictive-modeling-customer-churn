"""End-to-end customer churn predictive modeling pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "avg_monthly_usage_gb",
    "support_tickets_90d",
    "senior_citizen",
    "charges_per_ticket",
    "avg_charge_ratio",
]

CATEGORICAL_FEATURES = [
    "contract_type",
    "payment_method",
    "paperless_billing",
    "has_tech_support",
]

TARGET_COL = "churn"


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific ratio features without target leakage."""
    out = df.copy()
    out["charges_per_ticket"] = out["monthly_charges"] / (out["support_tickets_90d"] + 1.0)
    effective_total = out["total_charges"].fillna(out["monthly_charges"] * out["tenure_months"])
    out["avg_charge_ratio"] = effective_total / (out["tenure_months"] * out["monthly_charges"] + 1e-6)
    return out


def build_preprocessor() -> ColumnTransformer:
    """Build a scikit-learn ColumnTransformer for numeric and categorical features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def get_candidate_models(random_state: int = 42) -> dict[str, Any]:
    """Return candidate classification estimators."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=10,
            min_samples_leaf=4,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=180,
            learning_rate=0.06,
            max_depth=3,
            random_state=random_state,
        ),
    }


def extract_feature_importance(pipeline: Pipeline) -> list[dict[str, Any]]:
    """Extract sorted feature importances or absolute coefficients from a fitted pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        return []

    items = [
        {"feature": name.replace("num__", "").replace("cat__", ""), "importance": round(float(val), 5)}
        for name, val in zip(feature_names, importances)
    ]
    return sorted(items, key=lambda x: x["importance"], reverse=True)


def train_and_evaluate(
    raw_csv: str | Path,
    model_out_path: str | Path,
    metrics_out_path: str | Path,
    predictions_out_path: str | Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train candidate models, select the best one by CV ROC-AUC, and save artifacts."""
    df = pd.read_csv(raw_csv)
    df_feat = add_engineered_features(df)

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df_feat[feature_cols]
    y = df_feat[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X,
        y,
        df["customer_id"],
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    results: dict[str, Any] = {}
    fitted_pipelines: dict[str, Pipeline] = {}
    test_probabilities: dict[str, np.ndarray] = {}

    for name, estimator in get_candidate_models(random_state=random_state).items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", estimator),
            ]
        )
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        results[name] = {
            "cv_roc_auc_mean": round(float(cv_auc.mean()), 4),
            "cv_roc_auc_std": round(float(cv_auc.std()), 4),
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "test_precision": round(float(precision_score(y_test, y_pred)), 4),
            "test_recall": round(float(recall_score(y_test, y_pred)), 4),
            "test_f1": round(float(f1_score(y_test, y_pred)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "test_pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        }
        fitted_pipelines[name] = pipe
        test_probabilities[name] = y_prob

    best_model_name = max(results, key=lambda m: results[m]["cv_roc_auc_mean"])
    best_pipeline = fitted_pipelines[best_model_name]

    model_out = Path(model_out_path)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_out)

    pred_df = pd.DataFrame(
        {
            "customer_id": idx_test.values,
            "actual_churn": y_test.values,
            "predicted_churn": best_pipeline.predict(X_test),
            "churn_probability": np.round(test_probabilities[best_model_name], 4),
        }
    )
    for name, probs in test_probabilities.items():
        col_slug = name.lower().replace(" ", "_")
        pred_df[f"prob_{col_slug}"] = np.round(probs, 4)

    pred_out = Path(predictions_out_path)
    pred_out.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(pred_out, index=False)

    summary = {
        "dataset": {
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "overall_churn_rate": round(float(y.mean()), 4),
        },
        "best_model": best_model_name,
        "models": results,
        "top_features": extract_feature_importance(best_pipeline)[:12],
    }

    metrics_out = Path(metrics_out_path)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    report = train_and_evaluate(
        raw_csv=root / "data" / "raw" / "customer_churn_raw.csv",
        model_out_path=root / "models" / "best_churn_model.joblib",
        metrics_out_path=root / "reports" / "model_metrics.json",
        predictions_out_path=root / "data" / "processed" / "test_predictions.csv",
    )
    print(json.dumps(report, indent=2))
