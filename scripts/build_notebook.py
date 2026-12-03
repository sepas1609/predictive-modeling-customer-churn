"""Build the Jupyter notebook for customer churn predictive modeling."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb["cells"] = [
        nbf.v4.new_markdown_cell(
            "# Predictive Modeling Using Machine Learning — Customer Churn\n\n"
            "This notebook demonstrates an end-to-end supervised machine learning workflow: "
            "exploratory analysis, feature engineering, leak-free preprocessing with `ColumnTransformer`, "
            "model comparison across Logistic Regression, Random Forest, and Gradient Boosting, and test evaluation."
        ),
        nbf.v4.new_code_cell(
            "import json\n"
            "from pathlib import Path\n"
            "import joblib\n"
            "import pandas as pd\n\n"
            "from src.train_and_evaluate import add_engineered_features, train_and_evaluate\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "RAW_CSV = PROJECT_ROOT / 'data' / 'raw' / 'customer_churn_raw.csv'\n"
            "df = pd.read_csv(RAW_CSV)\n"
            "print(f'Dataset shape: {df.shape}, Churn rate: {df[\"churn\"].mean():.2%}')\n"
            "df.head()"
        ),
        nbf.v4.new_markdown_cell(
            "## 1. Missing Value Check & Feature Engineering\n"
            "We inspect missingness and add domain features (`charges_per_ticket`, `avg_charge_ratio`) "
            "before fitting scikit-learn preprocessing pipelines."
        ),
        nbf.v4.new_code_cell(
            "print(df.isna().sum())\n"
            "df_feat = add_engineered_features(df)\n"
            "df_feat[['customer_id', 'charges_per_ticket', 'avg_charge_ratio', 'churn']].head()"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Train, Cross-Validate & Compare Models\n"
            "We evaluate Logistic Regression, Random Forest, and Gradient Boosting using 5-fold "
            "Stratified Cross-Validation and a held-out 20% stratified test split."
        ),
        nbf.v4.new_code_cell(
            "summary = train_and_evaluate(\n"
            "    raw_csv=RAW_CSV,\n"
            "    model_out_path=PROJECT_ROOT / 'models' / 'best_churn_model.joblib',\n"
            "    metrics_out_path=PROJECT_ROOT / 'reports' / 'model_metrics.json',\n"
            "    predictions_out_path=PROJECT_ROOT / 'data' / 'processed' / 'test_predictions.csv',\n"
            ")\n"
            "print('Best model:', summary['best_model'])\n"
            "pd.DataFrame(summary['models']).T[['cv_roc_auc_mean', 'test_accuracy', 'test_f1', 'test_roc_auc', 'test_pr_auc']]"
        ),
        nbf.v4.new_markdown_cell(
            "## 3. Inference Example Using Saved Model Artifact\n"
            "We load the serialized `joblib` pipeline and score sample customer records."
        ),
        nbf.v4.new_code_cell(
            "best_model = joblib.load(PROJECT_ROOT / 'models' / 'best_churn_model.joblib')\n"
            "sample = df_feat.drop(columns=['customer_id', 'churn']).head(5)\n"
            "probs = best_model.predict_proba(sample)[:, 1]\n"
            "pd.DataFrame({'customer_id': df['customer_id'].head(5), 'predicted_churn_prob': probs.round(4)})"
        ),
    ]
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.14"},
    }
    return nb


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    out_path = root / "notebooks" / "01_predictive_modeling_churn.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(build_notebook(), out_path)
    print(f"Created notebook: {out_path}")
