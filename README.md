# Predictive Modeling Using Machine Learning — Customer Churn

An end-to-end supervised machine learning project for predicting customer churn using **scikit-learn** pipelines, leak-free preprocessing, stratified cross-validation, multi-model comparison, and evaluation visualizations.

---

## Project Objectives

1. **Feature Engineering & Preprocessing**: Build a leak-free `ColumnTransformer` + `Pipeline` handling median/mode imputation, standard scaling, one-hot encoding, and domain ratio features (`charges_per_ticket`, `avg_charge_ratio`).
2. **Model Training & Comparison**: Train and evaluate **Logistic Regression**, **Random Forest**, and **Gradient Boosting** classifiers using 5-fold Stratified Cross-Validation and a held-out 20% stratified test split.
3. **Evaluation & Explainability**: Measure Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix, and top predictive features.
4. **Reproducible Artifacts**: Persist the best trained pipeline (`models/best_churn_model.joblib`), evaluation metrics (`reports/model_metrics.json`), test predictions (`data/processed/test_predictions.csv`), and charts (`reports/figures/`).

---

## Repository Structure

```text
predictive-modeling-customer-churn/
├── data/
│   ├── raw/
│   │   └── customer_churn_raw.csv        # Raw customer subscription dataset (1,500 rows)
│   └── processed/
│       └── test_predictions.csv          # Held-out test predictions & probabilities (300 rows)
├── models/
│   └── best_churn_model.joblib           # Serialized best scikit-learn Pipeline
├── notebooks/
│   └── 01_predictive_modeling_churn.ipynb # Interactive modeling & evaluation walkthrough
├── reports/
│   ├── model_metrics.json                # Cross-validation & test evaluation metrics
│   └── figures/                          # Generated evaluation charts (PNG)
│       ├── 01_churn_distribution_and_drivers.png
│       ├── 02_model_comparison.png
│       ├── 03_roc_and_pr_curves.png
│       ├── 04_confusion_matrix_best_model.png
│       └── 05_feature_importance.png
├── scripts/
│   ├── generate_churn_data.py            # Reproducible dataset generator
│   └── build_notebook.py                 # Programmatic notebook generator
├── src/
│   ├── __init__.py
│   ├── train_and_evaluate.py             # ML training, CV, selection & evaluation pipeline
│   └── visualize.py                      # Exploratory & model evaluation visualizations
├── tests/
│   └── test_pipeline.py                  # Unit tests for pipeline & inference invariants
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Model Performance Summary

Dataset: **1,500** customer records (**1,200** train / **300** test, **34.0%** overall churn rate).

| Model | 5-Fold CV ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC | Test PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression** *(Selected)* | **0.8049 ± 0.0347** | **0.7500** | **0.6667** | **0.5294** | **0.5902** | **0.7891** | **0.6682** |
| **Gradient Boosting** | 0.7758 ± 0.0318 | 0.7300 | 0.6265 | 0.5098 | 0.5622 | 0.7507 | 0.6112 |
| **Random Forest** | 0.7873 ± 0.0322 | 0.7067 | 0.5897 | 0.4510 | 0.5111 | 0.7464 | 0.5668 |

### Key Predictive Drivers
- **Contract Type**: Month-to-month customers exhibit the strongest positive churn risk, whereas two-year contracts strongly reduce churn likelihood.
- **Tenure & Usage**: Shorter customer tenure and lower monthly data usage increase churn probability.
- **Support Friction & Billing**: Higher 90-day support ticket counts, higher monthly charges, and lack of tech support are strong churn indicators.

---

## Visualizations

| Churn Distribution & Drivers | Model Comparison |
| :---: | :---: |
| ![Churn Drivers](reports/figures/01_churn_distribution_and_drivers.png) | ![Model Comparison](reports/figures/02_model_comparison.png) |

| ROC & Precision-Recall Curves | Best Model Confusion Matrix |
| :---: | :---: |
| ![ROC and PR Curves](reports/figures/03_roc_and_pr_curves.png) | ![Confusion Matrix](reports/figures/04_confusion_matrix_best_model.png) |

![Feature Importance](reports/figures/05_feature_importance.png)

---

## Quickstart

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train and evaluate models
python src/train_and_evaluate.py

# 4. Generate evaluation charts
python src/visualize.py

# 5. Run unit tests
python -m unittest discover -s tests -v
```
