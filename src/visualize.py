"""Generate exploratory and model evaluation visualizations for churn prediction."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve


sns.set_theme(style="whitegrid", context="notebook", palette="muted")
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
    }
)


def plot_churn_drivers(raw_df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot overall churn rate and churn rate by contract type and support tickets."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    counts = raw_df["churn"].value_counts().sort_index()
    labels = ["Retained (0)", "Churned (1)"]
    bars = axes[0].bar(labels, counts.values, color=["#2A9D8F", "#E76F51"], width=0.55)
    axes[0].set_title("Target Class Distribution")
    axes[0].set_ylabel("Customer Count")
    for bar, val in zip(bars, counts.values):
        pct = val / len(raw_df) * 100
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 18,
            f"{val:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    axes[0].set_ylim(0, counts.max() * 1.18)

    contract_churn = (
        raw_df.groupby("contract_type", as_index=False)["churn"]
        .mean()
        .sort_values("churn", ascending=False)
    )
    contract_churn["churn_pct"] = contract_churn["churn"] * 100
    sns.barplot(
        data=contract_churn,
        x="contract_type",
        y="churn_pct",
        hue="contract_type",
        palette="flare",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Churn Rate by Contract Type")
    axes[1].set_xlabel("Contract Type")
    axes[1].set_ylabel("Churn Rate (%)")
    for idx, row in contract_churn.reset_index(drop=True).iterrows():
        axes[1].text(idx, row["churn_pct"] + 1.0, f"{row['churn_pct']:.1f}%", ha="center", fontsize=9)
    axes[1].set_ylim(0, contract_churn["churn_pct"].max() * 1.18)

    ticket_df = raw_df.copy()
    ticket_df["ticket_bucket"] = np.where(ticket_df["support_tickets_90d"] >= 3, "3+", ticket_df["support_tickets_90d"].astype(str))
    order = ["0", "1", "2", "3+"]
    ticket_churn = (
        ticket_df.groupby("ticket_bucket", as_index=False)["churn"]
        .mean()
        .set_index("ticket_bucket")
        .reindex(order)
        .reset_index()
    )
    ticket_churn["churn_pct"] = ticket_churn["churn"] * 100
    sns.barplot(
        data=ticket_churn,
        x="ticket_bucket",
        y="churn_pct",
        hue="ticket_bucket",
        palette="crest",
        legend=False,
        ax=axes[2],
    )
    axes[2].set_title("Churn Rate by Support Tickets (90d)")
    axes[2].set_xlabel("Support Tickets in Last 90 Days")
    axes[2].set_ylabel("Churn Rate (%)")
    for idx, row in ticket_churn.reset_index(drop=True).iterrows():
        axes[2].text(idx, row["churn_pct"] + 1.0, f"{row['churn_pct']:.1f}%", ha="center", fontsize=9)
    axes[2].set_ylim(0, ticket_churn["churn_pct"].max() * 1.18)

    fig.suptitle("Customer Churn Distribution & Key Drivers", fontsize=15, fontweight="bold", y=1.03)
    out_path = out_dir / "01_churn_distribution_and_drivers.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_model_comparison(metrics: dict, out_dir: Path) -> Path:
    """Plot side-by-side comparison of Accuracy, F1, and ROC-AUC across models."""
    rows = []
    for model_name, vals in metrics["models"].items():
        rows.append({"Model": model_name, "Metric": "Accuracy", "Score": vals["test_accuracy"]})
        rows.append({"Model": model_name, "Metric": "F1 Score", "Score": vals["test_f1"]})
        rows.append({"Model": model_name, "Metric": "ROC-AUC", "Score": vals["test_roc_auc"]})
    comp_df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(10, 5.2))
    sns.barplot(data=comp_df, x="Model", y="Score", hue="Metric", palette="Set2", ax=ax)
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Test Set Model Performance Comparison")
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=8.5)
    ax.legend(title="Metric", loc="upper right")

    out_path = out_dir / "02_model_comparison.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_roc_and_pr_curves(pred_df: pd.DataFrame, metrics: dict, out_dir: Path) -> Path:
    """Plot ROC and Precision-Recall curves for all evaluated models."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    y_true = pred_df["actual_churn"].values

    for model_name, vals in metrics["models"].items():
        col_name = f"prob_{model_name.lower().replace(' ', '_')}"
        y_prob = pred_df[col_name].values

        fpr, tpr, _ = roc_curve(y_true, y_prob)
        axes[0].plot(fpr, tpr, linewidth=2.0, label=f"{model_name} (AUC = {vals['test_roc_auc']:.3f})")

        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        axes[1].plot(rec, prec, linewidth=2.0, label=f"{model_name} (AP = {vals['test_pr_auc']:.3f})")

    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.2, label="Random Baseline")
    axes[0].set_title("ROC Curves (Test Set)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")

    baseline_pr = y_true.mean()
    axes[1].axhline(baseline_pr, linestyle="--", color="gray", linewidth=1.2, label=f"Baseline ({baseline_pr:.2f})")
    axes[1].set_title("Precision-Recall Curves (Test Set)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right")

    fig.suptitle("Model Discrimination & Precision-Recall Tradeoffs", fontsize=15, fontweight="bold", y=1.02)
    out_path = out_dir / "03_roc_and_pr_curves.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_confusion_matrix(metrics: dict, out_dir: Path) -> Path:
    """Plot confusion matrix heatmap for the selected best model."""
    best_name = metrics["best_model"]
    cm = np.array(metrics["models"][best_name]["confusion_matrix"])

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Retained (0)", "Churned (1)"],
        yticklabels=["Retained (0)", "Churned (1)"],
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    ax.set_title(f"Confusion Matrix — {best_name} (Test Set)")

    out_path = out_dir / "04_confusion_matrix_best_model.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_feature_importance(metrics: dict, out_dir: Path) -> Path:
    """Plot top 12 feature importances / coefficients from the best model."""
    top_feats = pd.DataFrame(metrics["top_features"]).sort_values("importance", ascending=True)
    best_name = metrics["best_model"]

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    bars = ax.barh(top_feats["feature"], top_feats["importance"], color="#3D5A80")
    ax.set_xlabel("Relative Importance / |Coefficient|")
    ax.set_title(f"Top Predictive Features — {best_name}")
    for bar, val in zip(bars, top_feats["importance"]):
        ax.text(val + top_feats["importance"].max() * 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.5)
    ax.set_xlim(0, top_feats["importance"].max() * 1.15)

    out_path = out_dir / "05_feature_importance.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_all_visualizations(
    raw_csv: str | Path,
    predictions_csv: str | Path,
    metrics_json: str | Path,
    figures_dir: str | Path,
) -> list[Path]:
    """Generate and save all churn modeling charts."""
    raw_df = pd.read_csv(raw_csv)
    pred_df = pd.read_csv(predictions_csv)
    metrics = json.loads(Path(metrics_json).read_text(encoding="utf-8"))

    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    return [
        plot_churn_drivers(raw_df, out_dir),
        plot_model_comparison(metrics, out_dir),
        plot_roc_and_pr_curves(pred_df, metrics, out_dir),
        plot_confusion_matrix(metrics, out_dir),
        plot_feature_importance(metrics, out_dir),
    ]


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    paths = generate_all_visualizations(
        raw_csv=root / "data" / "raw" / "customer_churn_raw.csv",
        predictions_csv=root / "data" / "processed" / "test_predictions.csv",
        metrics_json=root / "reports" / "model_metrics.json",
        figures_dir=root / "reports" / "figures",
    )
    for p in paths:
        print(f"Saved: {p}")
