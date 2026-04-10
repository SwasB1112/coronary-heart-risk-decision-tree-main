"""
visualizations.py
=================
Generate all publication‑quality plots for the Heart Disease Risk project.

Author: Heart Disease Risk Project
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.tree import plot_tree

# ── Global style ───────────────────────────────────────────────────
sns.set_theme(style="whitegrid", font_scale=1.1)
PALETTE = ["#2196F3", "#F44336", "#4CAF50", "#FF9800", "#9C27B0"]
FIG_DPI = 150


def _save(fig, path):
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  → Saved: {path}")


# ───────────────────────────────────────────────────────────────────
# EDA PLOTS
# ───────────────────────────────────────────────────────────────────

def plot_class_distribution(df, target_col, save_path):
    """Bar chart of target class balance."""
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df[target_col].value_counts().sort_index()
    bars = ax.bar(["No Disease (0)", "Disease (1)"], counts.values,
                  color=[PALETTE[0], PALETTE[1]], edgecolor="black", linewidth=0.5)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                f"{val}\n({val/len(df)*100:.1f}%)", ha="center", va="bottom", fontsize=11)
    ax.set_title("Target Class Distribution", fontsize=14, fontweight="bold")
    ax.set_ylabel("Count")
    _save(fig, save_path)


def plot_correlation_heatmap(df, save_path):
    """Correlation heatmap of all numeric features."""
    fig, ax = plt.subplots(figsize=(12, 10))
    corr = df.select_dtypes(include=[np.number]).corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, vmin=-1, vmax=1, linewidths=0.5, ax=ax,
                square=True, cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold")
    _save(fig, save_path)


def plot_feature_distributions(df, target_col, save_path):
    """Histograms of continuous features split by target."""
    cont_cols = ["age", "cholesterol", "systolic_bp", "fasting_glucose",
                 "heart_rate", "BMI", "oldpeak"]
    cont_cols = [c for c in cont_cols if c in df.columns]
    n = len(cont_cols)
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5*ncols, 4*nrows))
    axes = axes.flatten()

    for i, col in enumerate(cont_cols):
        for label, color in [(0, PALETTE[0]), (1, PALETTE[1])]:
            subset = df[df[target_col] == label][col].dropna()
            axes[i].hist(subset, bins=30, alpha=0.6, color=color,
                         label=f"{'No Disease' if label==0 else 'Disease'}", edgecolor="white")
        axes[i].set_title(col, fontsize=12, fontweight="bold")
        axes[i].legend(fontsize=8)

    for j in range(i+1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Feature Distributions by Heart Disease Status",
                 fontsize=15, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, save_path)


def plot_risk_factor_analysis(df, target_col, save_path):
    """Box‑plots of key risk factors stratified by target."""
    risk_factors = ["age", "cholesterol", "systolic_bp", "BMI", "heart_rate", "oldpeak"]
    risk_factors = [c for c in risk_factors if c in df.columns]
    n = len(risk_factors)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()
    for i, col in enumerate(risk_factors):
        sns.boxplot(data=df, x=target_col, y=col, ax=axes[i],
                    palette=[PALETTE[0], PALETTE[1]], hue=target_col, legend=False)
        axes[i].set_xticklabels(["No Disease", "Disease"])
        axes[i].set_title(col, fontsize=12, fontweight="bold")
    for j in range(i+1, len(axes)):
        axes[j].set_visible(False)
    fig.suptitle("Risk Factors by Heart Disease Status",
                 fontsize=15, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, save_path)


# ───────────────────────────────────────────────────────────────────
# MODEL EVALUATION PLOTS
# ───────────────────────────────────────────────────────────────────

def plot_confusion_matrices(eval_results, y_test, save_path):
    """Side‑by‑side confusion matrices for all models."""
    n = len(eval_results)
    fig, axes = plt.subplots(1, n, figsize=(6*n, 5))
    if n == 1:
        axes = [axes]

    for ax, (name, m) in zip(axes, eval_results.items()):
        cm = confusion_matrix(y_test, m["y_pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["No Disease", "Disease"],
                    yticklabels=["No Disease", "Disease"],
                    cbar=False, linewidths=1, linecolor="gray")
        ax.set_title(name, fontsize=13, fontweight="bold")
        ax.set_ylabel("Actual")
        ax.set_xlabel("Predicted")

    fig.suptitle("Confusion Matrices", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, save_path)


def plot_roc_curves(eval_results, y_test, save_path):
    """Overlay ROC curves for all models."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, (name, m) in enumerate(eval_results.items()):
        fpr, tpr, _ = roc_curve(y_test, m["y_proba"])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=PALETTE[i % len(PALETTE)], linewidth=2,
                label=f"{name} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("Receiver Operating Characteristic (ROC) Curves",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.05])
    _save(fig, save_path)


def plot_feature_importance(importance_df, save_path, title="Feature Importance"):
    """Horizontal bar chart of feature importances."""
    fig, ax = plt.subplots(figsize=(9, 6))
    top = importance_df.head(12)
    bars = ax.barh(top["Feature"][::-1], top["Importance"][::-1],
                   color=PALETTE[0], edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Importance", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.003, bar.get_y() + bar.get_height()/2,
                f"{w:.3f}", va="center", fontsize=10)
    _save(fig, save_path)


def plot_decision_tree(tree_model, feature_names, save_path, max_depth=3):
    """Render the Decision Tree structure."""
    fig, ax = plt.subplots(figsize=(24, 12))
    plot_tree(tree_model, max_depth=max_depth, feature_names=feature_names,
              class_names=["No Disease", "Disease"], filled=True, rounded=True,
              fontsize=9, ax=ax, impurity=False, proportion=True)
    ax.set_title("Decision Tree Visualization (top levels)",
                 fontsize=16, fontweight="bold")
    _save(fig, save_path)


def plot_model_comparison(comparison_df, save_path):
    """Grouped bar chart comparing model metrics."""
    metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC‑AUC"]
    metrics = [m for m in metrics if m in comparison_df.columns]
    melted = comparison_df.melt(id_vars="Model", value_vars=metrics,
                                var_name="Metric", value_name="Score")

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=melted, x="Metric", y="Score", hue="Model",
                palette=PALETTE[:len(comparison_df)], edgecolor="black",
                linewidth=0.5, ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
    ax.legend(title="Model", fontsize=10)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    _save(fig, save_path)
