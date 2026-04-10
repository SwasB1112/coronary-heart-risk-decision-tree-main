#!/usr/bin/env python3
"""
main.py
=======
End‑to‑end runner for the Heart Disease Risk Assessment project.
Executes preprocessing → EDA → training → evaluation → reporting.

Usage:
    python main.py                  # full run
    python main.py --quick          # reduced grids for fast iteration

Author: Heart Disease Risk Project
"""

import os
import sys
import json
import argparse
import warnings

import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "unified_heart_disease_dataset_v2.csv")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(BASE_DIR, "models", "saved_models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# ── Add src to path ────────────────────────────────────────────────
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from data_preprocessing import preprocess_pipeline, FEATURE_COLS, TARGET_COL
from feature_engineering import engineer_features
from train_models import train_all_models
from model_evaluation import (
    evaluate_all, get_feature_importance, extract_tree_rules, get_top_rules,
)
from visualizations import (
    plot_class_distribution, plot_correlation_heatmap,
    plot_feature_distributions, plot_risk_factor_analysis,
    plot_confusion_matrices, plot_roc_curves, plot_feature_importance,
    plot_decision_tree, plot_model_comparison,
)


def run(quick: bool = False):
    print("\n" + "=" * 70)
    print("  HEART DISEASE RISK ASSESSMENT – DATA MINING PROJECT")
    print("=" * 70)

    # ── 1. Preprocessing ───────────────────────────────────────────
    print("\n▶ STEP 1: Data Preprocessing")
    data = preprocess_pipeline(DATA_PATH)
    df_clean = data["df_clean"]
    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]

    # ── 2. EDA Visualizations ──────────────────────────────────────
    print("\n▶ STEP 2: Exploratory Data Analysis")
    plot_class_distribution(df_clean, TARGET_COL,
                            os.path.join(RESULTS_DIR, "class_distribution.png"))
    plot_correlation_heatmap(df_clean,
                             os.path.join(RESULTS_DIR, "correlation_heatmap.png"))
    plot_feature_distributions(df_clean, TARGET_COL,
                               os.path.join(RESULTS_DIR, "feature_distributions.png"))
    plot_risk_factor_analysis(df_clean, TARGET_COL,
                              os.path.join(RESULTS_DIR, "risk_factor_boxplots.png"))

    # ── 3. Feature Engineering ─────────────────────────────────────
    print("\n▶ STEP 3: Feature Engineering")
    X_train_eng = engineer_features(X_train)
    X_test_eng = engineer_features(X_test)

    # ── 4. Model Training ──────────────────────────────────────────
    print("\n▶ STEP 4: Model Training (with GridSearchCV)")
    results = train_all_models(X_train_eng, y_train,
                               save_dir=MODELS_DIR, quick=quick)

    # ── 5. Model Evaluation ────────────────────────────────────────
    print("\n▶ STEP 5: Model Evaluation")
    comparison_df, eval_results = evaluate_all(results, X_test_eng, y_test)

    # Save comparison table
    comparison_df.to_csv(os.path.join(RESULTS_DIR, "model_comparison.csv"), index=False)

    # ── 6. Plots ───────────────────────────────────────────────────
    print("\n▶ STEP 6: Generating Evaluation Plots")
    plot_confusion_matrices(eval_results, y_test,
                            os.path.join(RESULTS_DIR, "confusion_matrix.png"))
    plot_roc_curves(eval_results, y_test,
                    os.path.join(RESULTS_DIR, "roc_curve.png"))
    plot_model_comparison(comparison_df,
                          os.path.join(RESULTS_DIR, "model_comparison.png"))

    # ── 7. Feature Importance ──────────────────────────────────────
    print("\n▶ STEP 7: Feature Importance Analysis")
    best_name = comparison_df.iloc[0]["Model"]
    best_model = results[best_name]["best_model"]
    fi = get_feature_importance(best_model, list(X_train_eng.columns))
    fi.to_csv(os.path.join(RESULTS_DIR, "feature_importance.csv"), index=False)
    plot_feature_importance(fi, os.path.join(RESULTS_DIR, "feature_importance.png"),
                            title=f"Feature Importance – {best_name}")

    # Also generate feature importance for Decision Tree specifically
    dt_model = results["Decision Tree"]["best_model"]
    fi_dt = get_feature_importance(dt_model, list(X_train_eng.columns))
    plot_feature_importance(fi_dt,
                            os.path.join(RESULTS_DIR, "feature_importance_decision_tree.png"),
                            title="Feature Importance – Decision Tree")

    # ── 8. Decision Tree Interpretation ────────────────────────────
    print("\n▶ STEP 8: Decision Tree Interpretation")
    plot_decision_tree(dt_model, list(X_train_eng.columns),
                       os.path.join(RESULTS_DIR, "decision_tree_visualization.png"),
                       max_depth=3)

    rules_text = extract_tree_rules(dt_model, list(X_train_eng.columns), max_depth=4)
    with open(os.path.join(RESULTS_DIR, "decision_tree_rules.txt"), "w") as f:
        f.write(rules_text)
    print("  Decision tree rules (first 30 lines):")
    for line in rules_text.split("\n")[:30]:
        print(f"    {line}")

    top_rules = get_top_rules(dt_model, list(X_train_eng.columns), n_rules=10)
    top_rules.to_csv(os.path.join(RESULTS_DIR, "top_risk_rules.csv"), index=False)
    print("\n  Top High‑Risk Decision Paths:")
    print(top_rules[["path", "risk_probability", "support"]].to_string(index=False))

    # ── 9. Summary ─────────────────────────────────────────────────
    print("\n\n" + "=" * 70)
    print("  PROJECT SUMMARY")
    print("=" * 70)
    print(f"\n  Best model: {best_name}")
    print(f"  ROC‑AUC:    {comparison_df.iloc[0]['ROC‑AUC']:.4f}")
    print(f"\n  Top 5 risk factors ({best_name}):")
    for _, row in fi.head(5).iterrows():
        print(f"    • {row['Feature']:25s}  importance = {row['Importance']:.4f}")

    print(f"\n  All outputs saved to: {RESULTS_DIR}/")
    print(f"  Trained models in:    {MODELS_DIR}/")
    print("=" * 70)

    return {
        "comparison": comparison_df,
        "eval_results": eval_results,
        "feature_importance": fi,
        "top_rules": top_rules,
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="Use reduced hyperparameter grids")
    args = parser.parse_args()
    run(quick=args.quick)
