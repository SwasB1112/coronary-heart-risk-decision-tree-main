"""
model_evaluation.py
===================
Evaluate trained classifiers – metrics, confusion matrices, ROC curves,
feature importance, and decision‑tree rule extraction.

Author: Heart Disease Risk Project
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
)
from sklearn.tree import DecisionTreeClassifier, export_text


def evaluate_model(model, X_test, y_test, model_name: str = "Model") -> dict:
    """
    Compute standard classification metrics.

    Returns
    -------
    dict with accuracy, precision, recall, f1, roc_auc, y_pred, y_proba
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "name": model_name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "y_pred": y_pred,
        "y_proba": y_proba,
    }

    print(f"\n── {model_name} ──────────────────────────")
    print(f"  Accuracy : {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall   : {metrics['recall']:.4f}")
    print(f"  F1 Score : {metrics['f1']:.4f}")
    print(f"  ROC‑AUC  : {metrics['roc_auc']:.4f}")
    return metrics


def evaluate_all(results: dict, X_test, y_test) -> pd.DataFrame:
    """
    Evaluate every model in *results* dict and return a comparison table.
    """
    rows = []
    eval_results = {}
    for name, res in results.items():
        m = evaluate_model(res["best_model"], X_test, y_test, model_name=name)
        m["cv_auc"] = res.get("cv_score", np.nan)
        m["fit_time"] = res.get("fit_time", np.nan)
        eval_results[name] = m
        rows.append({
            "Model": name,
            "Accuracy": m["accuracy"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "F1 Score": m["f1"],
            "ROC‑AUC": m["roc_auc"],
            "CV AUC": m["cv_auc"],
            "Fit Time (s)": round(m["fit_time"], 1),
        })

    comparison = pd.DataFrame(rows).sort_values("ROC‑AUC", ascending=False)
    print("\n\n" + "="*70)
    print("  MODEL COMPARISON TABLE")
    print("="*70)
    print(comparison.to_string(index=False))
    return comparison, eval_results


def get_feature_importance(model, feature_names: list) -> pd.DataFrame:
    """Return sorted feature importance DataFrame."""
    imp = model.feature_importances_
    df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": imp,
    }).sort_values("Importance", ascending=False).reset_index(drop=True)
    return df


def extract_tree_rules(tree_model: DecisionTreeClassifier,
                       feature_names: list, max_depth: int = 4) -> str:
    """
    Export human‑readable decision rules from a Decision Tree.
    """
    rules = export_text(tree_model, feature_names=feature_names, max_depth=max_depth)
    return rules


def get_top_rules(tree_model, feature_names, n_rules: int = 5):
    """
    Walk the tree and extract the top *n_rules* leaf paths
    with the highest proportion of positive‑class samples.
    """
    tree = tree_model.tree_
    rules = []

    def recurse(node, path):
        if tree.children_left[node] == tree.children_right[node]:
            # Leaf
            total = tree.n_node_samples[node]
            pos = tree.value[node][0][1]
            neg = tree.value[node][0][0]
            risk = pos / total if total > 0 else 0
            rules.append({
                "path": " AND ".join(path),
                "risk_probability": round(risk, 3),
                "support": int(total),
                "positive": int(pos),
                "negative": int(neg),
            })
            return
        feat = feature_names[tree.feature[node]]
        thresh = round(tree.threshold[node], 2)
        recurse(tree.children_left[node], path + [f"{feat} <= {thresh}"])
        recurse(tree.children_right[node], path + [f"{feat} > {thresh}"])

    recurse(0, [])
    df = pd.DataFrame(rules).sort_values("risk_probability", ascending=False)
    return df.head(n_rules)
