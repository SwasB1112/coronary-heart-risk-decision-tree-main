"""
train_models.py
===============
Train Decision Tree, Random Forest, and Gradient Boosting classifiers
with hyperparameter tuning via GridSearchCV.

Author: Heart Disease Risk Project
"""

import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
import warnings

warnings.filterwarnings("ignore")

# ── Cross‑validation strategy ──────────────────────────────────────
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


# ── Hyperparameter grids ──────────────────────────────────────────
PARAM_GRIDS = {
    "Decision Tree": {
        "max_depth": [3, 5, 7, 10, None],
        "min_samples_split": [2, 5, 10, 20],
        "min_samples_leaf": [1, 2, 5, 10],
        "criterion": ["gini", "entropy"],
        "class_weight": ["balanced", None],
    },
    "Random Forest": {
        "n_estimators": [100, 200],
        "max_depth": [5, 10, 15],
        "min_samples_split": [2, 10],
        "min_samples_leaf": [1, 5],
        "class_weight": ["balanced", None],
    },
    "Gradient Boosting": {
        "n_estimators": [100, 200],
        "max_depth": [3, 5],
        "learning_rate": [0.05, 0.1],
        "subsample": [0.8, 1.0],
        "min_samples_leaf": [1, 5],
    },
}


def _base_model(name: str):
    """Return an uninitialised estimator."""
    if name == "Decision Tree":
        return DecisionTreeClassifier(random_state=42)
    elif name == "Random Forest":
        return RandomForestClassifier(random_state=42, n_jobs=-1)
    elif name == "Gradient Boosting":
        return GradientBoostingClassifier(random_state=42)
    else:
        raise ValueError(f"Unknown model: {name}")


def train_single_model(name: str, X_train, y_train, quick: bool = False):
    """
    Train one model with GridSearchCV.

    Parameters
    ----------
    name : str  – model name (key in PARAM_GRIDS)
    X_train, y_train : training data
    quick : bool – if True, use a reduced grid for faster iteration

    Returns
    -------
    dict with keys: name, best_model, best_params, cv_score, fit_time
    """
    print(f"\n{'='*60}")
    print(f"  Training: {name}")
    print(f"{'='*60}")

    estimator = _base_model(name)
    param_grid = PARAM_GRIDS[name]

    # Reduced grid for quick mode
    if quick:
        param_grid = {k: v[:2] for k, v in param_grid.items()}

    grid = GridSearchCV(
        estimator,
        param_grid,
        cv=CV,
        scoring="roc_auc",
        n_jobs=-1,
        verbose=0,
        refit=True,
    )

    t0 = time.time()
    grid.fit(X_train, y_train)
    fit_time = time.time() - t0

    print(f"  Best ROC‑AUC (CV): {grid.best_score_:.4f}")
    print(f"  Best params:       {grid.best_params_}")
    print(f"  Fit time:          {fit_time:.1f}s")

    return {
        "name": name,
        "best_model": grid.best_estimator_,
        "best_params": grid.best_params_,
        "cv_score": grid.best_score_,
        "fit_time": fit_time,
    }


def train_all_models(X_train, y_train, save_dir: str = None, quick: bool = False):
    """
    Train Decision Tree, Random Forest, and Gradient Boosting.

    Returns
    -------
    dict  {model_name: result_dict}
    """
    results = {}
    for name in ["Decision Tree", "Random Forest", "Gradient Boosting"]:
        res = train_single_model(name, X_train, y_train, quick=quick)
        results[name] = res

        # Optionally persist
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            fname = name.lower().replace(" ", "_") + ".pkl"
            joblib.dump(res["best_model"], os.path.join(save_dir, fname))
            print(f"  → Saved to {os.path.join(save_dir, fname)}")

    return results


# ── Quick self‑test ────────────────────────────────────────────────
if __name__ == "__main__":
    from sklearn.datasets import make_classification

    X, y = make_classification(n_samples=500, n_features=12,
                               n_informative=6, random_state=42)
    X = pd.DataFrame(X, columns=[f"f{i}" for i in range(12)])

    results = train_all_models(X, y, quick=True)
    for name, r in results.items():
        print(f"\n{name}: CV AUC = {r['cv_score']:.4f}")
    print("\n✓ Model training self‑test passed.")
