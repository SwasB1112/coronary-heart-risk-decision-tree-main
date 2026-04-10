"""
feature_engineering.py
======================
Derives clinically meaningful features from the base cardiovascular
dataset to improve model performance and interpretability.

Author: Heart Disease Risk Project
"""

import pandas as pd
import numpy as np


def create_age_group(df: pd.DataFrame) -> pd.DataFrame:
    """Bin age into clinically relevant groups."""
    bins = [0, 40, 50, 60, 100]
    labels = [0, 1, 2, 3]   # young, middle, senior, elderly
    df = df.copy()
    df["age_group"] = pd.cut(df["age"], bins=bins, labels=labels).astype(float)
    return df


def create_bmi_category(df: pd.DataFrame) -> pd.DataFrame:
    """WHO BMI categories: underweight / normal / overweight / obese."""
    bins = [0, 18.5, 25, 30, 100]
    labels = [0, 1, 2, 3]
    df = df.copy()
    df["bmi_category"] = pd.cut(df["BMI"], bins=bins, labels=labels).astype(float)
    return df


def create_cholesterol_risk(df: pd.DataFrame) -> pd.DataFrame:
    """Flag high cholesterol (>= 240 mg/dL, per AHA guidelines)."""
    df = df.copy()
    df["high_cholesterol"] = (df["cholesterol"] >= 240).astype(int)
    return df


def create_bp_risk(df: pd.DataFrame) -> pd.DataFrame:
    """Flag hypertension stage ≥ 1 (systolic >= 140 mmHg)."""
    df = df.copy()
    df["hypertension"] = (df["systolic_bp"] >= 140).astype(int)
    return df


def create_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Combine risk factors that are clinically known to interact:
    • age × cholesterol  (cumulative vascular damage)
    • smoker × systolic_bp (synergistic endothelial damage)
    """
    df = df.copy()
    df["age_chol_interaction"] = df["age"] * df["cholesterol"]
    df["smoker_bp_interaction"] = df["smoker"] * df["systolic_bp"]
    return df


def create_risk_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Simple composite risk score counting the presence of
    major modifiable/non‑modifiable risk factors.
    """
    df = df.copy()
    score = (
        (df["age"] > 55).astype(int) +
        (df["cholesterol"] >= 240).astype(int) +
        (df["systolic_bp"] >= 140).astype(int) +
        (df["smoker"] == 1).astype(int) +
        (df["diabetes"] == 1).astype(int) +
        (df["BMI"] >= 30).astype(int)
    )
    df["composite_risk_score"] = score
    return df


def engineer_features(df: pd.DataFrame, include_interactions: bool = False) -> pd.DataFrame:
    """
    Master feature engineering pipeline.

    Parameters
    ----------
    df : pd.DataFrame
        Input feature matrix (X_train or X_test).
    include_interactions : bool
        Whether to add multiplicative interaction terms.

    Returns
    -------
    pd.DataFrame with additional engineered columns.
    """
    df = create_age_group(df)
    df = create_bmi_category(df)
    df = create_cholesterol_risk(df)
    df = create_bp_risk(df)
    df = create_risk_score(df)

    if include_interactions:
        df = create_interaction_features(df)

    print(f"[INFO] Engineered features – new shape: {df.shape}")
    return df


# ── Quick self‑test ────────────────────────────────────────────────
if __name__ == "__main__":
    sample = pd.DataFrame({
        "age": [55, 40, 70],
        "sex": [1, 0, 1],
        "cholesterol": [260, 190, 310],
        "systolic_bp": [150, 120, 170],
        "fasting_glucose": [120, 85, 200],
        "heart_rate": [72, 88, 65],
        "smoker": [1, 0, 1],
        "diabetes": [0, 0, 1],
        "BMI": [31, 24, 28],
        "cp": [2, 0, 3],
        "exang": [1, 0, 1],
        "oldpeak": [2.1, 0.0, 3.5],
    })
    result = engineer_features(sample, include_interactions=True)
    print(result.head())
    print("\n✓ Feature engineering self‑test passed.")
