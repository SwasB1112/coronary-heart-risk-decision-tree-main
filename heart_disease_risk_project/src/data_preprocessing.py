"""
data_preprocessing.py
=====================
Data loading, cleaning, validation, and train/test splitting for the
Heart Disease Risk Assessment project.

Author: Heart Disease Risk Project
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings("ignore")


# ── Column schema ──────────────────────────────────────────────────
# Features listed in the project spec (ca and thal are >93 % missing
# and are dropped during cleaning).
FEATURE_COLS = [
    "age", "sex", "cholesterol", "systolic_bp", "fasting_glucose",
    "heart_rate", "smoker", "diabetes", "BMI", "cp", "exang", "oldpeak",
]
TARGET_COL = "target"

BINARY_COLS = ["sex", "smoker", "diabetes", "exang"]
CONTINUOUS_COLS = [
    "age", "cholesterol", "systolic_bp", "fasting_glucose",
    "heart_rate", "BMI", "oldpeak",
]
CATEGORICAL_COLS = ["cp"]          # chest‑pain type (0‑3)


def load_data(path: str) -> pd.DataFrame:
    """Load the CSV dataset and return a DataFrame."""
    df = pd.read_csv(path)
    print(f"[INFO] Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """Run basic data‑quality checks and fix obvious issues."""

    # 1. Drop columns with extreme missingness (ca, thal > 93 % missing)
    high_miss = [c for c in df.columns if df[c].isnull().mean() > 0.50]
    if high_miss:
        print(f"[INFO] Dropping high‑missingness columns: {high_miss}")
        df = df.drop(columns=high_miss)

    # 2. Replace '?' sentinel values with NaN
    df = df.replace("?", np.nan)

    # 3. Ensure numeric types
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 4. Domain‑based validity checks (clip extreme outliers)
    if "age" in df.columns:
        df = df[(df["age"] >= 18) & (df["age"] <= 100)]
    if "cholesterol" in df.columns:
        df = df[(df["cholesterol"] > 50) & (df["cholesterol"] < 600)]
    if "BMI" in df.columns:
        df = df[(df["BMI"] > 10) & (df["BMI"] < 70)]
    if "systolic_bp" in df.columns:
        df = df[(df["systolic_bp"] > 60) & (df["systolic_bp"] < 250)]

    # 5. Target must be binary (0 / 1)
    df = df[df[TARGET_COL].isin([0, 1])]

    print(f"[INFO] After validation: {df.shape[0]} rows × {df.shape[1]} columns")
    return df.reset_index(drop=True)


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Impute remaining missing values using median (continuous) or mode (categorical)."""
    for col in df.columns:
        if df[col].isnull().sum() == 0:
            continue
        if col in BINARY_COLS or col in CATEGORICAL_COLS:
            df[col] = df[col].fillna(df[col].mode()[0])
        else:
            df[col] = df[col].fillna(df[col].median())
    missing_after = df.isnull().sum().sum()
    print(f"[INFO] Missing values after imputation: {missing_after}")
    return df


def split_data(df: pd.DataFrame, test_size: float = 0.20, random_state: int = 42):
    """
    Split into features / target and then train / test sets using
    stratified sampling to preserve class balance.
    """
    feature_cols = [c for c in FEATURE_COLS if c in df.columns]
    X = df[feature_cols].copy()
    y = df[TARGET_COL].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    print(f"[INFO] Train set: {X_train.shape[0]} | Test set: {X_test.shape[0]}")
    print(f"[INFO] Train class balance – 0: {(y_train==0).sum()}, 1: {(y_train==1).sum()}")
    print(f"[INFO] Test  class balance – 0: {(y_test==0).sum()},  1: {(y_test==1).sum()}")
    return X_train, X_test, y_train, y_test


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """
    Apply StandardScaler to continuous features.
    Returns scaled DataFrames and the fitted scaler.
    """
    scaler = StandardScaler()
    cont = [c for c in CONTINUOUS_COLS if c in X_train.columns]

    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    X_train_scaled[cont] = scaler.fit_transform(X_train[cont])
    X_test_scaled[cont] = scaler.transform(X_test[cont])

    return X_train_scaled, X_test_scaled, scaler


def preprocess_pipeline(data_path: str):
    """
    Full preprocessing pipeline.  Returns unscaled AND scaled splits
    (tree models work on unscaled data; scaling kept for completeness).
    """
    df = load_data(data_path)
    df = validate_data(df)
    df = handle_missing_values(df)

    X_train, X_test, y_train, y_test = split_data(df)
    X_train_sc, X_test_sc, scaler = scale_features(X_train, X_test)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "X_train_scaled": X_train_sc,
        "X_test_scaled": X_test_sc,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "df_clean": df,
    }


# ── Quick self‑test ────────────────────────────────────────────────
if __name__ == "__main__":
    import os
    data_path = os.path.join(os.path.dirname(__file__), "..", "data",
                             "unified_heart_disease_dataset_v2.csv")
    result = preprocess_pipeline(data_path)
    print("\n✓ Preprocessing complete.")
    print(f"  Features: {list(result['X_train'].columns)}")
