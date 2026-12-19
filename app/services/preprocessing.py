"""Reusable preprocessing pipeline and train/test splitting utilities.

All transformations (imputation, scaling, one-hot encoding) are encapsulated
inside a Scikit-learn ColumnTransformer so they are fitted strictly on
training data (or inside each cross-validation fold) to prevent data leakage.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.config import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    ID_COLUMN,
    NUMERIC_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)


def encode_target(target_series: pd.Series) -> np.ndarray:
    """Convert binary churn labels ('Yes'/'No') to integer array (1/0).

    Raises:
        ValueError: If unexpected or missing target values are encountered.
    """
    normalized = target_series.astype(str).str.strip()
    valid_map = {"Yes": 1, "No": 0}
    unknown = set(normalized.unique()) - set(valid_map.keys())
    if unknown:
        raise ValueError(
            f"Invalid target value(s) detected: {sorted(unknown)}. Expected only 'Yes' or 'No'."
        )
    return normalized.map(valid_map).to_numpy(dtype=int)


def prepare_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Select only approved model feature columns and enforce consistent types.

    Explicitly excludes `customerID` and `Churn` so identifier and target leakage
    cannot enter the preprocessing pipeline.
    """
    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature column(s): {missing}")

    X = df[FEATURE_COLUMNS].copy()

    for col in NUMERIC_COLUMNS:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    for col in CATEGORICAL_COLUMNS:
        # Preserve NaN while ensuring consistent string categories (e.g., '0'/'1' for SeniorCitizen)
        series = X[col]
        is_na = series.isna()
        cleaned = series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        cleaned = cleaned.where(~is_na, other=np.nan)
        X[col] = cleaned

    return X


def split_features_and_target(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, np.ndarray, pd.Series]:
    """Split a validated DataFrame into (X, y, customer_ids)."""
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in DataFrame.")
    X = prepare_feature_matrix(df)
    y = encode_target(df[TARGET_COLUMN])
    customer_ids = (
        df[ID_COLUMN].astype(str).reset_index(drop=True)
        if ID_COLUMN in df.columns
        else pd.Series(range(len(df)), name=ID_COLUMN).astype(str)
    )
    return X, y, customer_ids


def create_stratified_split(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, pd.Series, pd.Series]:
    """Create a reproducible stratified train/test split.

    Returns:
        X_train, X_test, y_train, y_test, id_train, id_test
    """
    X, y, customer_ids = split_features_and_target(df)
    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X,
        y,
        customer_ids,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return (
        X_train.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train,
        y_test,
        id_train.reset_index(drop=True),
        id_test.reset_index(drop=True),
    )


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Build a Scikit-learn ColumnTransformer for Telco churn features.

    Args:
        scale_numeric: Whether to apply StandardScaler to numeric features.
            Recommended for linear models (Logistic Regression) and harmless
            for tree models. Keeping it configurable lets us explain when
            scaling matters.

    Returns:
        Unfitted ColumnTransformer instance.
    """
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(steps=numeric_steps)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float64,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_COLUMNS),
            ("cat", categorical_pipeline, CATEGORICAL_COLUMNS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """Return readable output feature names from a fitted ColumnTransformer."""
    return [str(name) for name in preprocessor.get_feature_names_out()]
