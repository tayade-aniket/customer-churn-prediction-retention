"""Reusable dataset validation and cleaning utilities for the Telco Churn dataset."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.config import (
    ALLOWED_CATEGORIES,
    ID_COLUMN,
    NUMERIC_BOUNDS,
    NUMERIC_COLUMNS,
    REQUIRED_COLUMNS,
    TARGET_COLUMN,
    VALID_TARGET_VALUES,
)


@dataclass
class ValidationReport:
    """Structured summary of data quality checks performed on a dataset."""

    is_valid: bool
    row_count: int
    column_count: int
    missing_required_columns: List[str] = field(default_factory=list)
    extra_columns: List[str] = field(default_factory=list)
    dtypes: Dict[str, str] = field(default_factory=dict)
    raw_missing_counts: Dict[str, int] = field(default_factory=dict)
    blank_string_counts: Dict[str, int] = field(default_factory=dict)
    invalid_numeric_counts: Dict[str, int] = field(default_factory=dict)
    out_of_range_numeric_counts: Dict[str, int] = field(default_factory=dict)
    total_charges_coercion_details: List[Dict[str, Any]] = field(default_factory=list)
    duplicate_full_rows: int = 0
    duplicate_customer_ids: int = 0
    duplicate_feature_rows_excluding_id: int = 0
    unique_customer_ids: int = 0
    unexpected_categories: Dict[str, List[str]] = field(default_factory=dict)
    invalid_target_values: List[str] = field(default_factory=list)
    target_distribution: Dict[str, int] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    transformations_applied: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert the validation report to a JSON-serializable dictionary."""
        return asdict(self)


def load_raw_data(path: Path) -> pd.DataFrame:
    """Load the raw CSV file without silently coercing types or dropping rows."""
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. "
            "Place WA_Fn-UseC_-Telco-Customer-Churn.csv in data/raw/."
        )
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def standardize_raw_types(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Convert raw string columns into proper numeric/categorical types safely.

    Does NOT drop any rows. Reports exactly which rows had blank or non-numeric
    values (notably `TotalCharges` for customers with `tenure == 0`).
    """
    cleaned = df.copy()
    details: Dict[str, Any] = {
        "blank_string_counts": {},
        "invalid_numeric_counts": {},
        "total_charges_coercion_details": [],
        "transformations": [],
    }

    # Trim whitespace around string values without destroying blanks
    for col in cleaned.columns:
        if cleaned[col].dtype == object or pd.api.types.is_string_dtype(cleaned[col]):
            stripped = cleaned[col].astype(str).str.strip()
            blank_mask = stripped == ""
            blank_count = int(blank_mask.sum())
            if blank_count > 0:
                details["blank_string_counts"][col] = blank_count
            cleaned[col] = stripped.replace("", np.nan)

    # Convert numeric columns and record coercion failures
    for col in NUMERIC_COLUMNS:
        if col not in cleaned.columns:
            continue
        original_series = cleaned[col].copy()
        numeric_series = pd.to_numeric(original_series, errors="coerce")
        non_null_before = original_series.notna()
        coerced_to_na = non_null_before & numeric_series.isna()
        invalid_count = int(coerced_to_na.sum())
        if invalid_count > 0:
            details["invalid_numeric_counts"][col] = invalid_count
        cleaned[col] = numeric_series

        if col == "TotalCharges":
            affected_mask = original_series.isna() | coerced_to_na
            affected_count = int(affected_mask.sum())
            if affected_count > 0:
                sample_cols = [
                    c for c in [ID_COLUMN, "tenure", "MonthlyCharges", "TotalCharges", TARGET_COLUMN]
                    if c in df.columns
                ]
                affected_rows = df.loc[affected_mask, sample_cols].copy()
                affected_rows["original_TotalCharges"] = df.loc[affected_mask, "TotalCharges"].values
                details["total_charges_coercion_details"] = affected_rows.to_dict(orient="records")
                details["transformations"].append(
                    f"Coerced {affected_count} blank/non-numeric value(s) in 'TotalCharges' to NaN "
                    "(retained all rows; imputed downstream inside the training Pipeline)."
                )

    # Ensure SeniorCitizen is consistently represented as "0" / "1" string categories
    if "SeniorCitizen" in cleaned.columns:
        cleaned["SeniorCitizen"] = (
            cleaned["SeniorCitizen"]
            .astype(str)
            .str.replace(r"\.0$", "", regex=True)
            .replace("nan", np.nan)
        )
        details["transformations"].append(
            "Normalized 'SeniorCitizen' to categorical string values ('0', '1') for consistent encoding."
        )

    return cleaned, details


def validate_dataset(
    df_raw: pd.DataFrame,
    require_target: bool = True,
) -> Tuple[ValidationReport, pd.DataFrame]:
    """Run comprehensive data validation checks and return (report, typed_df).

    Args:
        df_raw: Raw DataFrame (recommended loaded with dtype=str, keep_default_na=False).
        require_target: Whether the target column (`Churn`) must be present and valid.

    Returns:
        A tuple of `(ValidationReport, standardized_DataFrame)`.
    """
    errors: List[str] = []
    warnings: List[str] = []

    required = list(REQUIRED_COLUMNS)
    if not require_target and TARGET_COLUMN in required:
        required.remove(TARGET_COLUMN)

    missing_required = [c for c in required if c not in df_raw.columns]
    extra_cols = [c for c in df_raw.columns if c not in REQUIRED_COLUMNS]

    if missing_required:
        errors.append(f"Missing required column(s): {missing_required}")

    # Standardize types while preserving every row
    df_typed, conv_details = standardize_raw_types(df_raw)

    # Raw missing counts (after converting empty/whitespace strings to NaN)
    raw_missing_counts = {
        col: int(count) for col, count in df_typed.isna().sum().items() if count > 0
    }
    for col, count in raw_missing_counts.items():
        warnings.append(f"Column '{col}' has {count} missing value(s) after type standardization.")

    # Numeric range checks
    out_of_range: Dict[str, int] = {}
    for col, bounds in NUMERIC_BOUNDS.items():
        if col not in df_typed.columns:
            continue
        series = df_typed[col].dropna()
        bad = (series < bounds["min"]) | (series > bounds["max"])
        bad_count = int(bad.sum())
        if bad_count > 0:
            out_of_range[col] = bad_count
            errors.append(
                f"Column '{col}' has {bad_count} value(s) outside expected range "
                f"[{bounds['min']}, {bounds['max']}]."
            )

    # Duplicate checks
    dup_full_rows = int(df_typed.duplicated().sum())
    dup_ids = 0
    unique_ids = 0
    if ID_COLUMN in df_typed.columns:
        unique_ids = int(df_typed[ID_COLUMN].nunique(dropna=True))
        dup_ids = int(df_typed[ID_COLUMN].duplicated(keep=False).sum())
        if dup_ids > 0:
            errors.append(f"Found {dup_ids} row(s) with duplicate '{ID_COLUMN}' values.")

    feature_cols_present = [c for c in df_typed.columns if c not in [ID_COLUMN, TARGET_COLUMN]]
    dup_feature_rows = int(df_typed.duplicated(subset=feature_cols_present, keep=False).sum())
    if dup_feature_rows > 0:
        warnings.append(
            f"Found {dup_feature_rows} row(s) sharing identical feature values (excluding '{ID_COLUMN}'). "
            "Investigate for potential near-duplicate leakage across train/test splits."
        )

    # Categorical value checks
    unexpected_categories: Dict[str, List[str]] = {}
    for col, allowed in ALLOWED_CATEGORIES.items():
        if col not in df_typed.columns:
            continue
        observed = set(df_typed[col].dropna().astype(str).unique())
        unexpected = sorted(observed - set(allowed))
        if unexpected:
            unexpected_categories[col] = unexpected
            errors.append(f"Column '{col}' contains unexpected categories: {unexpected}")

    # Target checks
    invalid_target_values: List[str] = []
    target_distribution: Dict[str, int] = {}
    if require_target and TARGET_COLUMN in df_typed.columns:
        observed_targets = set(df_typed[TARGET_COLUMN].dropna().astype(str).unique())
        invalid_target_values = sorted(observed_targets - set(VALID_TARGET_VALUES))
        if invalid_target_values:
            errors.append(
                f"Target column '{TARGET_COLUMN}' has invalid values: {invalid_target_values}. "
                f"Expected {VALID_TARGET_VALUES}."
            )
        if df_typed[TARGET_COLUMN].isna().any():
            na_target = int(df_typed[TARGET_COLUMN].isna().sum())
            errors.append(f"Target column '{TARGET_COLUMN}' has {na_target} missing value(s).")
        target_distribution = {
            str(k): int(v) for k, v in df_typed[TARGET_COLUMN].value_counts(dropna=False).items()
        }

    # Invalid numeric values trigger errors only if truly non-numeric strings (not blanks)
    for col, count in conv_details["invalid_numeric_counts"].items():
        errors.append(
            f"Column '{col}' had {count} non-numeric string value(s) coerced to NaN."
        )

    dtypes_map = {col: str(dtype) for col, dtype in df_typed.dtypes.items()}

    report = ValidationReport(
        is_valid=len(errors) == 0,
        row_count=int(len(df_typed)),
        column_count=int(len(df_typed.columns)),
        missing_required_columns=missing_required,
        extra_columns=extra_cols,
        dtypes=dtypes_map,
        raw_missing_counts=raw_missing_counts,
        blank_string_counts=conv_details["blank_string_counts"],
        invalid_numeric_counts=conv_details["invalid_numeric_counts"],
        out_of_range_numeric_counts=out_of_range,
        total_charges_coercion_details=conv_details["total_charges_coercion_details"],
        duplicate_full_rows=dup_full_rows,
        duplicate_customer_ids=dup_ids,
        duplicate_feature_rows_excluding_id=dup_feature_rows,
        unique_customer_ids=unique_ids,
        unexpected_categories=unexpected_categories,
        invalid_target_values=invalid_target_values,
        target_distribution=target_distribution,
        errors=errors,
        warnings=warnings,
        transformations_applied=conv_details["transformations"],
    )
    return report, df_typed


def clean_dataset_for_storage(df_typed: pd.DataFrame) -> Tuple[pd.DataFrame, Optional[str]]:
    """Return a clean copy with proper types ready for EDA or pipeline input.

    Missing `TotalCharges` values are intentionally preserved as `NaN` so that
    imputation is fitted strictly inside the Scikit-learn Pipeline on training data only.
    """
    cleaned = df_typed.copy()
    note = (
        "Preserved NaN values in TotalCharges so imputation is performed inside "
        "the Scikit-learn Pipeline (fitted strictly on training folds)."
    )
    return cleaned, note
