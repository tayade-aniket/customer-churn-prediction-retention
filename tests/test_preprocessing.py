"""Unit tests for dataset validation and preprocessing pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.config import FEATURE_COLUMNS, ID_COLUMN, RAW_DATA_PATH, TARGET_COLUMN
from app.services.preprocessing import (
    build_preprocessor,
    create_stratified_split,
    encode_target,
    get_feature_names,
    prepare_feature_matrix,
)
from app.utils.validation import load_raw_data, validate_dataset


def _make_sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "customerID": "C001",
                "gender": "Female",
                "SeniorCitizen": "0",
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": "1",
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": "85.5",
                "TotalCharges": "85.5",
                "Churn": "Yes",
            },
            {
                "customerID": "C002",
                "gender": "Male",
                "SeniorCitizen": "1",
                "Partner": "No",
                "Dependents": "No",
                "tenure": "0",
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "Yes",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Two year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Mailed check",
                "MonthlyCharges": "55.0",
                "TotalCharges": " ",  # Known blank edge case
                "Churn": "No",
            },
        ]
    )


def test_validate_dataset_handles_blank_total_charges_without_dropping() -> None:
    df_raw = _make_sample_df()
    report, df_typed = validate_dataset(df_raw, require_target=True)

    assert report.is_valid is True
    assert report.row_count == 2
    assert len(df_typed) == 2  # Never silently dropped
    assert report.blank_string_counts.get("TotalCharges") == 1
    assert df_typed["TotalCharges"].isna().sum() == 1
    assert len(report.total_charges_coercion_details) == 1


def test_validate_dataset_flags_invalid_category_and_target() -> None:
    df_raw = _make_sample_df()
    df_raw.loc[0, "Contract"] = "Lifetime"
    df_raw.loc[1, "Churn"] = "Maybe"

    report, _ = validate_dataset(df_raw, require_target=True)
    assert report.is_valid is False
    assert "Contract" in report.unexpected_categories
    assert "Maybe" in report.invalid_target_values


def test_prepare_feature_matrix_excludes_id_and_target() -> None:
    df_raw = _make_sample_df()
    _, df_typed = validate_dataset(df_raw, require_target=True)
    X = prepare_feature_matrix(df_typed)

    assert ID_COLUMN not in X.columns
    assert TARGET_COLUMN not in X.columns
    assert list(X.columns) == FEATURE_COLUMNS


def test_encode_target_valid_and_invalid() -> None:
    encoded = encode_target(pd.Series(["Yes", "No", "Yes"]))
    np.testing.assert_array_equal(encoded, np.array([1, 0, 1]))

    with pytest.raises(ValueError, match="Invalid target value"):
        encode_target(pd.Series(["Yes", "Unknown"]))


def test_preprocessor_imputes_missing_and_handles_unknown_categories() -> None:
    df_raw = _make_sample_df()
    _, df_typed = validate_dataset(df_raw, require_target=True)
    X = prepare_feature_matrix(df_typed)

    preprocessor = build_preprocessor(scale_numeric=True)
    transformed = preprocessor.fit_transform(X)
    names = get_feature_names(preprocessor)

    assert transformed.shape[0] == 2
    assert transformed.shape[1] == len(names)
    assert not np.isnan(transformed).any()

    # Unknown category at transform time must not crash
    X_new = X.iloc[[0]].copy()
    X_new["PaymentMethod"] = "Crypto wallet"
    X_new["TotalCharges"] = np.nan
    transformed_new = preprocessor.transform(X_new)
    assert transformed_new.shape == (1, len(names))
    assert not np.isnan(transformed_new).any()


@pytest.mark.skipif(not RAW_DATA_PATH.exists(), reason="Raw dataset not present")
def test_stratified_split_preserves_ratio_and_has_no_id_overlap() -> None:
    df_raw = load_raw_data(RAW_DATA_PATH)
    report, df_typed = validate_dataset(df_raw, require_target=True)
    assert report.is_valid is True

    X_train, X_test, y_train, y_test, id_train, id_test = create_stratified_split(df_typed)
    assert len(X_train) + len(X_test) == len(df_typed)
    assert len(set(id_train).intersection(set(id_test))) == 0
    assert abs(y_train.mean() - y_test.mean()) < 0.01
