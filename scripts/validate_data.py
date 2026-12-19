"""Validate the raw IBM Telco Customer Churn dataset and export a typed copy.

Usage:
    python scripts/validate_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import PROCESSED_DATA_DIR, RAW_DATA_PATH, REPORTS_DIR
from app.utils.validation import clean_dataset_for_storage, load_raw_data, validate_dataset


def main() -> int:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading raw dataset from: {RAW_DATA_PATH}")
    df_raw = load_raw_data(RAW_DATA_PATH)
    report, df_typed = validate_dataset(df_raw, require_target=True)

    print("\n=== DATASET VALIDATION SUMMARY ===")
    print(f"Valid schema/content : {report.is_valid}")
    print(f"Rows                 : {report.row_count}")
    print(f"Columns              : {report.column_count}")
    print(f"Unique customerIDs   : {report.unique_customer_ids}")
    print(f"Duplicate full rows  : {report.duplicate_full_rows}")
    print(f"Duplicate customerID : {report.duplicate_customer_ids}")
    print(f"Duplicate feature rows (excl. ID): {report.duplicate_feature_rows_excluding_id}")
    print(f"Target distribution  : {report.target_distribution}")
    print(f"Blank string counts  : {report.blank_string_counts}")
    print(f"Missing counts (NaN) : {report.raw_missing_counts}")

    if report.total_charges_coercion_details:
        print(
            f"\nAffected 'TotalCharges' rows ({len(report.total_charges_coercion_details)}):"
        )
        for row in report.total_charges_coercion_details[:15]:
            print(f"  - {row}")

    if report.warnings:
        print("\nWarnings:")
        for w in report.warnings:
            print(f"  [WARN] {w}")

    if report.errors:
        print("\nErrors:")
        for e in report.errors:
            print(f"  [ERROR] {e}")

    cleaned_df, storage_note = clean_dataset_for_storage(df_typed)
    cleaned_path = PROCESSED_DATA_DIR / "telco_churn_validated.csv"
    cleaned_df.to_csv(cleaned_path, index=False)

    report_dict = report.to_dict()
    report_dict["storage_note"] = storage_note
    report_path = REPORTS_DIR / "validation_report.json"
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report_dict, fh, indent=2)

    print(f"\nSaved validated dataset to : {cleaned_path}")
    print(f"Saved validation report to : {report_path}")
    return 0 if report.is_valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
