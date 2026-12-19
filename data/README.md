# Dataset Information

## Source

- **Dataset:** IBM Telco Customer Churn (`Telco-Customer-Churn.csv` / `WA_Fn-UseC_-Telco-Customer-Churn.csv`)
- **Official IBM Distribution Used:** `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`
- **Kaggle Reference:** https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- **Repository License:** Apache License 2.0 (`IBM/telco-customer-churn-on-icp4d`)
- **Local File:** `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **File Size:** 970,457 bytes
- **SHA-256:** `16320C9C1EC72448DB59AA0A26A0B95401046BEF5D02FD3AEB906448E3055E91`

## Attribution

Sample dataset originally published by **IBM Sample Data Sets** (IBM Cognos Analytics / Cloud Pak for Data tutorials) for educational and benchmarking purposes.

## Important Characteristics & Caveats

1. **Static Snapshot:** This dataset is a single cross-sectional snapshot of 7,043 fictional telecom customers. It does **not** include event timestamps, observation windows, or historical monthly snapshots. Therefore, this project models churn association from available customer attributes rather than forecasting future churn from a true time-ordered sequence.
2. **Known Data Quality Issue (`TotalCharges`):** New customers with `tenure == 0` have blank strings (`" "`) in `TotalCharges`, which appear as missing values after numeric conversion. The exact count and handling are logged by `scripts/validate_data.py` and documented in the preprocessing pipeline.
3. **Identifier Column (`customerID`):** Retained only for record lookup, duplicate detection, and API response echoing. It is strictly excluded from model features to prevent memorization and data leakage.
4. **Processed Outputs:** Files under `data/processed/` are generated deterministically by `scripts/validate_data.py` and `scripts/train_model.py` and are excluded from version control via `.gitignore`.
