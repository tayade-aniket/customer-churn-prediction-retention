# Data Leakage Audit

**Project:** Customer Churn Prediction & Retention System  
**Dataset:** IBM Telco Customer Churn (`WA_Fn-UseC_-Telco-Customer-Churn.csv`, 7,043 rows, 21 columns)  
**Audit Date:** 2026-12-19  
**Automated Check Output:** `data/processed/leakage_checks.json`

---

## 1. Executive Summary

Every stage of the data preparation, cross-validation, imbalance handling, threshold tuning, and evaluation workflow was audited against the 12 common data leakage risks. No target leakage, identifier leakage, preprocessing leakage, or SMOTE leakage exists in the final pipeline.

One subtle real-world finding was identified and investigated: **73 records (across 33 distinct feature profiles) share identical input feature values despite having unique `customerID`s**, resulting in 13 test rows matching a training feature profile. Detailed inspection confirms these are distinct 1-month-tenure customers subscribed to standard starter plans — 18 of the 33 groups even carry mixed `Churn` outcomes (`Yes` and `No`).

---

## 2. Systematic Leakage Checklist

| # | Leakage Risk | Check Performed | Result | Action Taken |
|---|---|---|---|---|
| 1 | `customerID` used as predictive feature | Checked `FEATURE_COLUMNS` and `prepare_feature_matrix()` | **Safe** (`false`) | `customerID` is retained only for logging, split checks, and API responses; excluded from all pipelines. |
| 2 | Duplicate customer records across train/test | Checked exact full-row duplicates, duplicate `customerID`s, and ID overlap across split | **Safe** (0 duplicate rows, 0 duplicate IDs, 0 overlap) | Verified `customer_id_overlap_train_test == 0`. Also inspected 73 rows sharing identical features (see Section 3). |
| 3 | Target label (`Churn`) inside input features | Checked `FEATURE_COLUMNS` & `prepare_feature_matrix()` | **Safe** (`false`) | `Churn` is split off before building `X` and explicitly dropped by `ColumnTransformer(remainder="drop")`. |
| 4 | Features directly derived from the target | Reviewed all 19 input feature definitions against IBM schema | **Safe** | All features are demographic, account, service, contract, billing, or charge attributes. No post-churn flags exist. |
| 5 | Preprocessing fitted before train/test split | Inspected `scripts/validate_data.py` & `scripts/train_model.py` | **Safe** | `validate_data.py` preserves 11 `TotalCharges` `NaN` values without imputing. `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` live inside the Scikit-learn `Pipeline`. |
| 6 | Scaling performed on full dataset | Inspected `build_preprocessor()` & CV loop | **Safe** | `StandardScaler` is nested inside `ColumnTransformer` and fitted only on each training fold / 80% training set. |
| 7 | Feature selection using test data | Reviewed training workflow | **Safe** | No feature selection was performed on the test set; all 19 validated features were used consistently. |
| 8 | SMOTE applied before splitting | Inspected `build_candidate_models()` | **Safe** | SMOTE uses `imblearn.pipeline.Pipeline` inside `cross_validate()`, so synthetic samples are generated strictly within each CV training fold. |
| 9 | Cross-validation preprocessing leakage | Inspected `cross_validate()` & `cross_val_predict()` | **Safe** | Whole `Pipeline` (preprocessor + optional SMOTE + estimator) is passed to CV, fitting preprocessing afresh on every fold. |
| 10 | Threshold tuning on test data | Inspected `train_model.py` & `evaluate_model.py` | **Safe** | Decision threshold (`0.35`) was selected using **out-of-fold probabilities on training data only** (`train_oof_predictions.csv`). |
| 11 | Repeatedly checking test set during model selection | Enforced separation between `train_model.py` and `evaluate_model.py` | **Safe** | Model selection and hyperparameter choices were decided strictly via 5-fold CV on the 80% train split before running `evaluate_model.py` once. |
| 12 | Post-outcome features / temporal leakage | Reviewed dataset structure and documentation | **Limitation noted** | Static snapshot without timestamps — see Section 4. |

---

## 3. Investigation of Near-Duplicate Feature Profiles

Automated verification flagged:
- **Full-row duplicates (including `customerID`):** `0`
- **Duplicate `customerID`s:** `0` (all 7,043 IDs unique)
- **Rows sharing identical feature values (excluding `customerID` and `Churn`):** `73` rows across `33` unique groups
- **Mixed-label groups (same features, both `Yes` and `No` churn):** `18` of `33` groups
- **Exact feature-row overlap in test set:** `13` of `1,409` test rows (`0.92%`)

Most matching groups are brand-new customers (`tenure = 1`, `Contract = Month-to-month`, `InternetService = No`, `MonthlyCharges ≈ $19.55–$20.45`, `TotalCharges = MonthlyCharges`). For example:
- 6 customers share `(tenure=1, Month-to-month, No internet, MonthlyCharges=20.20, TotalCharges=20.20)` — 3 churned and 3 stayed.

**Conclusion:** These are legitimate distinct customers subscribing to identical starter plans, not copied records leaked across partitions. Keeping a standard stratified 80/20 split preserves the real-world distribution, and the 13-row overlap (`0.92%`) reflects natural plan collisions rather than memorization.

---

## 4. Static Snapshot vs. True Time-Based Prediction

This is a critical conceptual limitation of the IBM Telco dataset:

- **What this dataset actually provides:** A single cross-sectional snapshot of 7,043 customers at one point in time. There are no signup dates, monthly billing histories, or churn timestamps.
- **What true production churn forecasting requires:** Time-ordered event data where features are computed strictly from an **observation window** ending at cutoff date $T$ (e.g., usage, tickets, and payments over the past 90 days), predicting whether the customer cancels during a future **outcome window** $(T, T + 30\text{ days}]$.
- **Why this matters:** Attributes like `tenure` and `TotalCharges` reflect cumulative history up to the snapshot. In production, care must be taken that billing adjustments, cancellation requests, or final-bill flags recorded *after* a customer initiated churn are never fed back into the model.

---

## 5. Final Split Strategy & Missing Value Counts

| Partition | Rows | Actual Churners | Churn Rate | Missing `TotalCharges` (imputed inside Pipeline) |
|---|---:|---:|---:|---:|
| Training (80%, stratified) | 5,634 | 1,495 | 26.54% | 8 |
| Test Holdout (20%, stratified) | 1,409 | 374 | 26.54% | 3 |
| **Total** | **7,043** | **1,869** | **26.54%** | **11** |

- **SHAP background sample:** 200 stratified rows sampled strictly from `X_train` only (`models/shap_background.csv`).
- **All reported metrics** in `reports/experiment_report.md` and `README.md` are produced directly by this leakage-free pipeline.
