# Experiment Report — Customer Churn Prediction & Retention System

**Date:** 2026-12-19  
**Dataset:** IBM Telco Customer Churn (`WA_Fn-UseC_-Telco-Customer-Churn.csv`)  
**Seed / Split:** `RANDOM_STATE = 42`, stratified 80% train (`5,634` rows) / 20% untouched test (`1,409` rows)  
**Cross-Validation:** 5-fold Stratified CV on training data only

> All metrics in this report were produced directly by `scripts/validate_data.py`, `scripts/train_model.py`, and `scripts/evaluate_model.py` (`data/processed/cv_model_comparison.csv`, `data/processed/val_threshold_tuning.csv`, and `data/processed/evaluation_results.json`).

---

## 1. Dataset Details & Validation

- **Source:** Official IBM GitHub sample repository (`IBM/telco-customer-churn-on-icp4d`, Apache License 2.0), matching the Kaggle IBM Telco dataset schema.
- **Rows × Columns:** `7,043 × 21`
- **Unique `customerID`s:** `7,043` (0 duplicate IDs, 0 full-row duplicates)
- **Target Distribution (`Churn`):** `No = 5,174 (73.46%)`, `Yes = 1,869 (26.54%)` (~2.77:1 imbalance)
- **Data Quality Finding (`TotalCharges`):** 11 rows contained blank whitespace strings (`" "`). Inspection confirmed all 11 correspond to `tenure == 0` (new signups without a completed billing cycle) and `Churn == "No"`. All 11 rows were retained and converted to `NaN` for in-pipeline median imputation.
- **Invalid Categories / Out-of-Range Numerics:** None.

---

## 2. Key EDA Findings (Observed Associations)

Full interactive analysis and plots live in `notebooks/01_customer_churn_eda.ipynb`.

- **Contract type:** Month-to-month customers show substantially higher observed churn than one-year and two-year contract customers.
- **Tenure:** Strongly bimodal distribution; churned customers cluster heavily in early tenure (0–6 months).
- **Monthly vs. Total charges:** Churned accounts have higher median monthly charges (overlapping with Fiber optic plans) and lower total charges (driven by shorter tenure). `tenure` and `TotalCharges` are strongly correlated.
- **Payment method:** Electronic check customers exhibit the highest observed churn rate among payment methods.
- **Add-on services:** Customers without `OnlineSecurity` or `TechSupport` churn at notably higher rates in this snapshot.
- **Demographics:** Senior citizens, customers without partners/dependents, and paperless billing customers show elevated observed churn.

*All findings are statistical associations within a static snapshot, not causal claims.*

---

## 3. Preprocessing Pipeline

Built in `app/services/preprocessing.py` with `ColumnTransformer` + `Pipeline`:

- **Excluded columns:** `customerID` (identifier) and `Churn` (target).
- **Numeric features (`tenure`, `MonthlyCharges`, `TotalCharges`):** `SimpleImputer(strategy="median")` → `StandardScaler()`.
- **Categorical features (16 columns, including `SeniorCitizen` normalized to `"0"`/`"1"`):** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")`.
- **Target encoding:** `Yes → 1`, `No → 0`.
- **Artifact persistence:** Fitted preprocessor and estimator are saved together in `models/churn_pipeline.joblib`.

---

## 4. Data Leakage Audit Summary

- No `customerID`, target, preprocessing, scaling, SMOTE, or threshold-tuning leakage.
- 73 rows share identical feature values across 33 distinct groups (18 with mixed `Churn` labels); 13 test rows (`0.92%`) collide with a training feature profile — verified to be distinct 1-month-tenure starter plans.
- Full details: `reports/data_leakage_audit.md`.

---

## 5. Model Comparison & Class Imbalance Handling (5-Fold Stratified CV — Train Only)

| Model / Imbalance Strategy | CV ROC-AUC (± std) | CV PR-AUC (± std) | CV F1 (@0.50) | CV Precision (@0.50) | CV Recall (@0.50) | CV Brier Score | Fit Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| LogReg (Baseline) | 0.8461 (±0.0125) | 0.6614 (±0.0193) | 0.5930 | 0.6547 | 0.5431 | 0.1351 | 1.09 |
| LogReg (Class Weight Balanced) | 0.8460 (±0.0124) | 0.6600 (±0.0195) | 0.6286 | 0.5174 | 0.8013 | 0.1653 | 1.35 |
| LogReg (SMOTE in CV) | 0.8448 (±0.0132) | 0.6572 (±0.0228) | 0.6305 | 0.5258 | 0.7880 | 0.1624 | 1.38 |
| Random Forest (Balanced) | 0.8476 (±0.0091) | 0.6610 (±0.0196) | 0.6346 | 0.5519 | 0.7472 | 0.1515 | 12.98 |
| **XGBoost (Original)** | **0.8496 (±0.0106)** | **0.6709 (±0.0178)** | 0.5880 | 0.6652 | 0.5271 | **0.1336** | 5.06 |
| XGBoost (Weighted) | 0.8481 (±0.0111) | 0.6694 (±0.0196) | 0.6303 | 0.5198 | 0.8007 | 0.1608 | 4.99 |

### Key Imbalance Takeaway
- **SMOTE did NOT improve ranking performance:** `LogReg (SMOTE in CV)` achieved slightly lower ROC-AUC (`0.8448` vs `0.8461`) and PR-AUC (`0.6572` vs `0.6614`) than the unmodified baseline, while **worsening probability calibration** (Brier `0.1624` vs `0.1351`).
- **Class weighting** (`class_weight="balanced"` and `scale_pos_weight`) raised recall at the default 0.50 threshold simply by shifting predicted probabilities upward — again harming Brier score (`0.1608–0.1653`) without improving ROC-AUC or PR-AUC.
- **Better approach:** Keep the **original class distribution** (`XGBoost (Original)`) so predicted probabilities remain well-calibrated, and adjust the **decision threshold** explicitly for business recall/precision trade-offs.

---

## 6. Threshold Tuning (Out-of-Fold Training Data Only)

| Threshold | Accuracy | Precision | Recall | F1 | TP | FP | FN | TN | Flagged Customers (%) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.7444 | 0.5115 | 0.8214 | 0.6304 | 1,228 | 1,173 | 267 | 2,966 | 2,401 (42.62%) |
| 0.30 | 0.7654 | 0.5409 | 0.7659 | 0.6340 | 1,145 | 972 | 350 | 3,167 | 2,117 (37.58%) |
| **0.35** | **0.7838** | **0.5749** | **0.7110** | **0.6358** | **1,063** | **786** | **432** | **3,353** | **1,849 (32.82%)** |
| 0.40 | 0.7998 | 0.6158 | 0.6528 | 0.6338 | 976 | 609 | 519 | 3,530 | 1,585 (28.13%) |
| 0.45 | 0.8049 | 0.6452 | 0.5886 | 0.6156 | 880 | 484 | 615 | 3,655 | 1,364 (24.21%) |
| 0.50 | 0.8040 | 0.6650 | 0.5271 | 0.5881 | 788 | 397 | 707 | 3,742 | 1,185 (21.03%) |
| 0.55 | 0.8024 | 0.6925 | 0.4595 | 0.5525 | 687 | 305 | 808 | 3,834 | 992 (17.61%) |
| 0.60 | 0.7993 | 0.7225 | 0.3953 | 0.5110 | 591 | 227 | 904 | 3,912 | 818 (14.52%) |
| 0.65 | 0.7898 | 0.7449 | 0.3164 | 0.4441 | 473 | 162 | 1,022 | 3,977 | 635 (11.27%) |
| 0.70 | 0.7813 | 0.7768 | 0.2468 | 0.3746 | 369 | 106 | 1,126 | 4,033 | 475 (8.43%) |

**Selected threshold:** **`0.35`** — maximizes validation F1 (`0.6358`) while capturing `71.1%` of actual churners (vs `52.7%` at 0.50) and flagging `32.8%` of customers.

---

## 7. Final Untouched Test Set Results (`n = 1,409`; `374` Actual Churners)

| Model / Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LogReg Baseline @ 0.50 | 0.8055 | 0.6572 | 0.5588 | 0.6040 | 0.8419 | 0.6338 | 0.1381 | 926 | 109 | 165 | 209 |
| XGBoost (Original) @ 0.50 | 0.8077 | 0.6700 | 0.5428 | 0.5997 | 0.8474 | 0.6678 | 0.1345 | 935 | 100 | 171 | 203 |
| **XGBoost (Original) @ 0.35** | **0.7771** | **0.5630** | **0.7166** | **0.6306** | **0.8474** | **0.6678** | **0.1345** | **827** | **208** | **106** | **268** |

![Model Evaluation Curves](figures/model_evaluation_curves.png)

![Confusion Matrix Comparison](figures/confusion_matrix.png)

### Probability Quality & Calibration
The `XGBoost (Original)` model achieves a test **Brier score of `0.1345`** (slightly better than Logistic Regression's `0.1381`). Its calibration curve tracks the diagonal closely across low, medium, and high probability bins, meaning predicted probabilities provide reasonably calibrated group-level risk estimates — though individual probabilities still carry uncertainty.

---

## 8. Test-Set Risk Segmentation (`Low < 0.35` | `Medium 0.35–0.60` | `High ≥ 0.60`)

| Risk Tier | Customers | Share | Actual Churners | Observed Churn Rate |
|---|---:|---:|---:|---:|
| Low | 933 | 66.2% | 106 | **11.36%** |
| Medium | 284 | 20.2% | 126 | **44.37%** |
| High | 192 | 13.6% | 142 | **73.96%** |

**Business interpretation (no invented dollar savings):**
- On the 1,409-customer test set, flagging `p ≥ 0.35` (`Medium + High`, 476 customers = 33.8%) captures **268 of 374 actual churners (71.7% recall)** while generating **208 false positives**.
- If outreach capacity is severely constrained, prioritizing only the **High Risk** tier (`192` customers, `13.6%` of base) yields a segment where **nearly 3 in 4 customers (74.0%)** actually churned.
- Measuring actual financial impact or retention lift requires a controlled retention A/B experiment — this project intentionally does **not** fabricate revenue savings.

---

## 9. SHAP Explainability (Top 10 Global Features — Held-Out Test Sample)

| Rank | Feature | Mean `\|SHAP\|` |
|---:|---|---:|
| 1 | `Contract_Month-to-month` | 0.62719 |
| 2 | `tenure` | 0.46653 |
| 3 | `OnlineSecurity_No` | 0.26608 |
| 4 | `MonthlyCharges` | 0.25462 |
| 5 | `InternetService_Fiber optic` | 0.20280 |
| 6 | `TechSupport_No` | 0.17640 |
| 7 | `PaymentMethod_Electronic check` | 0.15814 |
| 8 | `TotalCharges` | 0.14822 |
| 9 | `Contract_Two year` | 0.14529 |
| 10 | `MultipleLines_No` | 0.11764 |

![SHAP Summary Plot](figures/shap_summary.png)

![SHAP Individual Example](figures/shap_individual_example.png)

*Interpretation note:* SHAP measures how each encoded feature pushes the model's log-odds output up or down relative to the training baseline. It does **not** prove causation (for example, changing a customer's billing method alone may not reduce churn without addressing underlying price/service satisfaction).

---

## 10. Limitations & Final Recommendation

### Limitations
1. Static snapshot without temporal ordering or observation/outcome windows.
2. Fictional IBM sample dataset (~7k rows); external real-world telecom distributions may differ.
3. No customer lifetime value, support ticket volume, outage logs, or usage drop-off metrics.
4. No causal inference or uplift modeling (identifying *persuadable* customers vs sure-leavers).

### Final Recommendation
Deploy **`XGBoost (Original)`** (fitted `ColumnTransformer` + `XGBClassifier` saved in `models/churn_pipeline.joblib`) with decision threshold **`0.35`** and configurable risk tiers (`0.35` / `0.60`). Compared to the Logistic Regression baseline, it improves test PR-AUC by `+0.034` (`0.6338 → 0.6678`), test ROC-AUC (`0.8419 → 0.8474`), and Brier score (`0.1381 → 0.1345`), while remaining fast and fully explainable with `shap.TreeExplainer`. Keep the Logistic Regression baseline artifact (`models/baseline_logreg_pipeline.joblib`) documented as a transparent benchmark.
