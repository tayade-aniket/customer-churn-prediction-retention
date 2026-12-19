# Customer Churn Prediction & Retention System

An end-to-end applied machine learning project built on the **IBM Telco Customer Churn** dataset. It validates raw customer records, audits for data leakage, trains and compares classification models with honest cross-validation and imbalance handling, tunes the decision threshold for business trade-offs, explains predictions using **SHAP**, serves predictions through a **FastAPI** backend, and visualizes customer risk in an interactive **Streamlit** dashboard.

> **Important Framing:** All predictions are **risk estimates** derived from a static snapshot of historical customer attributes — not guaranteed customer behavior or proof of causation.

---

## Business Problem

A subscription-based business wants to identify customers who are more likely to discontinue their service so retention teams can prioritize outreach and investigate churn drivers. Simply outputting a binary label is not enough; stakeholders need to know:

- Which customers have an elevated estimated churn probability?
- Which customer attributes most strongly influence the model's risk estimate?
- How well-calibrated and reliable are the predicted probabilities?
- How do we trade off catching more actual churners (recall) against generating unnecessary alerts (false positives)?

---

## Project Objective

1. Load and validate raw customer data without silently dropping malformed rows.
2. Perform structured EDA focused on observed associations (avoiding causal overclaims).
3. Build a reproducible, leakage-free Scikit-learn `ColumnTransformer` + `Pipeline`.
4. Establish a **Logistic Regression** baseline before comparing **Random Forest** and **XGBoost**.
5. Test class-imbalance strategies (**original distribution**, **class weighting**, and **SMOTE strictly inside CV folds**).
6. Tune the classification threshold using **out-of-fold training data only**.
7. Evaluate probability quality (**Brier score** and **calibration curve**).
8. Explain global and individual predictions with **SHAP**.
9. Serve validated predictions via **FastAPI** (`/health`, `/model-info`, `/predict`, `/predict/batch`).
10. Provide a multi-page **Streamlit + Plotly** analytics dashboard.

---

## System Architecture

```mermaid
flowchart LR
    A["Raw CSV<br/>(IBM Telco Churn)"] --> B["Validation Module<br/>(app/utils/validation.py)"]
    B --> C["Stratified 80/20 Split<br/>(Train / Untouched Test)"]
    C --> D["Scikit-learn Pipeline<br/>(Imputer + Scaler + OneHotEncoder)"]
    D --> E["5-Fold Stratified CV<br/>(LogReg / RF / XGBoost + Imbalance)"]
    E --> F["OOF Threshold Tuning<br/>(Train Data Only)"]
    F --> G["Saved Artifact<br/>(models/churn_pipeline.joblib)"]
    G --> H["SHAP Explainer<br/>(TreeExplainer / LinearExplainer)"]
    G --> I["FastAPI Backend<br/>(/health, /model-info, /predict, /predict/batch)"]
    G --> J["Streamlit Dashboard<br/>(6 Interactive Pages)"]
    H --> I
    H --> J
    I --> J
```

---

## Key Features

- **Reusable Data Validation (`app/utils/validation.py`):** Loads CSVs as strings first to catch blank whitespace (`TotalCharges`), unexpected categories, duplicate IDs, duplicate feature profiles, and out-of-range numerics.
- **Leakage-Free Pipelines (`app/services/preprocessing.py`):** Excludes `customerID` and `Churn`; fits imputation, scaling, and one-hot encoding strictly inside training folds.
- **Honest Model & Imbalance Comparison (`scripts/train_model.py`):** Compares 6 candidate pipelines on identical 5-fold stratified CV splits.
- **Probability Quality & Threshold Tuning (`app/services/evaluation.py`):** Tracks ROC-AUC, PR-AUC, F1, Precision, Recall, Brier score, and reliability diagrams; tunes the decision threshold strictly on training out-of-fold probabilities.
- **SHAP Explainability (`app/services/explainability.py`):** Provides global feature importance, beeswarm summary plots, and per-customer feature contribution breakdowns.
- **Configurable Risk Tiers:** Separates raw **model probability**, **decision threshold** (`0.35`), and **risk category** (`Low < 0.35`, `Medium 0.35–0.60`, `High ≥ 0.60`).
- **FastAPI Backend (`app/main.py`, `app/api/predictions.py`):** Pydantic-validated single and batch endpoints with readable `422` validation errors and optional `?explain=true` SHAP factors.
- **6-Page Streamlit Dashboard (`frontend/`):** Overview, Customer Explorer, Churn Prediction, Risk Segmentation, Explainability, and Model Evaluation.

---

## Technology Stack

| Layer | Tools |
|---|---|
| Data Analysis | Python 3.12, Pandas, NumPy, Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost, Imbalanced-learn, Joblib |
| Explainable AI | SHAP |
| Backend API | FastAPI, Pydantic, Uvicorn |
| Frontend Dashboard | Streamlit, Plotly |
| Notebooks & Testing | Jupyter Notebook, nbconvert, Pytest |

---

## Dataset Source & License

- **Dataset:** IBM Telco Customer Churn (`Telco-Customer-Churn.csv` / `WA_Fn-UseC_-Telco-Customer-Churn.csv`)
- **Official Source Used:** `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`
- **Kaggle Reference:** https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- **Repository License:** Apache License 2.0 (`IBM/telco-customer-churn-on-icp4d`)
- **Size:** `7,043` rows × `21` columns (`5,174` No / `1,869` Yes → **26.54% churn**)
- **SHA-256:** `16320C9C1EC72448DB59AA0A26A0B95401046BEF5D02FD3AEB906448E3055E91`

See [`data/README.md`](data/README.md) for full caveats and attribution.

---

## EDA Findings

All explorations and charts are executed inside [`notebooks/01_customer_churn_eda.ipynb`](notebooks/01_customer_churn_eda.ipynb):

- **11 blank `TotalCharges` rows** correspond to `tenure == 0` (new customers who have not completed a billing cycle yet) and `Churn == "No"`. All 11 rows were retained and imputed downstream inside the training pipeline.
- **Contract type:** Month-to-month contracts show substantially higher observed churn than one-year and two-year contracts.
- **Tenure:** Strongly bimodal; shorter-tenure customers (0–6 months) account for a large share of churn.
- **MonthlyCharges & TotalCharges:** Churned customers tend to have higher monthly charges and shorter tenure; `tenure` and `TotalCharges` are strongly positively correlated.
- **PaymentMethod & InternetService:** Electronic check users and Fiber optic customers exhibit elevated observed churn rates.
- **Support add-ons:** Customers without `OnlineSecurity` or `TechSupport` churn at higher rates in this snapshot.

---

## Data Preprocessing & Feature Preparation

- **Excluded:** `customerID` (identifier) and `Churn` (target).
- **Numeric (`tenure`, `MonthlyCharges`, `TotalCharges`):** `SimpleImputer(strategy="median")` → `StandardScaler()`.
- **Categorical (16 features, with `SeniorCitizen` normalized to `"0"`/`"1"`):** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")`.
- **Feature Engineering:** Kept intentionally clean and minimal — raw validated attributes with standardized types and one-hot encoding — so every feature remains easy to interpret and explain in interviews.

---

## Data Leakage Audit

Full audit documented in [`reports/data_leakage_audit.md`](reports/data_leakage_audit.md) with automated checks saved to `data/processed/leakage_checks.json`.

- **Verified safe:** `customerID` excluded, `Churn` excluded, zero ID overlap across train/test, imputation/scaling/encoding fitted strictly inside CV folds, SMOTE applied inside `imblearn.pipeline.Pipeline`, threshold tuned on training OOF probabilities only, and test set touched once at the end.
- **Real-world finding:** `73` rows (across `33` unique feature profiles) share identical feature values despite distinct `customerID`s; `13` test rows (`0.92%`) match a training profile. Inspection showed `18` of those `33` groups contain *mixed* `Churn` labels — confirming they are distinct 1-month-tenure starter-plan customers rather than duplicated records.
- **Temporal caveat:** This dataset is a static cross-sectional snapshot, not a time-ordered event log with observation/outcome windows.

---

## Model Comparison & Class Imbalance Analysis (5-Fold Stratified CV — Train Only)

| Model / Imbalance Strategy | CV ROC-AUC (± std) | CV PR-AUC (± std) | CV F1 (@0.50) | CV Precision (@0.50) | CV Recall (@0.50) | CV Brier Score | Fit Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| LogReg (Baseline) | 0.8461 (±0.0125) | 0.6614 (±0.0193) | 0.5930 | 0.6547 | 0.5431 | 0.1351 | 1.09 |
| LogReg (Class Weight Balanced) | 0.8460 (±0.0124) | 0.6600 (±0.0195) | 0.6286 | 0.5174 | 0.8013 | 0.1653 | 1.35 |
| LogReg (SMOTE in CV) | 0.8448 (±0.0132) | 0.6572 (±0.0228) | 0.6305 | 0.5258 | 0.7880 | 0.1624 | 1.38 |
| Random Forest (Balanced) | 0.8476 (±0.0091) | 0.6610 (±0.0196) | 0.6346 | 0.5519 | 0.7472 | 0.1515 | 12.98 |
| **XGBoost (Original)** | **0.8496 (±0.0106)** | **0.6709 (±0.0178)** | 0.5880 | 0.6652 | 0.5271 | **0.1336** | 5.06 |
| XGBoost (Weighted) | 0.8481 (±0.0111) | 0.6694 (±0.0196) | 0.6303 | 0.5198 | 0.8007 | 0.1608 | 4.99 |

**Takeaway:** Neither **SMOTE** nor **class weighting** improved ROC-AUC or PR-AUC, and both degraded probability calibration (Brier jumped from `0.135` to `0.161–0.165`). Keeping the original class distribution in **`XGBoost (Original)`** gave the strongest ranking and calibration, while lowering the decision threshold explicitly controls recall vs. false alarms.

---

## Threshold Tuning (Out-of-Fold Training Data Only)

Selected threshold: **`0.35`** (maximizes validation F1 while keeping recall ≥ 65%).

| Threshold | Precision | Recall | F1 | FP | FN | Flagged (%) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.30 | 0.5409 | 0.7659 | 0.6340 | 972 | 350 | 37.58% |
| **0.35** | **0.5749** | **0.7110** | **0.6358** | **786** | **432** | **32.82%** |
| 0.40 | 0.6158 | 0.6528 | 0.6338 | 609 | 519 | 28.13% |
| 0.50 | 0.6650 | 0.5271 | 0.5881 | 397 | 707 | 21.03% |
| 0.60 | 0.7225 | 0.3953 | 0.5110 | 227 | 904 | 14.52% |

---

## Final Untouched Test Set Results (`n = 1,409`, `374` Actual Churners)

| Model / Setting | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| LogReg Baseline @ 0.50 | 0.8055 | 0.6572 | 0.5588 | 0.6040 | 0.8419 | 0.6338 | 0.1381 |
| XGBoost (Original) @ 0.50 | 0.8077 | 0.6700 | 0.5428 | 0.5997 | 0.8474 | 0.6678 | 0.1345 |
| **XGBoost (Original) @ 0.35** | **0.7771** | **0.5630** | **0.7166** | **0.6306** | **0.8474** | **0.6678** | **0.1345** |

### Confusion Matrix at Tuned Threshold (`0.35`)
- **True Negatives (TN):** `827`
- **False Positives (FP):** `208`
- **False Negatives (FN):** `106`
- **True Positives (TP):** `268` (`268 / 374 = 71.7%` of actual churners identified)

### Risk Tiers on Test Set (`Low < 0.35` | `Medium 0.35–0.60` | `High ≥ 0.60`)
| Risk Tier | Customers | Actual Churners | Observed Churn Rate |
|---|---:|---:|---:|
| Low | 933 (66.2%) | 106 | **11.36%** |
| Medium | 284 (20.2%) | 126 | **44.37%** |
| High | 192 (13.6%) | 142 | **73.96%** |

---

## Visual Results

### Live Streamlit Dashboard (Overview)
![Streamlit Overview Dashboard](screenshots/dashboard_overview.png)

### Evaluation Curves (ROC, Precision-Recall, Calibration)
![Model Evaluation Curves](reports/figures/model_evaluation_curves.png)

### Confusion Matrix Comparison
![Confusion Matrix Comparison](reports/figures/confusion_matrix.png)

### SHAP Explainability
![SHAP Summary Plot](reports/figures/shap_summary.png)

Top global features on the held-out test sample (by mean `|SHAP|`): `Contract_Month-to-month` (`0.627`), `tenure` (`0.467`), `OnlineSecurity_No` (`0.266`), `MonthlyCharges` (`0.255`), `InternetService_Fiber optic` (`0.203`), `TechSupport_No` (`0.176`), `PaymentMethod_Electronic check` (`0.158`).

![SHAP Individual Example](reports/figures/shap_individual_example.png)

*Note: SHAP values describe model output contributions, not causal effects.*

---

## API Documentation

Start the FastAPI backend: `uvicorn app.main:app --host 127.0.0.1 --port 8000` (interactive docs at `http://127.0.0.1:8000/docs`).

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service status and whether the trained pipeline is loaded |
| `GET` | `/model-info` | Model name, thresholds, feature list, excluded columns, and test/CV metrics |
| `POST` | `/predict?explain=true` | Single-customer churn risk estimate (+ optional top 5 SHAP factors) |
| `POST` | `/predict/batch` | Batch scoring for 1 to 1,000 customers with risk-tier summary |

Example request format:
```json
{
  "customerID": "CUST001",
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "No",
  "Dependents": "No",
  "tenure": 3,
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
  "MonthlyCharges": 85.5,
  "TotalCharges": 256.5
}
```

Example response shape (values vary based on the trained model):
```json
{
  "customer_id": "CUST001",
  "churn_probability": "<float 0..1>",
  "risk_category": "Low | Medium | High",
  "predicted_churn": true,
  "decision_threshold": 0.35,
  "disclaimer": "Risk estimate based on historical attributes, not a guarantee of customer behavior."
}
```

---

## Dashboard Walkthrough

Start the dashboard: `streamlit run frontend/streamlit_app.py --server.port 8501`.

1. **Overview** — KPI cards (customers, churn rate, high-risk count, avg probability, ROC-AUC, PR-AUC) plus churn, risk tier, contract, tenure, monthly charge, and payment charts.
2. **Customer Explorer** — Filter by `customerID`, data split, risk tier, contract, internet service, actual churn, and probability range; export filtered CSV.
3. **Churn Prediction** — Score a custom customer profile via either the local pipeline or live FastAPI backend, with probability gauge and SHAP factor chart.
4. **Risk Segmentation** — Adjust `Medium` and `High` risk cutoffs dynamically to see tier volumes, observed churn rates, and high-risk cohort breakdowns.
5. **Explainability** — Global mean `|SHAP|` bar chart, beeswarm summary plot, and individual customer explanations.
6. **Model Evaluation** — CV imbalance comparison, test metrics vs. Logistic Regression baseline, confusion matrices, ROC/PR/calibration curves, and threshold trade-off explorer.

---

## Installation & Running Locally

```powershell
# 1. Create and activate virtual environment (Python 3.12 recommended)
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Validate dataset, train models, and evaluate on untouched test set
python scripts/validate_data.py
python scripts/train_model.py
python scripts/evaluate_model.py

# 4. Run tests
pytest -v

# 5. Start backend API (terminal 1)
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

# 6. Start Streamlit dashboard (terminal 2)
streamlit run frontend/streamlit_app.py --server.port 8501
```

For deployment instructions and environment configuration, see [`DEPLOYMENT.md`](DEPLOYMENT.md) and [`CREDENTIAL_GUIDE.md`](CREDENTIAL_GUIDE.md).

---

## Testing

```bash
pytest -v
```

Latest verified result: **`13 passed`** covering dataset validation, blank `TotalCharges` handling, preprocessing with unknown categories, stratified split isolation, risk-tier boundaries, evaluation metric calculation, model loading, single/batch scoring, SHAP global and local explanations, and FastAPI endpoint contracts including readable `422` validation errors.

---

## Limitations

- **Static snapshot:** No timestamps or longitudinal billing history — cannot validate true future-window forecasting.
- **No business-value fabrication:** Financial savings or retention lift are intentionally not estimated because they require an actual retention A/B test.
- **Sample dataset:** Fictional IBM telecom data (~7,043 rows) lacking richer behavioral signals (support tickets, outages, usage drops).
- **Predictive, not causal:** High-risk indicators highlight correlations for investigation, not guaranteed levers that reduce churn if changed.

---

## Future Improvements

1. Evaluate on a **time-stamped** customer dataset with strict temporal train/validation/test splits.
2. Add **uplift modeling** to distinguish customers who are *persuadable* by retention offers from those who would stay or leave anyway.
3. Add **data drift & calibration monitoring** once live scoring logs are available.
4. Perform **hyperparameter tuning** (`RandomizedSearchCV` / `Optuna`) strictly inside nested CV if justified by business gains.

---

## Key Learnings

- Checking **calibration (Brier score)** alongside ROC-AUC revealed why blindly applying SMOTE or class weights can actually hurt probability quality.
- Separating **probability estimation**, **decision threshold**, and **risk tier** makes the system far more practical for retention teams with limited capacity.
- Automated leakage checks immediately surfaced the 73 shared-feature starter-plan rows and forced explicit verification instead of guesswork.
- Keeping preprocessing, optional resampling, and estimator inside a single Scikit-learn `Pipeline` makes both training and FastAPI/Streamlit serving clean and reproducible.

---

## Author

Built as a portfolio project demonstrating practical Junior AI/ML Engineering workflows.  
See [`LICENSE`](LICENSE) for code licensing (MIT). Dataset attribution: **IBM Sample Data Sets**.
