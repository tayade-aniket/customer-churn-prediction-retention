"""Streamlit entry point for the Customer Churn Prediction & Retention Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.utils import (
    apply_custom_css,
    load_metadata,
    load_predictions_df,
    render_disclaimer,
)

st.set_page_config(
    page_title="Customer Churn Prediction & Retention System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_css()

st.title("Customer Churn Prediction & Retention System")
st.caption("Applied ML analytics dashboard built on the IBM Telco Customer Churn dataset.")
render_disclaimer()

df = load_predictions_df()
meta = load_metadata()

if df is None or meta is None:
    st.error(
        "Trained model artifacts or processed predictions were not found. "
        "Please run the pipeline first:\n\n"
        "```bash\n"
        "python scripts/validate_data.py\n"
        "python scripts/train_model.py\n"
        "python scripts/evaluate_model.py\n"
        "```"
    )
    st.stop()

test_tuned = meta.get("test_metrics", {}).get("at_tuned_threshold", {})
test_df = df[df["split"] == "test"] if "split" in df.columns else df

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Customers", f"{len(df):,}")
col2.metric("Actual Churn Rate", f"{(df['Churn'] == 'Yes').mean():.1%}")
col3.metric("Selected Model", meta.get("model_name", "N/A").split("(")[0].strip())
col4.metric("Test ROC-AUC", f"{test_tuned.get('roc_auc', 0.0):.3f}")

st.markdown("---")
st.subheader("Dashboard Pages")

left, right = st.columns(2)
with left:
    st.markdown(
        """
        - **1. Overview** — Executive summary of customer churn, risk distribution, contracts, tenure, and charges.
        - **2. Customer Explorer** — Search, filter, and download individual customer records with risk tiers.
        - **3. Churn Prediction** — Score a new or modified customer profile (via FastAPI or local pipeline) with SHAP factors.
        """
    )
with right:
    st.markdown(
        """
        - **4. Risk Segmentation** — Adjust Low / Medium / High thresholds dynamically and inspect high-risk cohorts.
        - **5. Explainability** — Explore global SHAP feature importance, summary plots, and individual customer explanations.
        - **6. Model Evaluation** — Review CV comparisons, class imbalance handling, confusion matrices, calibration, and threshold trade-offs.
        """
    )

st.markdown("---")
with st.expander("Current Model Configuration"):
    c1, c2, c3 = st.columns(3)
    c1.write(f"**Model:** {meta.get('model_name')}")
    c2.write(f"**Decision Threshold:** `{meta.get('decision_threshold')}`")
    c3.write(
        f"**Risk Tiers:** Low `< {meta.get('risk_thresholds', {}).get('medium')}` | "
        f"Medium | High `≥ {meta.get('risk_thresholds', {}).get('high')}`"
    )
    st.write(f"**Test Holdout Set:** {len(test_df):,} customers (untouched during training, CV, and threshold tuning).")
