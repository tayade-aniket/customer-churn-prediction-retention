"""Page 1: Overview Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.utils import (
    CHURN_COLOR_MAP,
    COLORS,
    RISK_COLOR_MAP,
    apply_custom_css,
    load_metadata,
    load_predictions_df,
    render_disclaimer,
)

st.set_page_config(page_title="Overview | Churn Dashboard", page_icon="📈", layout="wide")
apply_custom_css()

st.title("Overview Dashboard")
render_disclaimer()

df_all = load_predictions_df()
meta = load_metadata()
if df_all is None or meta is None:
    st.warning("Processed data not found. Run validation, training, and evaluation scripts first.")
    st.stop()

scope = st.sidebar.radio(
    "Dataset Scope",
    options=["All Customers (7,043)", "Held-out Test Set Only"],
    index=0,
    help="Held-out test set metrics avoid any in-sample optimism.",
)
df = df_all[df_all["split"] == "test"].copy() if "Test" in scope else df_all.copy()

test_metrics = meta.get("test_metrics", {}).get("at_tuned_threshold", {})

# KPI cards (2 rows of 3 for clean readability on all screen sizes)
k1, k2, k3 = st.columns(3)
k1.metric("Total Customers", f"{len(df):,}")
k2.metric("Actual Churn Rate", f"{(df['Churn'] == 'Yes').mean():.1%}")
k3.metric("High-Risk Customers", f"{(df['risk_category'] == 'High').sum():,}")

k4, k5, k6 = st.columns(3)
k4.metric("Avg Churn Probability", f"{df['churn_probability'].mean():.1%}")
k5.metric("Model ROC-AUC (Test)", f"{test_metrics.get('roc_auc', 0.0):.3f}")
k6.metric("Model PR-AUC (Test)", f"{test_metrics.get('pr_auc', 0.0):.3f}")

st.markdown("")

# Row 1: Churn distribution & Risk tier breakdown
c1, c2 = st.columns(2)
with c1:
    churn_counts = df["Churn"].value_counts().reset_index()
    churn_counts.columns = ["Churn", "Count"]
    fig_churn = px.bar(
        churn_counts,
        x="Churn",
        y="Count",
        color="Churn",
        color_discrete_map=CHURN_COLOR_MAP,
        text="Count",
        title="Actual Churn Distribution",
    )
    fig_churn.update_traces(textposition="outside")
    fig_churn.update_layout(showlegend=False, height=340, margin=dict(t=45, b=20))
    st.plotly_chart(fig_churn, use_container_width=True)

with c2:
    risk_counts = (
        df["risk_category"]
        .value_counts()
        .reindex(["Low", "Medium", "High"])
        .fillna(0)
        .reset_index()
    )
    risk_counts.columns = ["Risk Category", "Count"]
    fig_risk = px.bar(
        risk_counts,
        x="Risk Category",
        y="Count",
        color="Risk Category",
        color_discrete_map=RISK_COLOR_MAP,
        text="Count",
        title="Predicted Risk Segmentation",
    )
    fig_risk.update_traces(textposition="outside")
    fig_risk.update_layout(showlegend=False, height=340, margin=dict(t=45, b=20))
    st.plotly_chart(fig_risk, use_container_width=True)

# Row 2: Contract analysis & Tenure distribution
c3, c4 = st.columns(2)
with c3:
    contract_stats = (
        df.groupby("Contract")
        .agg(
            customers=("customerID", "count"),
            churn_rate=("Churn", lambda s: (s == "Yes").mean() * 100),
        )
        .reset_index()
    )
    fig_contract = px.bar(
        contract_stats,
        x="Contract",
        y="churn_rate",
        text=contract_stats["churn_rate"].map(lambda x: f"{x:.1f}%"),
        color_discrete_sequence=[COLORS["accent"]],
        title="Observed Churn Rate by Contract Type (%)",
        labels={"churn_rate": "Churn Rate (%)"},
    )
    fig_contract.update_traces(textposition="outside")
    fig_contract.update_layout(height=360, yaxis_range=[0, 55], margin=dict(t=45, b=20))
    st.plotly_chart(fig_contract, use_container_width=True)
    st.caption("Observed association: month-to-month contracts show noticeably higher churn rates than long-term contracts.")

with c4:
    fig_tenure = px.histogram(
        df,
        x="tenure",
        color="Churn",
        nbins=30,
        barmode="overlay",
        opacity=0.65,
        color_discrete_map=CHURN_COLOR_MAP,
        title="Customer Tenure Distribution by Churn Status (Months)",
        labels={"tenure": "Tenure (Months)"},
    )
    fig_tenure.update_layout(height=360, margin=dict(t=45, b=20))
    st.plotly_chart(fig_tenure, use_container_width=True)
    st.caption("Customers with shorter tenure represent a larger share of churned accounts in this snapshot.")

# Row 3: Monthly charges & Payment method
c5, c6 = st.columns(2)
with c5:
    fig_charges = px.box(
        df,
        x="Churn",
        y="MonthlyCharges",
        color="Churn",
        color_discrete_map=CHURN_COLOR_MAP,
        title="Monthly Charges by Churn Status (USD)",
        labels={"MonthlyCharges": "Monthly Charges ($)"},
    )
    fig_charges.update_layout(showlegend=False, height=350, margin=dict(t=45, b=20))
    st.plotly_chart(fig_charges, use_container_width=True)

with c6:
    pay_stats = (
        df.groupby("PaymentMethod")
        .agg(churn_rate=("Churn", lambda s: (s == "Yes").mean() * 100))
        .sort_values("churn_rate", ascending=True)
        .reset_index()
    )
    fig_pay = px.bar(
        pay_stats,
        x="churn_rate",
        y="PaymentMethod",
        orientation="h",
        text=pay_stats["churn_rate"].map(lambda x: f"{x:.1f}%"),
        color_discrete_sequence=[COLORS["primary"]],
        title="Observed Churn Rate by Payment Method (%)",
        labels={"churn_rate": "Churn Rate (%)", "PaymentMethod": ""},
    )
    fig_pay.update_traces(textposition="outside")
    fig_pay.update_layout(height=350, xaxis_range=[0, 55], margin=dict(t=45, b=20))
    st.plotly_chart(fig_pay, use_container_width=True)
