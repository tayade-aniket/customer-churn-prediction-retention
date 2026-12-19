"""Page 4: Risk Segmentation."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.services.evaluation import classify_risk_batch
from frontend.utils import (
    COLORS,
    RISK_COLOR_MAP,
    apply_custom_css,
    load_metadata,
    load_predictions_df,
    render_disclaimer,
)

st.set_page_config(page_title="Risk Segmentation | Churn Dashboard", page_icon="🧩", layout="wide")
apply_custom_css()

st.title("Customer Risk Segmentation")
render_disclaimer()

df_all = load_predictions_df()
meta = load_metadata()
if df_all is None or meta is None:
    st.warning("Processed data not found. Run pipeline scripts first.")
    st.stop()

default_med = float(meta.get("risk_thresholds", {}).get("medium", 0.35))
default_high = float(meta.get("risk_thresholds", {}).get("high", 0.60))

st.sidebar.header("Configure Risk Tiers")
scope = st.sidebar.radio("Data Scope", ["Held-out Test Set Only", "All Customers (7,043)"], index=0)
med_thr = st.sidebar.slider("Medium Risk Threshold (p ≥)", 0.10, 0.55, default_med, 0.05)
high_thr = st.sidebar.slider("High Risk Threshold (p ≥)", max(med_thr + 0.05, 0.20), 0.90, max(default_high, med_thr + 0.05), 0.05)

df = df_all[df_all["split"] == "test"].copy() if "Test" in scope else df_all.copy()
df["dynamic_risk"] = classify_risk_batch(df["churn_probability"], medium_threshold=med_thr, high_threshold=high_thr)

st.info(
    f"**Tier Definition:** Low `< {med_thr:.2f}`  |  "
    f"Medium `{med_thr:.2f} – {high_thr:.2f}`  |  "
    f"High `≥ {high_thr:.2f}`. Adjust sliders in the sidebar to inspect capacity vs coverage trade-offs."
)

# Tier summary table
tier_summary = (
    df.groupby("dynamic_risk")
    .agg(
        customers=("customerID", "count"),
        actual_churners=("Churn", lambda s: int((s == "Yes").sum())),
        observed_churn_rate=("Churn", lambda s: (s == "Yes").mean()),
        avg_probability=("churn_probability", "mean"),
        avg_tenure=("tenure", "mean"),
        avg_monthly_charges=("MonthlyCharges", "mean"),
    )
    .reindex(["Low", "Medium", "High"])
    .fillna(0)
    .reset_index()
)
tier_summary["share_of_customers"] = tier_summary["customers"] / max(len(df), 1)

m1, m2, m3 = st.columns(3)
for col, tier in zip([m1, m2, m3], ["Low", "Medium", "High"]):
    row = tier_summary[tier_summary["dynamic_risk"] == tier].iloc[0]
    col.metric(
        f"{tier} Risk Customers",
        f"{int(row['customers']):,} ({row['share_of_customers']:.1%})",
        delta=f"Observed churn: {row['observed_churn_rate']:.1%}",
        delta_color="off",
    )

# Histogram & Tier comparison
c1, c2 = st.columns(2)
with c1:
    fig_hist = px.histogram(
        df,
        x="churn_probability",
        color="dynamic_risk",
        nbins=30,
        color_discrete_map=RISK_COLOR_MAP,
        category_orders={"dynamic_risk": ["Low", "Medium", "High"]},
        title="Churn Probability Distribution by Tier",
        labels={"churn_probability": "Predicted Churn Probability", "dynamic_risk": "Risk Tier"},
    )
    fig_hist.add_vline(x=med_thr, line_dash="dash", line_color=COLORS["medium"])
    fig_hist.add_vline(x=high_thr, line_dash="dash", line_color=COLORS["high"])
    fig_hist.update_layout(height=360, margin=dict(t=45, b=25))
    st.plotly_chart(fig_hist, use_container_width=True)

with c2:
    fig_rate = px.bar(
        tier_summary,
        x="dynamic_risk",
        y="observed_churn_rate",
        color="dynamic_risk",
        color_discrete_map=RISK_COLOR_MAP,
        text=tier_summary["observed_churn_rate"].map(lambda x: f"{x:.1%}"),
        title="Observed Actual Churn Rate per Risk Tier",
        labels={"dynamic_risk": "Risk Tier", "observed_churn_rate": "Observed Churn Rate"},
    )
    fig_rate.update_traces(textposition="outside")
    fig_rate.update_layout(showlegend=False, height=360, yaxis_range=[0, 1.0], margin=dict(t=45, b=25))
    st.plotly_chart(fig_rate, use_container_width=True)

st.subheader("Tier Summary Table")
st.dataframe(
    tier_summary.rename(
        columns={
            "dynamic_risk": "Risk Tier",
            "customers": "Customers",
            "share_of_customers": "Share",
            "actual_churners": "Actual Churners",
            "observed_churn_rate": "Observed Churn Rate",
            "avg_probability": "Avg Pred Prob",
            "avg_tenure": "Avg Tenure (mo)",
            "avg_monthly_charges": "Avg Monthly ($)",
        }
    ),
    use_container_width=True,
    hide_index=True,
    column_config={
        "Share": st.column_config.NumberColumn(format="%.1%"),
        "Observed Churn Rate": st.column_config.NumberColumn(format="%.1%"),
        "Avg Pred Prob": st.column_config.NumberColumn(format="%.1%"),
        "Avg Tenure (mo)": st.column_config.NumberColumn(format="%.1f"),
        "Avg Monthly ($)": st.column_config.NumberColumn(format="$%.2f"),
    },
)

# Characteristics of High-Risk Cohort
high_df = df[df["dynamic_risk"] == "High"]
st.markdown("---")
st.subheader(f"Characteristics of High-Risk Customers (n = {len(high_df):,})")
if len(high_df) > 0:
    h1, h2, h3 = st.columns(3)
    for col, feat, title in zip(
        [h1, h2, h3],
        ["Contract", "InternetService", "PaymentMethod"],
        ["Contract Type", "Internet Service", "Payment Method"],
    ):
        vc = high_df[feat].value_counts(normalize=True).mul(100).reset_index()
        vc.columns = [title, "Pct"]
        fig = px.bar(
            vc,
            x="Pct",
            y=title,
            orientation="h",
            text=vc["Pct"].map(lambda x: f"{x:.1f}%"),
            color_discrete_sequence=[COLORS["high"]],
            title=f"High-Risk Share by {title}",
            labels={"Pct": "% of High-Risk Cohort", title: ""},
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(height=280, xaxis_range=[0, 105], margin=dict(t=40, b=20))
        col.plotly_chart(fig, use_container_width=True)

    st.download_button(
        label="Export High-Risk Customer List (CSV)",
        data=high_df.sort_values("churn_probability", ascending=False).to_csv(index=False).encode("utf-8"),
        file_name="high_risk_customers.csv",
        mime="text/csv",
    )
else:
    st.info("No customers fall into the High Risk tier at this threshold.")
