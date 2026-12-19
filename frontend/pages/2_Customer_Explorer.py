"""Page 2: Customer Explorer."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.utils import apply_custom_css, load_predictions_df, render_disclaimer

st.set_page_config(page_title="Customer Explorer | Churn Dashboard", page_icon="🔎", layout="wide")
apply_custom_css()

st.title("Customer Explorer")
render_disclaimer()

df = load_predictions_df()
if df is None:
    st.warning("Processed data not found. Run pipeline scripts first.")
    st.stop()

# Sidebar filters
st.sidebar.header("Filter Customers")
search_id = st.sidebar.text_input("Search customerID", value="").strip()
split_filter = st.sidebar.selectbox("Data Split", ["All", "test", "train"])
risk_filter = st.sidebar.multiselect(
    "Risk Category", ["High", "Medium", "Low"], default=["High", "Medium", "Low"]
)
contract_filter = st.sidebar.multiselect(
    "Contract Type",
    sorted(df["Contract"].unique()),
    default=sorted(df["Contract"].unique()),
)
internet_filter = st.sidebar.multiselect(
    "Internet Service",
    sorted(df["InternetService"].unique()),
    default=sorted(df["InternetService"].unique()),
)
churn_filter = st.sidebar.multiselect("Actual Churn", ["Yes", "No"], default=["Yes", "No"])
min_prob, max_prob = st.sidebar.slider("Predicted Probability Range", 0.0, 1.0, (0.0, 1.0), 0.05)

filtered = df.copy()
if search_id:
    filtered = filtered[filtered["customerID"].str.contains(search_id, case=False, na=False)]
if split_filter != "All" and "split" in filtered.columns:
    filtered = filtered[filtered["split"] == split_filter]
if risk_filter:
    filtered = filtered[filtered["risk_category"].isin(risk_filter)]
if contract_filter:
    filtered = filtered[filtered["Contract"].isin(contract_filter)]
if internet_filter:
    filtered = filtered[filtered["InternetService"].isin(internet_filter)]
if churn_filter:
    filtered = filtered[filtered["Churn"].isin(churn_filter)]
filtered = filtered[
    (filtered["churn_probability"] >= min_prob) & (filtered["churn_probability"] <= max_prob)
].sort_values("churn_probability", ascending=False)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Matching Customers", f"{len(filtered):,}")
c2.metric("Avg Probability", f"{filtered['churn_probability'].mean():.1%}" if len(filtered) else "N/A")
c3.metric("Observed Churn Rate", f"{(filtered['Churn'] == 'Yes').mean():.1%}" if len(filtered) else "N/A")
c4.metric("Avg Monthly Charge", f"${filtered['MonthlyCharges'].mean():.2f}" if len(filtered) else "N/A")

display_cols = [
    "customerID",
    "split",
    "risk_category",
    "churn_probability",
    "predicted_churn",
    "Churn",
    "tenure",
    "Contract",
    "InternetService",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]
display_cols = [c for c in display_cols if c in filtered.columns]

st.dataframe(
    filtered[display_cols].head(500),
    use_container_width=True,
    hide_index=True,
    column_config={
        "churn_probability": st.column_config.ProgressColumn(
            "Churn Prob", min_value=0.0, max_value=1.0, format="%.2f"
        ),
        "MonthlyCharges": st.column_config.NumberColumn("Monthly ($)", format="$%.2f"),
        "TotalCharges": st.column_config.NumberColumn("Total ($)", format="$%.2f"),
    },
)
if len(filtered) > 500:
    st.caption(f"Showing top 500 of {len(filtered):,} matching customers sorted by probability. Download CSV for full list.")

csv_bytes = filtered[display_cols].to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download Filtered Customers (CSV)",
    data=csv_bytes,
    file_name="filtered_churn_customers.csv",
    mime="text/csv",
)

# Quick detail card for a selected customer
if len(filtered) > 0:
    st.markdown("---")
    st.subheader("Customer Profile Quick View")
    selected_id = st.selectbox(
        "Inspect a customer from the filtered list",
        options=filtered["customerID"].head(100).tolist(),
    )
    row = filtered[filtered["customerID"] == selected_id].iloc[0]
    d1, d2, d3 = st.columns(3)
    with d1:
        st.write(f"**Customer ID:** `{row['customerID']}`")
        st.write(f"**Risk Category:** {row['risk_category']} (`{row['churn_probability']:.1%}`)")
        st.write(f"**Actual Churn:** {row['Churn']}")
    with d2:
        st.write(f"**Contract:** {row['Contract']}")
        st.write(f"**Tenure:** {int(row['tenure'])} months")
        st.write(f"**Payment Method:** {row['PaymentMethod']}")
    with d3:
        st.write(f"**Internet Service:** {row['InternetService']}")
        st.write(f"**Online Security / Tech Support:** {row['OnlineSecurity']} / {row['TechSupport']}")
        total_str = f"USD {row['TotalCharges']:,.2f}" if pd.notna(row["TotalCharges"]) else "N/A"
        st.write(f"**Monthly / Total Charges:** USD {row['MonthlyCharges']:,.2f} / {total_str}")
