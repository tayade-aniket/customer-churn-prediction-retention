"""Page 5: Model Explainability (SHAP)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.utils import (
    COLORS,
    apply_custom_css,
    get_figure_path,
    load_predictions_df,
    load_shap_explainer,
    load_shap_importance,
    render_disclaimer,
)

st.set_page_config(page_title="Explainability | Churn Dashboard", page_icon="🧠", layout="wide")
apply_custom_css()

st.title("Model Explainability (SHAP)")
render_disclaimer()

st.markdown(
    "SHAP (SHapley Additive exPlanations) quantifies how each feature pushes a **specific prediction** "
    "higher or lower relative to the baseline model output. These explanations describe **model behavior**, "
    "not causal effects in the real world."
)

imp_df = load_shap_importance()
df_all = load_predictions_df()
explainer = load_shap_explainer()

if imp_df is None or df_all is None:
    st.warning("SHAP artifacts not found. Run `python scripts/evaluate_model.py` first.")
    st.stop()

c1, c2 = st.columns([1.05, 1.15])
with c1:
    st.subheader("Global Feature Importance (Mean |SHAP|)")
    fig_imp = px.bar(
        imp_df.sort_values("mean_abs_shap", ascending=True),
        x="mean_abs_shap",
        y="feature",
        orientation="h",
        color_discrete_sequence=[COLORS["accent"]],
        labels={"mean_abs_shap": "Mean |SHAP Value|", "feature": ""},
        title="Top 15 Features (Mean |SHAP|)",
    )
    fig_imp.update_layout(height=470, margin=dict(t=45, b=25))
    st.plotly_chart(fig_imp, use_container_width=True)

with c2:
    st.subheader("SHAP Summary Plot (Held-Out Test Sample)")
    summary_img = get_figure_path("shap_summary.png")
    if summary_img:
        st.image(str(summary_img), use_container_width=True)
    else:
        st.info("Summary plot image not generated yet.")

st.markdown("---")
st.subheader("Individual Customer Explanation")

if explainer is None:
    st.info("SHAP explainer unavailable. Ensure `models/shap_background.csv` exists.")
    st.stop()

test_df = df_all[df_all["split"] == "test"].copy() if "split" in df_all.columns else df_all.copy()
test_df = test_df.sort_values("churn_probability", ascending=False).reset_index(drop=True)

preset = st.radio(
    "Quick pick",
    ["Highest-risk customer", "Median-risk customer", "Lowest-risk customer", "Search / choose from list"],
    horizontal=True,
)
if preset == "Highest-risk customer":
    selected_row_df = test_df.iloc[[0]]
elif preset == "Median-risk customer":
    selected_row_df = test_df.iloc[[len(test_df) // 2]]
elif preset == "Lowest-risk customer":
    selected_row_df = test_df.iloc[[-1]]
else:
    chosen_id = st.selectbox("Select test customerID", test_df["customerID"].tolist())
    selected_row_df = test_df[test_df["customerID"] == chosen_id].iloc[[0]]

row = selected_row_df.iloc[0]
exp = explainer.explain_single(selected_row_df, top_n=10)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Customer ID", str(row["customerID"]))
m2.metric("Estimated Prob", f"{exp.prediction_logit_or_prob:.1%}")
m3.metric("Risk Tier", str(row["risk_category"]))
m4.metric("Actual Churn", str(row["Churn"]))

fdf = pd.DataFrame(exp.top_contributors).iloc[::-1]
bar_colors = [COLORS["high"] if v >= 0 else COLORS["low"] for v in fdf["shap_value"]]
labels = [f"{r['feature']} = {r['value']}" for _, r in fdf.iterrows()]

fig_single = go.Figure(
    go.Bar(
        x=fdf["shap_value"],
        y=labels,
        orientation="h",
        marker_color=bar_colors,
        text=fdf["shap_value"].map(lambda v: f"{v:+.3f}"),
        textposition="outside",
    )
)
fig_single.add_vline(x=0, line_color="#334155", line_width=1.2)
fig_single.update_layout(
    title=f"Top Feature Contributions for {row['customerID']} ({explainer.explainer_type})",
    xaxis_title="SHAP Value (+ pushes toward Churn, - pushes toward Stay)",
    height=420,
    margin=dict(t=45, b=30),
)
st.plotly_chart(fig_single, use_container_width=True)

with st.expander("View Raw Customer Attributes"):
    st.dataframe(selected_row_df.drop(columns=["split"], errors="ignore"), use_container_width=True, hide_index=True)
