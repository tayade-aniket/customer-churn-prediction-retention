"""Page 6: Model Evaluation & Threshold Tuning."""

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
    load_cv_comparison,
    load_evaluation_results,
    load_metadata,
    load_test_thresholds,
    load_val_thresholds,
    render_disclaimer,
)

st.set_page_config(page_title="Model Evaluation | Churn Dashboard", page_icon="📊", layout="wide")
apply_custom_css()

st.title("Model Evaluation & Threshold Analysis")
render_disclaimer()

meta = load_metadata()
eval_res = load_evaluation_results()
cv_df = load_cv_comparison()
val_thr_df = load_val_thresholds()
test_thr_df = load_test_thresholds()

if meta is None or eval_res is None:
    st.warning("Evaluation results not found. Run `python scripts/evaluate_model.py` first.")
    st.stop()

sel_tuned = eval_res["selected_model_at_tuned_threshold"]
sel_050 = eval_res["selected_model_at_050"]
base_050 = eval_res["baseline_logreg_at_050"]
thr = eval_res["decision_threshold"]

st.subheader(f"Final Test Set Performance — {eval_res['selected_model']}")
st.caption(
    f"Evaluated ONCE on the untouched 20% test set ({eval_res['test_set_size']:,} customers; "
    f"actual churn rate {eval_res['test_actual_churn_rate']:.1%}). Threshold `{thr:.2f}` was chosen on training OOF data only."
)

k1, k2, k3 = st.columns(3)
k1.metric("ROC-AUC (Test)", f"{sel_tuned['roc_auc']:.3f}")
k2.metric("PR-AUC (Test)", f"{sel_tuned['pr_auc']:.3f}")
k3.metric("Brier Score (Test)", f"{sel_tuned['brier_score']:.3f}")

k4, k5, k6 = st.columns(3)
k4.metric("Recall — Churn Class", f"{sel_tuned['recall']:.3f}")
k5.metric("Precision — Churn Class", f"{sel_tuned['precision']:.3f}")
k6.metric("F1 Score (Churn)", f"{sel_tuned['f1']:.3f}")

# Side-by-side comparison table
comp_rows = [
    {"Model / Setting": "LogReg Baseline @ 0.50", **{k: base_050[k] for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier_score"]}},
    {"Model / Setting": f"{eval_res['selected_model']} @ 0.50", **{k: sel_050[k] for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier_score"]}},
    {"Model / Setting": f"{eval_res['selected_model']} @ {thr:.2f} (Tuned)", **{k: sel_tuned[k] for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier_score"]}},
]
st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

# Evaluation curves & confusion matrix images
curves_path = get_figure_path("model_evaluation_curves.png")
if curves_path:
    st.subheader("ROC, Precision-Recall & Calibration Curves")
    st.image(str(curves_path), use_container_width=True)

cm_path = get_figure_path("confusion_matrix.png")
if cm_path:
    st.subheader("Confusion Matrix Comparison (Default vs Tuned Threshold)")
    st.image(str(cm_path), use_container_width=True)

st.markdown("---")
if cv_df is not None:
    st.subheader("5-Fold Stratified Cross-Validation & Class Imbalance Comparison (Train Only)")
    st.caption("SMOTE was applied strictly inside each CV training fold via `imblearn.pipeline.Pipeline` — never before splitting.")
    st.dataframe(cv_df, use_container_width=True, hide_index=True)

    fig_cv = px.bar(
        cv_df,
        x="model",
        y=["cv_roc_auc", "cv_pr_auc", "cv_f1_at_050"],
        barmode="group",
        title="CV Metrics by Model & Imbalance Strategy (at 0.50 threshold for F1)",
        labels={"value": "Score", "model": "", "variable": "Metric"},
        color_discrete_sequence=[COLORS["primary"], COLORS["low"], COLORS["medium"]],
    )
    fig_cv.update_layout(height=360, xaxis_tickangle=-18, margin=dict(t=45, b=40))
    st.plotly_chart(fig_cv, use_container_width=True)

st.markdown("---")
if val_thr_df is not None:
    st.subheader("Threshold Tuning Trade-off (Out-of-Fold Training Data Only)")
    fig_thr = go.Figure()
    for col, label, color in [
        ("precision", "Precision", COLORS["primary"]),
        ("recall", "Recall", COLORS["high"]),
        ("f1", "F1 Score", COLORS["low"]),
    ]:
        fig_thr.add_trace(
            go.Scatter(
                x=val_thr_df["threshold"],
                y=val_thr_df[col],
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=2.4),
            )
        )
    fig_thr.add_vline(
        x=thr,
        line_dash="dash",
        line_color="#0f172a",
        annotation_text=f"Selected: {thr:.2f}",
        annotation_position="top right",
    )
    fig_thr.update_layout(
        xaxis_title="Classification Threshold",
        yaxis_title="Score",
        height=350,
        yaxis_range=[0, 1.0],
        margin=dict(t=30, b=35),
    )
    st.plotly_chart(fig_thr, use_container_width=True)
    st.dataframe(val_thr_df, use_container_width=True, hide_index=True)

if test_thr_df is not None:
    with st.expander("Illustrative Threshold Table on Held-Out Test Set (Reporting Only — Not Used for Selection)"):
        st.dataframe(test_thr_df, use_container_width=True, hide_index=True)
