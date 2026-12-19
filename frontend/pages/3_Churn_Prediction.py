"""Page 3: Single Customer Churn Prediction."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import API_BASE_URL
from app.services.evaluation import classify_risk
from app.services.preprocessing import prepare_feature_matrix
from frontend.utils import (
    COLORS,
    RISK_COLOR_MAP,
    apply_custom_css,
    load_metadata,
    load_model_pipeline,
    load_shap_explainer,
    render_disclaimer,
)

st.set_page_config(page_title="Churn Prediction | Churn Dashboard", page_icon="🎯", layout="wide")
apply_custom_css()

st.title("Customer Churn Prediction")
render_disclaimer()

meta = load_metadata()
pipeline = load_model_pipeline()
if meta is None or pipeline is None:
    st.warning("Model pipeline not found. Run `python scripts/train_model.py` first.")
    st.stop()

decision_threshold = float(meta.get("decision_threshold", 0.50))
risk_med = float(meta.get("risk_thresholds", {}).get("medium", 0.35))
risk_high = float(meta.get("risk_thresholds", {}).get("high", 0.60))

use_api = st.sidebar.checkbox(
    "Call FastAPI Backend",
    value=False,
    help=f"If enabled, sends POST {API_BASE_URL}/predict?explain=true. Otherwise runs the saved pipeline locally.",
)

with st.form("prediction_form"):
    st.subheader("Enter Customer Attributes")
    c1, c2, c3 = st.columns(3)

    with c1:
        customer_id = st.text_input("Customer ID (tracking only)", value="DEMO-001")
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
        tenure = st.slider("Tenure (months)", min_value=0, max_value=72, value=4)
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])

    with c2:
        multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])

    with c3:
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=500.0, value=85.50, step=1.0)
        leave_total_blank = st.checkbox("TotalCharges blank (new customer)", value=(tenure == 0))
        default_total = round(monthly_charges * max(tenure, 1), 2)
        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=20000.0,
            value=0.0 if leave_total_blank else float(default_total),
            step=10.0,
            disabled=leave_total_blank,
        )

    submitted = st.form_submit_button("Estimate Churn Risk", type="primary")

if submitted:
    payload = {
        "customerID": customer_id.strip() or "DEMO-001",
        "gender": gender,
        "SeniorCitizen": int(senior),
        "Partner": partner,
        "Dependents": dependents,
        "tenure": int(tenure),
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": float(monthly_charges),
        "TotalCharges": None if leave_total_blank else float(total_charges),
    }

    source_used = "Local Pipeline"
    prob = None
    risk_tier = None
    predicted_churn = None
    top_factors = None

    if use_api:
        try:
            resp = requests.post(f"{API_BASE_URL}/predict?explain=true", json=payload, timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                prob = float(data["churn_probability"])
                risk_tier = data["risk_category"]
                predicted_churn = bool(data["predicted_churn"])
                top_factors = data.get("top_factors")
                source_used = f"FastAPI ({API_BASE_URL})"
            else:
                st.warning(f"API returned status {resp.status_code}: {resp.text}. Falling back to local pipeline.")
        except requests.RequestException as exc:
            st.warning(f"Could not reach FastAPI backend ({exc}). Falling back to local pipeline.")

    if prob is None:
        row_dict = dict(payload)
        row_dict["SeniorCitizen"] = str(row_dict["SeniorCitizen"])
        df_row = pd.DataFrame([row_dict])
        X_row = prepare_feature_matrix(df_row)
        prob = float(pipeline.predict_proba(X_row)[0, 1])
        risk_tier = classify_risk(prob, medium_threshold=risk_med, high_threshold=risk_high)
        predicted_churn = prob >= decision_threshold
        explainer = load_shap_explainer()
        if explainer is not None:
            exp = explainer.explain_single(df_row, top_n=8)
            top_factors = exp.top_contributors

    st.markdown("---")
    st.subheader(f"Prediction Result ({source_used})")

    left, right = st.columns([1, 1.3])
    with left:
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number={"suffix": "%", "valueformat": ".1f"},
                title={"text": "Estimated Churn Probability"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": RISK_COLOR_MAP.get(risk_tier, COLORS["accent"])},
                    "steps": [
                        {"range": [0, risk_med * 100], "color": "#ccfbf1"},
                        {"range": [risk_med * 100, risk_high * 100], "color": "#fef3c7"},
                        {"range": [risk_high * 100, 100], "color": "#fee2e2"},
                    ],
                    "threshold": {
                        "line": {"color": "#0f172a", "width": 3},
                        "thickness": 0.75,
                        "value": decision_threshold * 100,
                    },
                },
            )
        )
        fig_gauge.update_layout(height=300, margin=dict(t=45, b=15, l=25, r=25))
        st.plotly_chart(fig_gauge, use_container_width=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("Risk Tier", risk_tier)
        m2.metric("Predicted Class", "Churn Risk" if predicted_churn else "Lower Risk")
        m3.metric("Threshold", f"{decision_threshold:.2f}")

    with right:
        st.markdown("#### Key Factors Influencing This Estimate (SHAP)")
        if top_factors:
            fdf = pd.DataFrame(top_factors).iloc[::-1]
            colors = [COLORS["high"] if v >= 0 else COLORS["low"] for v in fdf["shap_value"]]
            labels = [f"{r['feature']} = {r['value']}" for _, r in fdf.iterrows()]
            fig_shap = go.Figure(
                go.Bar(
                    x=fdf["shap_value"],
                    y=labels,
                    orientation="h",
                    marker_color=colors,
                )
            )
            fig_shap.add_vline(x=0, line_color="#334155", line_width=1)
            fig_shap.update_layout(
                xaxis_title="SHAP contribution (+ increases churn risk, - decreases churn risk)",
                height=340,
                margin=dict(t=20, b=35, l=10, r=20),
            )
            st.plotly_chart(fig_shap, use_container_width=True)
            st.caption("SHAP explains how attributes affected this model's prediction; it does not prove causation.")
        else:
            st.info("SHAP explanation unavailable because background sample file was not found.")
