"""Shared data loading, caching, and styling helpers for the Streamlit dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import METADATA_PATH, MODEL_PATH, MODELS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from app.services.explainability import ChurnExplainer

# Consistent professional color palette
COLORS = {
    "primary": "#1e3a8a",
    "accent": "#2563eb",
    "low": "#0d9488",
    "medium": "#d97706",
    "high": "#dc2626",
    "neutral": "#64748b",
    "bg_card": "#f8fafc",
    "border": "#e2e8f0",
}

RISK_COLOR_MAP = {
    "Low": COLORS["low"],
    "Medium": COLORS["medium"],
    "High": COLORS["high"],
}

CHURN_COLOR_MAP = {
    "No": COLORS["low"],
    "Yes": COLORS["high"],
}


def apply_custom_css() -> None:
    """Inject clean, minimal styling for metric cards and banners."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
            max-width: 1280px;
        }
        div[data-testid="stMetric"] {
            background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 14px 16px;
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.85rem;
            color: #475569;
            font-weight: 600;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.55rem;
            color: #0f172a;
            font-weight: 700;
        }
        .disclaimer-box {
            background-color: #eff6ff;
            border-left: 4px solid #2563eb;
            padding: 10px 14px;
            border-radius: 6px;
            font-size: 0.88rem;
            color: #1e3a8a;
            margin-bottom: 1rem;
        }
        .risk-badge {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.9rem;
            color: white;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer() -> None:
    """Render a clear reminder that churn outputs are risk estimates."""
    st.markdown(
        '<div class="disclaimer-box">'
        "<strong>Note:</strong> Predictions and risk tiers are <em>estimated probabilities</em> "
        "based on a static snapshot of historical customer attributes — not guarantees of future "
        "customer behavior or proof of causation."
        "</div>",
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_predictions_df() -> Optional[pd.DataFrame]:
    path = PROCESSED_DATA_DIR / "customer_predictions.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)
    return df


@st.cache_data(show_spinner=False)
def load_metadata() -> Optional[Dict[str, Any]]:
    if not METADATA_PATH.exists():
        return None
    with METADATA_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data(show_spinner=False)
def load_evaluation_results() -> Optional[Dict[str, Any]]:
    path = PROCESSED_DATA_DIR / "evaluation_results.json"
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data(show_spinner=False)
def load_cv_comparison() -> Optional[pd.DataFrame]:
    path = PROCESSED_DATA_DIR / "cv_model_comparison.csv"
    return pd.read_csv(path) if path.exists() else None


@st.cache_data(show_spinner=False)
def load_val_thresholds() -> Optional[pd.DataFrame]:
    path = PROCESSED_DATA_DIR / "val_threshold_tuning.csv"
    return pd.read_csv(path) if path.exists() else None


@st.cache_data(show_spinner=False)
def load_test_thresholds() -> Optional[pd.DataFrame]:
    path = PROCESSED_DATA_DIR / "test_threshold_report.csv"
    return pd.read_csv(path) if path.exists() else None


@st.cache_data(show_spinner=False)
def load_shap_importance() -> Optional[pd.DataFrame]:
    path = PROCESSED_DATA_DIR / "shap_global_importance.csv"
    return pd.read_csv(path) if path.exists() else None


@st.cache_resource(show_spinner=False)
def load_model_pipeline() -> Optional[Any]:
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_resource(show_spinner=False)
def load_shap_explainer() -> Optional[ChurnExplainer]:
    pipeline = load_model_pipeline()
    bg_path = MODELS_DIR / "shap_background.csv"
    if pipeline is None or not bg_path.exists():
        return None
    bg_df = pd.read_csv(bg_path)
    return ChurnExplainer(pipeline, bg_df)


def get_figure_path(filename: str) -> Optional[Path]:
    path = REPORTS_DIR / "figures" / filename
    return path if path.exists() else None
