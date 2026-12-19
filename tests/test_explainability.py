"""Unit tests for SHAP explainability integration."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from app.config import MODEL_PATH, MODELS_DIR
from app.services.explainability import ChurnExplainer


@pytest.mark.skipif(
    not (MODEL_PATH.exists() and (MODELS_DIR / "shap_background.csv").exists()),
    reason="Trained model or SHAP background not present yet",
)
def test_shap_explainer_global_and_single() -> None:
    pipeline = joblib.load(MODEL_PATH)
    bg_df = pd.read_csv(MODELS_DIR / "shap_background.csv")
    explainer = ChurnExplainer(pipeline, bg_df, max_background=100)

    sample = bg_df.head(5).copy()
    imp_df = explainer.global_importance(sample, top_n=10)
    assert len(imp_df) == 10
    assert set(["feature", "mean_abs_shap", "mean_shap"]).issubset(imp_df.columns)
    assert (imp_df["mean_abs_shap"] >= 0).all()

    single = explainer.explain_single(sample.iloc[[0]], top_n=5)
    assert len(single.top_contributors) == 5
    assert 0.0 <= single.prediction_logit_or_prob <= 1.0
    assert not np.isnan(single.shap_values).any()
    for factor in single.top_contributors:
        assert factor["direction"] in {"increases_churn_risk", "decreases_churn_risk"}
