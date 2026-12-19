"""SHAP explainability utilities consistent with the fitted Scikit-learn pipeline.

Uses model-appropriate SHAP explainers (`LinearExplainer` for Logistic Regression,
`TreeExplainer` for Random Forest / XGBoost) on the transformed feature matrix
produced by the pipeline's fitted `preprocessor` step.

Important: SHAP values describe how features contribute to the *model's output*,
not causal relationships in the real world.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.services.preprocessing import get_feature_names, prepare_feature_matrix


@dataclass
class ExplanationResult:
    """Structured SHAP explanation for a single customer record."""

    base_value: float
    prediction_logit_or_prob: float
    feature_names: List[str]
    feature_values_transformed: np.ndarray
    raw_input_summary: Dict[str, Any]
    shap_values: np.ndarray
    top_contributors: List[Dict[str, Any]]


def _extract_pipeline_parts(pipeline: Pipeline) -> Tuple[Any, Any]:
    """Return `(preprocessor, estimator)` from a fitted churn pipeline."""
    if "preprocessor" not in pipeline.named_steps:
        raise ValueError("Pipeline must contain a named step 'preprocessor'.")
    if "classifier" not in pipeline.named_steps:
        raise ValueError("Pipeline must contain a named step 'classifier'.")
    return pipeline.named_steps["preprocessor"], pipeline.named_steps["classifier"]


def _is_tree_model(estimator: Any) -> bool:
    """Check whether the fitted estimator is tree-based."""
    name = estimator.__class__.__name__.lower()
    return any(tok in name for tok in ["xgb", "forest", "gradientboosting", "tree", "lgbm"])


def _extract_positive_class_shap(
    shap_values: Any, expected_value: Any
) -> Tuple[np.ndarray, float]:
    """Normalize SHAP output shape to 2D array `(n_samples, n_features)` for class 1."""
    # New SHAP Explanation object
    if hasattr(shap_values, "values"):
        vals = np.asarray(shap_values.values)
        base = np.asarray(shap_values.base_values)
    else:
        vals = shap_values
        base = expected_value

    # List output (older SHAP for binary classification)
    if isinstance(vals, list):
        vals = np.asarray(vals[1])
        base_val = float(np.asarray(base[1]).ravel()[0]) if isinstance(base, (list, np.ndarray)) else float(base)
        return vals, base_val

    vals = np.asarray(vals)
    if vals.ndim == 3:
        # Shape: (n_samples, n_features, 2)
        vals = vals[:, :, 1]
        base_arr = np.asarray(base)
        base_val = float(base_arr[1]) if base_arr.ndim == 1 and len(base_arr) == 2 else float(base_arr.ravel()[-1])
        return vals, base_val

    base_arr = np.asarray(base)
    base_val = float(base_arr.ravel()[0]) if base_arr.size > 0 else 0.0
    return vals, base_val


class ChurnExplainer:
    """Wrapper around SHAP for explaining a fitted churn pipeline."""

    def __init__(self, pipeline: Pipeline, background_df: pd.DataFrame, max_background: int = 200):
        self.pipeline = pipeline
        self.preprocessor, self.estimator = _extract_pipeline_parts(pipeline)
        self.feature_names = get_feature_names(self.preprocessor)

        bg_clean = prepare_feature_matrix(background_df)
        if len(bg_clean) > max_background:
            bg_clean = bg_clean.sample(n=max_background, random_state=42)
        self.background_transformed = self.preprocessor.transform(bg_clean)

        if isinstance(self.estimator, LogisticRegression):
            self.explainer_type = "LinearExplainer"
            self.explainer = shap.LinearExplainer(
                self.estimator,
                self.background_transformed,
            )
        elif _is_tree_model(self.estimator):
            self.explainer_type = "TreeExplainer"
            self.explainer = shap.TreeExplainer(self.estimator)
        else:
            self.explainer_type = "KernelExplainer"
            def predict_fn(arr: np.ndarray) -> np.ndarray:
                return self.estimator.predict_proba(arr)[:, 1]
            self.explainer = shap.KernelExplainer(
                predict_fn,
                shap.sample(self.background_transformed, min(50, len(self.background_transformed))),
            )

    def explain_dataframe(
        self, df: pd.DataFrame
    ) -> Tuple[np.ndarray, float, np.ndarray, List[str]]:
        """Compute SHAP values for all rows in a raw feature DataFrame.

        Returns:
            `(shap_matrix, base_value, X_transformed, feature_names)`
        """
        X_clean = prepare_feature_matrix(df)
        X_transformed = self.preprocessor.transform(X_clean)

        raw_shap = self.explainer.shap_values(X_transformed)
        expected = getattr(self.explainer, "expected_value", 0.0)
        shap_matrix, base_value = _extract_positive_class_shap(raw_shap, expected)
        return shap_matrix, base_value, X_transformed, self.feature_names

    def global_importance(self, df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
        """Compute global mean(|SHAP|) feature importance ranking."""
        shap_matrix, _, _, names = self.explain_dataframe(df)
        mean_abs = np.mean(np.abs(shap_matrix), axis=0)
        mean_signed = np.mean(shap_matrix, axis=0)
        imp_df = pd.DataFrame(
            {
                "feature": names,
                "mean_abs_shap": np.round(mean_abs, 5),
                "mean_shap": np.round(mean_signed, 5),
            }
        ).sort_values("mean_abs_shap", ascending=False)
        return imp_df.head(top_n).reset_index(drop=True)

    def explain_single(
        self, customer_df: pd.DataFrame, top_n: int = 8
    ) -> ExplanationResult:
        """Generate an individual SHAP explanation for a single-row DataFrame."""
        if len(customer_df) != 1:
            raise ValueError("explain_single expects a DataFrame with exactly 1 row.")

        shap_matrix, base_value, X_transformed, names = self.explain_dataframe(customer_df)
        row_shap = shap_matrix[0]
        row_vals = X_transformed[0]
        prob = float(self.pipeline.predict_proba(prepare_feature_matrix(customer_df))[0, 1])

        order = np.argsort(np.abs(row_shap))[::-1][:top_n]
        top_contributors: List[Dict[str, Any]] = []
        raw_record = customer_df.iloc[0].to_dict()

        for idx in order:
            feat_name = names[idx]
            sv = float(row_shap[idx])
            direction = (
                "increases_churn_risk" if sv >= 0 else "decreases_churn_risk"
            )
            # Match original readable value if it's a numeric column
            if feat_name in raw_record:
                display_val = str(raw_record[feat_name])
            else:
                display_val = "Yes (active)" if row_vals[idx] >= 0.5 else "No (inactive)"
            top_contributors.append(
                {
                    "feature": feat_name,
                    "value": display_val,
                    "shap_value": round(sv, 4),
                    "direction": direction,
                }
            )

        return ExplanationResult(
            base_value=round(float(base_value), 4),
            prediction_logit_or_prob=round(prob, 4),
            feature_names=names,
            feature_values_transformed=row_vals,
            raw_input_summary={k: str(v) for k, v in raw_record.items()},
            shap_values=row_shap,
            top_contributors=top_contributors,
        )
