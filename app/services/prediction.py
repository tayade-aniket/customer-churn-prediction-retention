"""Prediction service wrapping the saved Scikit-learn pipeline and metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from app.config import (
    METADATA_PATH,
    MODEL_PATH,
    RISK_HIGH_THRESHOLD,
    RISK_MEDIUM_THRESHOLD,
)
from app.services.evaluation import classify_risk
from app.services.explainability import ChurnExplainer
from app.services.preprocessing import prepare_feature_matrix


class ChurnPredictor:
    """Loads the trained churn pipeline and serves single/batch risk estimates."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        metadata_path: Path = METADATA_PATH,
        background_data_path: Optional[Path] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self.pipeline: Optional[Pipeline] = None
        self.metadata: Dict[str, Any] = {}
        self.decision_threshold: float = 0.50
        self.risk_medium_threshold: float = RISK_MEDIUM_THRESHOLD
        self.risk_high_threshold: float = RISK_HIGH_THRESHOLD
        self._explainer: Optional[ChurnExplainer] = None
        self._background_data_path = background_data_path
        self.load()

    @property
    def is_loaded(self) -> bool:
        """Return True if the trained pipeline artifact is loaded in memory."""
        return self.pipeline is not None

    def load(self) -> None:
        """Load pipeline artifact and metadata JSON from disk."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {self.model_path}. "
                "Run `python scripts/train_model.py` first."
            )
        self.pipeline = joblib.load(self.model_path)

        if self.metadata_path.exists():
            with self.metadata_path.open("r", encoding="utf-8") as fh:
                self.metadata = json.load(fh)
            self.decision_threshold = float(self.metadata.get("decision_threshold", 0.50))
            risk_cfg = self.metadata.get("risk_thresholds", {})
            self.risk_medium_threshold = float(
                risk_cfg.get("medium", RISK_MEDIUM_THRESHOLD)
            )
            self.risk_high_threshold = float(risk_cfg.get("high", RISK_HIGH_THRESHOLD))

    def _get_explainer(self) -> Optional[ChurnExplainer]:
        """Lazily build the SHAP explainer when requested."""
        if self._explainer is not None:
            return self._explainer
        if self.pipeline is None:
            return None

        bg_path = self._background_data_path
        if bg_path is None:
            default_bg = self.model_path.parent / "shap_background.csv"
            if default_bg.exists():
                bg_path = default_bg

        if bg_path is None or not bg_path.exists():
            return None

        bg_df = pd.read_csv(bg_path)
        self._explainer = ChurnExplainer(self.pipeline, bg_df)
        return self._explainer

    def predict_one(
        self,
        customer_record: Dict[str, Any],
        include_explanation: bool = False,
        top_n_factors: int = 5,
    ) -> Dict[str, Any]:
        """Generate a churn risk estimate for a single customer dictionary."""
        if self.pipeline is None:
            raise RuntimeError("Model pipeline is not loaded.")

        customer_id = str(customer_record.get("customerID", "UNKNOWN"))
        df_row = pd.DataFrame([customer_record])
        X = prepare_feature_matrix(df_row)
        prob = float(self.pipeline.predict_proba(X)[0, 1])
        prob = min(max(prob, 0.0), 1.0)

        result: Dict[str, Any] = {
            "customer_id": customer_id,
            "churn_probability": round(prob, 4),
            "risk_category": classify_risk(
                prob,
                medium_threshold=self.risk_medium_threshold,
                high_threshold=self.risk_high_threshold,
            ),
            "predicted_churn": bool(prob >= self.decision_threshold),
            "decision_threshold": round(self.decision_threshold, 4),
            "disclaimer": (
                "Risk estimate based on historical attributes, not a guarantee of customer behavior."
            ),
        }

        if include_explanation:
            explainer = self._get_explainer()
            if explainer is not None:
                exp = explainer.explain_single(df_row, top_n=top_n_factors)
                result["top_factors"] = exp.top_contributors
            else:
                result["top_factors"] = None

        return result

    def predict_batch(self, customer_records: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate churn risk estimates for a list of customer dictionaries."""
        if self.pipeline is None:
            raise RuntimeError("Model pipeline is not loaded.")
        if not customer_records:
            raise ValueError("customer_records must contain at least one customer.")

        df_batch = pd.DataFrame(customer_records)
        customer_ids = [
            str(r.get("customerID", f"ROW_{i}")) for i, r in enumerate(customer_records)
        ]
        X = prepare_feature_matrix(df_batch)
        probs = self.pipeline.predict_proba(X)[:, 1]

        predictions: List[Dict[str, Any]] = []
        risk_summary: Dict[str, int] = {"Low": 0, "Medium": 0, "High": 0}

        for cid, raw_p in zip(customer_ids, probs):
            p = min(max(float(raw_p), 0.0), 1.0)
            tier = classify_risk(
                p,
                medium_threshold=self.risk_medium_threshold,
                high_threshold=self.risk_high_threshold,
            )
            risk_summary[tier] += 1
            predictions.append(
                {
                    "customer_id": cid,
                    "churn_probability": round(p, 4),
                    "risk_category": tier,
                    "predicted_churn": bool(p >= self.decision_threshold),
                    "decision_threshold": round(self.decision_threshold, 4),
                    "disclaimer": (
                        "Risk estimate based on historical attributes, not a guarantee of customer behavior."
                    ),
                }
            )

        return {
            "total_customers": len(predictions),
            "decision_threshold": round(self.decision_threshold, 4),
            "risk_summary": risk_summary,
            "predictions": predictions,
        }
