"""Unit tests for risk classification, evaluation helpers, and ChurnPredictor."""

from __future__ import annotations

import pytest

from app.config import MODEL_PATH
from app.services.evaluation import classify_risk, compute_classification_metrics
from app.services.prediction import ChurnPredictor


def _sample_customer(customer_id: str = "TEST001") -> dict:
    return {
        "customerID": customer_id,
        "gender": "Female",
        "SeniorCitizen": "0",
        "Partner": "No",
        "Dependents": "No",
        "tenure": 3,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.5,
        "TotalCharges": 256.5,
    }


def test_classify_risk_boundaries() -> None:
    assert classify_risk(0.10, medium_threshold=0.35, high_threshold=0.60) == "Low"
    assert classify_risk(0.35, medium_threshold=0.35, high_threshold=0.60) == "Medium"
    assert classify_risk(0.59, medium_threshold=0.35, high_threshold=0.60) == "Medium"
    assert classify_risk(0.60, medium_threshold=0.35, high_threshold=0.60) == "High"

    with pytest.raises(ValueError):
        classify_risk(0.5, medium_threshold=0.7, high_threshold=0.4)


def test_compute_classification_metrics_keys_and_values() -> None:
    metrics = compute_classification_metrics(
        y_true=[0, 0, 1, 1],
        y_prob=[0.1, 0.4, 0.6, 0.9],
        threshold=0.5,
    )
    assert metrics["accuracy"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["confusion_matrix"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Trained model not present yet")
def test_predictor_loads_and_scores_single_and_batch() -> None:
    predictor = ChurnPredictor()
    assert predictor.is_loaded is True

    single = predictor.predict_one(_sample_customer("SINGLE1"))
    assert single["customer_id"] == "SINGLE1"
    assert 0.0 <= single["churn_probability"] <= 1.0
    assert single["risk_category"] in {"Low", "Medium", "High"}
    assert isinstance(single["predicted_churn"], bool)

    # Missing TotalCharges should be imputed cleanly by the pipeline
    new_cust = _sample_customer("NEW001")
    new_cust["tenure"] = 0
    new_cust["TotalCharges"] = None
    new_res = predictor.predict_one(new_cust)
    assert 0.0 <= new_res["churn_probability"] <= 1.0

    batch = predictor.predict_batch([_sample_customer("B1"), new_cust])
    assert batch["total_customers"] == 2
    assert sum(batch["risk_summary"].values()) == 2
