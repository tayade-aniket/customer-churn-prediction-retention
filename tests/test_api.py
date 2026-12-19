"""Integration tests for FastAPI prediction endpoints."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.config import MODEL_PATH
from app.main import create_app


def _valid_payload(customer_id: str = "API-001") -> dict:
    return {
        "customerID": customer_id,
        "gender": "Female",
        "SeniorCitizen": 0,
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


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Trained model not present yet")
def test_health_and_model_info_endpoints() -> None:
    app = create_app()
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        body = r_health.json()
        assert body["status"] == "healthy"
        assert body["model_loaded"] is True

        r_info = client.get("/model-info")
        assert r_info.status_code == 200
        info = r_info.json()
        assert "customerID" in info["excluded_columns"]
        assert "customerID" not in info["features_used"]
        assert 0.0 < info["decision_threshold"] < 1.0


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Trained model not present yet")
def test_predict_single_and_batch() -> None:
    app = create_app()
    with TestClient(app) as client:
        r_single = client.post("/predict?explain=true", json=_valid_payload("CUST-123"))
        assert r_single.status_code == 200
        data = r_single.json()
        assert data["customer_id"] == "CUST-123"
        assert 0.0 <= data["churn_probability"] <= 1.0
        assert data["risk_category"] in {"Low", "Medium", "High"}
        assert isinstance(data["predicted_churn"], bool)
        assert data["top_factors"] is not None and len(data["top_factors"]) == 5

        payload_null_total = _valid_payload("CUST-NEW")
        payload_null_total["tenure"] = 0
        payload_null_total["TotalCharges"] = None
        r_null = client.post("/predict", json=payload_null_total)
        assert r_null.status_code == 200

        r_batch = client.post(
            "/predict/batch",
            json={"customers": [_valid_payload("B1"), payload_null_total]},
        )
        assert r_batch.status_code == 200
        batch_body = r_batch.json()
        assert batch_body["total_customers"] == 2
        assert len(batch_body["predictions"]) == 2


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Trained model not present yet")
def test_invalid_requests_return_422_with_readable_errors() -> None:
    app = create_app()
    with TestClient(app) as client:
        # Missing required field
        bad_missing = _valid_payload()
        del bad_missing["Contract"]
        r1 = client.post("/predict", json=bad_missing)
        assert r1.status_code == 422
        assert "details" in r1.json()

        # Invalid category value & out-of-range tenure
        bad_vals = _valid_payload()
        bad_vals["Contract"] = "Ten year"
        bad_vals["tenure"] = -5
        r2 = client.post("/predict", json=bad_vals)
        assert r2.status_code == 422
        assert len(r2.json()["details"]) >= 2

        # Empty batch list
        r3 = client.post("/predict/batch", json={"customers": []})
        assert r3.status_code == 422
