"""FastAPI route definitions for churn prediction, batch scoring, and model metadata."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request, status

from app.schemas.customer import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    CustomerInput,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
)
from app.services.prediction import ChurnPredictor

router = APIRouter()


def _get_predictor(request: Request) -> ChurnPredictor:
    """Retrieve the shared ChurnPredictor instance stored on app state."""
    predictor: Optional[ChurnPredictor] = getattr(request.app.state, "predictor", None)
    if predictor is None or not predictor.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Churn prediction model is not loaded. "
                "Train the model first by running `python scripts/train_model.py`."
            ),
        )
    return predictor


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(request: Request) -> HealthResponse:
    """Check whether the API server is running and the model pipeline is loaded."""
    predictor: Optional[ChurnPredictor] = getattr(request.app.state, "predictor", None)
    loaded = predictor is not None and predictor.is_loaded
    model_name = predictor.metadata.get("model_name") if loaded and predictor else None
    return HealthResponse(
        status="healthy" if loaded else "degraded",
        model_loaded=loaded,
        model_name=model_name,
    )


@router.get("/model-info", response_model=ModelInfoResponse, tags=["Model"])
def get_model_info(request: Request) -> ModelInfoResponse:
    """Return metadata, thresholds, features used, and evaluation metrics."""
    predictor = _get_predictor(request)
    meta = predictor.metadata
    return ModelInfoResponse(
        model_name=meta.get("model_name", "unknown"),
        version=meta.get("version", "1.0.0"),
        trained_at=meta.get("trained_at", "unknown"),
        decision_threshold=float(predictor.decision_threshold),
        risk_thresholds={
            "medium": float(predictor.risk_medium_threshold),
            "high": float(predictor.risk_high_threshold),
        },
        features_used=meta.get("features_used", []),
        excluded_columns=meta.get("excluded_columns", []),
        test_metrics=meta.get("test_metrics", {}),
        validation_metrics=meta.get("validation_metrics", {}),
        disclaimer=meta.get(
            "disclaimer",
            "Risk estimates based on historical attributes, not guaranteed customer behavior.",
        ),
    )


@router.post("/predict", response_model=PredictionResponse, tags=["Predictions"])
def predict_single(
    customer: CustomerInput,
    request: Request,
    explain: bool = Query(
        default=False,
        description="If true, include top SHAP feature contributions for this prediction.",
    ),
) -> PredictionResponse:
    """Predict churn probability and risk category for a single customer."""
    predictor = _get_predictor(request)
    try:
        result = predictor.predict_one(
            customer.to_feature_dict(),
            include_explanation=explain,
            top_n_factors=5,
        )
        return PredictionResponse(**result)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Invalid customer input: {exc}",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed unexpectedly: {exc}",
        ) from exc


@router.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Predictions"])
def predict_batch(
    payload: BatchPredictionRequest,
    request: Request,
) -> BatchPredictionResponse:
    """Predict churn probabilities and risk categories for up to 1,000 customers."""
    predictor = _get_predictor(request)
    try:
        records = [item.to_feature_dict() for item in payload.customers]
        result = predictor.predict_batch(records)
        return BatchPredictionResponse(**result)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Invalid batch input: {exc}",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed unexpectedly: {exc}",
        ) from exc
