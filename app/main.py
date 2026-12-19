"""FastAPI application entrypoint for the Customer Churn Prediction & Retention System."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.predictions import router as prediction_router
from app.config import LOG_LEVEL, METADATA_PATH, MODEL_PATH
from app.services.prediction import ChurnPredictor

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("churn_api")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the trained ML pipeline once on startup."""
    try:
        predictor = ChurnPredictor(model_path=MODEL_PATH, metadata_path=METADATA_PATH)
        app.state.predictor = predictor
        logger.info(
            "Loaded churn pipeline '%s' (threshold=%.2f)",
            predictor.metadata.get("model_name", "unknown"),
            predictor.decision_threshold,
        )
    except FileNotFoundError as exc:
        app.state.predictor = None
        logger.warning("Model artifact not found at startup: %s", exc)
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    application = FastAPI(
        title="Customer Churn Prediction & Retention API",
        description=(
            "Practical ML API serving churn probability estimates, configurable risk tiers, "
            "and optional SHAP feature explanations for subscription customers. "
            "Predictions represent estimated risk, not guaranteed outcomes."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    # Allow local Streamlit dashboard or web clients during development
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        readable_errors = []
        for err in exc.errors():
            loc = ".".join(str(x) for x in err.get("loc", []))
            msg = err.get("msg", "Invalid value")
            readable_errors.append({"field": loc, "message": msg})
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={
                "error": "Validation failed for incoming request.",
                "details": readable_errors,
            },
        )

    @application.get("/", tags=["System"])
    def root() -> dict:
        return {
            "service": "Customer Churn Prediction & Retention API",
            "docs": "/docs",
            "endpoints": ["/health", "/model-info", "/predict", "/predict/batch"],
        }

    application.include_router(prediction_router)
    return application


app = create_app()
