"""Pydantic request and response schemas for the FastAPI backend."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class CustomerInput(BaseModel):
    """Input schema representing a single customer's attributes."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "customerID": "CUST001",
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
        }
    )

    customerID: str = Field(..., min_length=1, max_length=64, description="Unique customer identifier (not used as a model feature).")
    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1] = Field(..., description="0 = No, 1 = Yes")
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(..., ge=0, le=120, description="Number of months the customer has stayed with the company.")
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(..., ge=0.0, le=500.0, description="Current monthly charge in USD.")
    TotalCharges: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=20000.0,
        description="Cumulative charges. May be omitted/null for brand-new customers (tenure == 0).",
    )

    @field_validator("customerID")
    @classmethod
    def strip_customer_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("customerID must not be empty or whitespace.")
        return cleaned

    def to_feature_dict(self) -> Dict[str, Any]:
        """Convert request to a dict formatted for the fitted Scikit-learn pipeline."""
        data = self.model_dump()
        # Normalize SeniorCitizen to string category to match training preprocessing
        data["SeniorCitizen"] = str(data["SeniorCitizen"])
        return data


class BatchPredictionRequest(BaseModel):
    """Input schema for batch churn predictions."""

    customers: List[CustomerInput] = Field(
        ..., min_length=1, max_length=1000, description="List of customers to score (1 to 1,000)."
    )


class FeatureContribution(BaseModel):
    """Top individual feature contribution from SHAP."""

    feature: str
    value: Optional[str] = None
    shap_value: float
    direction: Literal["increases_churn_risk", "decreases_churn_risk"]


class PredictionResponse(BaseModel):
    """Prediction response for a single customer."""

    customer_id: str
    churn_probability: float = Field(..., ge=0.0, le=1.0)
    risk_category: Literal["Low", "Medium", "High"]
    predicted_churn: bool
    decision_threshold: float = Field(..., ge=0.0, le=1.0)
    disclaimer: str = Field(
        default="Risk estimate based on historical attributes, not a guarantee of customer behavior."
    )
    top_factors: Optional[List[FeatureContribution]] = None


class BatchPredictionResponse(BaseModel):
    """Prediction response for a batch of customers."""

    total_customers: int
    decision_threshold: float
    risk_summary: Dict[str, int]
    predictions: List[PredictionResponse]


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    model_loaded: bool
    model_name: Optional[str] = None


class ModelInfoResponse(BaseModel):
    """Model metadata and evaluation summary response."""

    model_name: str
    version: str
    trained_at: str
    decision_threshold: float
    risk_thresholds: Dict[str, float]
    features_used: List[str]
    excluded_columns: List[str]
    test_metrics: Dict[str, Any]
    validation_metrics: Dict[str, Any]
    disclaimer: str
