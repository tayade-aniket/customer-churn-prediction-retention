"""Central configuration for paths, schema definitions, and model settings."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv

# Base project directory (customer-churn-prediction-retention/)
BASE_DIR: Path = Path(__file__).resolve().parent.parent

# Load .env file if present (never required for core ML features)
load_dotenv(BASE_DIR / ".env")

# Paths
DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_PATH: Path = BASE_DIR / os.getenv(
    "RAW_DATA_PATH", "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)
PROCESSED_DATA_DIR: Path = BASE_DIR / os.getenv("PROCESSED_DATA_DIR", "data/processed")
MODELS_DIR: Path = BASE_DIR / "models"
MODEL_PATH: Path = BASE_DIR / os.getenv("MODEL_PATH", "models/churn_pipeline.joblib")
METADATA_PATH: Path = BASE_DIR / os.getenv("METADATA_PATH", "models/model_metadata.json")
REPORTS_DIR: Path = BASE_DIR / "reports"
SCREENSHOTS_DIR: Path = BASE_DIR / "screenshots"

# API & dashboard settings
API_HOST: str = os.getenv("API_HOST", "127.0.0.1")
API_PORT: int = int(os.getenv("API_PORT", "8000"))
API_BASE_URL: str = os.getenv("API_BASE_URL", f"http://{API_HOST}:{API_PORT}")
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

# Reproducibility & splitting
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20
CV_FOLDS: int = 5

# Configurable risk-segmentation thresholds (probability cutoffs)
# Low Risk:    p < RISK_MEDIUM_THRESHOLD
# Medium Risk: RISK_MEDIUM_THRESHOLD <= p < RISK_HIGH_THRESHOLD
# High Risk:   p >= RISK_HIGH_THRESHOLD
RISK_MEDIUM_THRESHOLD: float = float(os.getenv("RISK_MEDIUM_THRESHOLD", "0.35"))
RISK_HIGH_THRESHOLD: float = float(os.getenv("RISK_HIGH_THRESHOLD", "0.60"))

# Dataset schema definitions
ID_COLUMN: str = "customerID"
TARGET_COLUMN: str = "Churn"
VALID_TARGET_VALUES: List[str] = ["Yes", "No"]

NUMERIC_COLUMNS: List[str] = ["tenure", "MonthlyCharges", "TotalCharges"]

# SeniorCitizen is encoded as 0/1 integer in the raw dataset.
# Treating it as a categorical indicator makes plots and one-hot encoding consistent.
BINARY_INT_COLUMNS: List[str] = ["SeniorCitizen"]

CATEGORICAL_COLUMNS: List[str] = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

FEATURE_COLUMNS: List[str] = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
REQUIRED_COLUMNS: List[str] = [ID_COLUMN] + FEATURE_COLUMNS + [TARGET_COLUMN]

ALLOWED_CATEGORIES: Dict[str, List[str]] = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": ["0", "1"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}

# Numeric sanity bounds used for validation checks
NUMERIC_BOUNDS: Dict[str, Dict[str, float]] = {
    "tenure": {"min": 0.0, "max": 120.0},
    "MonthlyCharges": {"min": 0.0, "max": 500.0},
    "TotalCharges": {"min": 0.0, "max": 20000.0},
}
