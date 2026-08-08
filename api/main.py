from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from src.features import create_features


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.joblib"


# ---------------------------------------------------------
# Load model once when API starts
# ---------------------------------------------------------

model = joblib.load(MODEL_PATH)

MODEL_VERSION = "random_forest_v1"


# ---------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------

app = FastAPI(
    title="Telco Customer Churn Prediction API",
    version="1.0.0",
)


# ---------------------------------------------------------
# Request schema
# ---------------------------------------------------------

class CustomerRequest(BaseModel):
    customerID: str
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


# ---------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_version": MODEL_VERSION,
    }


# ---------------------------------------------------------
# Prediction endpoint
# ---------------------------------------------------------

@app.post("/predict")
def predict(customer: CustomerRequest):

    # Convert request to DataFrame.
    input_data = pd.DataFrame(
        [customer.model_dump()]
    )

    # Apply the SAME feature engineering used during training.
    input_data = create_features(input_data)

    # Select the features expected by the trained pipeline.
    feature_columns = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "avg_monthly_spend",
        "service_count",
        "monthly_vs_average_ratio",
        "month_to_month_contract",
        "electronic_payment",
        "senior_citizen",
        "household_support",
        "gender",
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
        "tenure_bucket",
    ]

    input_data = input_data[feature_columns]

    # Make prediction.
    prediction = int(model.predict(input_data)[0])

    probability = float(
        model.predict_proba(input_data)[0][1]
    )

    return {
        "prediction": "Yes" if prediction == 1 else "No",
        "churn_probability": round(probability, 4),
        "model_version": MODEL_VERSION,
    }