from pathlib import Path

import joblib
import pandas as pd

from src.features import create_features
from scripts.retraining_trigger import should_retrain


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "telco_churn_processed.csv"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "churn_model.joblib"
)


def test_feature_engineering():
    df = pd.read_csv(DATA_PATH)

    result = create_features(df)

    expected_features = [
        "avg_monthly_spend",
        "service_count",
        "monthly_vs_average_ratio",
        "tenure_bucket",
        "month_to_month_contract",
        "electronic_payment",
        "senior_citizen",
        "household_support",
    ]

    for feature in expected_features:
        assert feature in result.columns


def test_model_can_predict():
    model = joblib.load(MODEL_PATH)

    df = pd.read_csv(DATA_PATH)

    df = create_features(df)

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

    sample = df[feature_columns].iloc[[0]]

    prediction = model.predict(sample)

    assert len(prediction) == 1
    assert prediction[0] in [0, 1]


def test_retraining_trigger():
    retrain, reason = should_retrain(
        new_days_of_data=40,
        recent_auc=0.84,
        baseline_auc=0.845,
        max_drift_percent=1.0,
    )

    assert retrain is True
    assert "30" in reason


def test_no_retraining_when_metrics_are_healthy():
    retrain, reason = should_retrain(
        new_days_of_data=10,
        recent_auc=0.84,
        baseline_auc=0.845,
        max_drift_percent=1.0,
    )

    assert retrain is False
    assert reason == "no retraining condition met"