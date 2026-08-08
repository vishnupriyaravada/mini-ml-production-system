from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import create_features


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "telco_churn_processed.csv"
)

MODEL_DIR = PROJECT_ROOT / "models"
EVAL_DIR = PROJECT_ROOT / "artifacts" / "eval"


# ---------------------------------------------------------
# Feature configuration
# ---------------------------------------------------------

TARGET = "Churn"

NUMERIC_FEATURES = [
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
]

CATEGORICAL_FEATURES = [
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


# ---------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------

def build_preprocessor():
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


# ---------------------------------------------------------
# Model evaluation
# ---------------------------------------------------------

def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": round(
            accuracy_score(y_test, predictions), 4
        ),
        "precision": round(
            precision_score(y_test, predictions, zero_division=0), 4
        ),
        "recall": round(
            recall_score(y_test, predictions, zero_division=0), 4
        ),
        "roc_auc": round(
            roc_auc_score(y_test, probabilities), 4
        ),
    }


# ---------------------------------------------------------
# Main training pipeline
# ---------------------------------------------------------

def main():

    print("Loading training data...")

    df = pd.read_csv(DATA_PATH)

    print(f"Loaded {len(df)} rows.")

    # Create the same features that will later be used by the API.
    df = create_features(df)

    # Remove rows where the target is unavailable.
    df = df.dropna(subset=[TARGET])

    # Convert target:
    # Yes -> 1
    # No  -> 0
    y = df[TARGET].map({"Yes": 1, "No": 0})

    feature_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    X = df[feature_columns]

    print(f"Using {len(feature_columns)} model features.")

    # -----------------------------------------------------
    # Train/test split
    # -----------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print(f"Training rows: {len(X_train)}")
    print(f"Test rows: {len(X_test)}")

    # -----------------------------------------------------
    # Baseline model
    # -----------------------------------------------------

    baseline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                LogisticRegression(
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )

    print("\nTraining baseline Logistic Regression...")

    baseline.fit(X_train, y_train)

    baseline_metrics = evaluate_model(
        baseline,
        X_test,
        y_test,
    )

    # -----------------------------------------------------
    # Candidate model
    # -----------------------------------------------------

    candidate = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=8,
                    min_samples_leaf=5,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    print("Training candidate Random Forest...")

    candidate.fit(X_train, y_train)

    candidate_metrics = evaluate_model(
        candidate,
        X_test,
        y_test,
    )

    # -----------------------------------------------------
    # Model comparison
    # -----------------------------------------------------

    print("\n==============================")
    print("MODEL EVALUATION")
    print("==============================")

    print("\nBaseline - Logistic Regression")
    for metric, value in baseline_metrics.items():
        print(f"{metric}: {value}")

    print("\nCandidate - Random Forest")
    for metric, value in candidate_metrics.items():
        print(f"{metric}: {value}")

    # -----------------------------------------------------
    # Promotion rule
    # -----------------------------------------------------
    #
    # Promote candidate if:
    # 1. Candidate ROC AUC >= 0.80
    # 2. Candidate is not more than 0.01 worse than baseline
    #
    # In practice, we would tune this threshold based on
    # business requirements and validation results.
    # -----------------------------------------------------

    candidate_auc = candidate_metrics["roc_auc"]
    baseline_auc = baseline_metrics["roc_auc"]

    promote_candidate = (
        candidate_auc >= 0.80
        and candidate_auc >= baseline_auc - 0.01
    )

    if promote_candidate:
        selected_model = candidate
        selected_version = "random_forest_v1"

        print("\nPromotion decision: CANDIDATE")
    else:
        selected_model = baseline
        selected_version = "logistic_regression_v1"

        print("\nPromotion decision: BASELINE")

    # -----------------------------------------------------
    # Save directories
    # -----------------------------------------------------

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------
    # Save selected model
    # -----------------------------------------------------

    model_path = MODEL_DIR / "churn_model.joblib"

    joblib.dump(
        selected_model,
        model_path,
    )

    # -----------------------------------------------------
    # Save evaluation report
    # -----------------------------------------------------

    report = {
        "dataset": str(DATA_PATH),
        "target": TARGET,
        "random_seed": 42,
        "test_size": 0.20,
        "training_rows": len(X_train),
        "test_rows": len(X_test),
        "features": feature_columns,
        "baseline": {
            "model": "LogisticRegression",
            "metrics": baseline_metrics,
        },
        "candidate": {
            "model": "RandomForestClassifier",
            "metrics": candidate_metrics,
        },
        "promotion": {
            "selected_model": selected_version,
            "candidate_promoted": promote_candidate,
            "rule": (
                "Promote candidate when ROC AUC >= 0.80 "
                "and candidate ROC AUC is not more than "
                "0.01 below baseline."
            ),
        },
    }

    report_path = EVAL_DIR / "evaluation_report.json"

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
        )

    print("\n==============================")
    print("ARTIFACTS SAVED")
    print("==============================")
    print(f"Model: {model_path}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()