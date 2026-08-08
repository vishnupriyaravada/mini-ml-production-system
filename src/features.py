from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create features used by both offline training and online inference.
    """

    data = df.copy()

    # Ensure numeric columns are actually numeric.
    data["tenure"] = pd.to_numeric(data["tenure"], errors="coerce")
    data["MonthlyCharges"] = pd.to_numeric(
        data["MonthlyCharges"], errors="coerce"
    )
    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"], errors="coerce"
    )

    # ---------------------------------------------------------
    # Feature 1: Average monthly spend over customer lifetime
    # ---------------------------------------------------------
    data["avg_monthly_spend"] = (
        data["TotalCharges"] / data["tenure"].replace(0, 1)
    )

    # ---------------------------------------------------------
    # Feature 2: Number of subscribed services
    # ---------------------------------------------------------
    service_columns = [
        "PhoneService",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]

    existing_service_columns = [
        column for column in service_columns if column in data.columns
    ]

    data["service_count"] = (
        data[existing_service_columns]
        .replace(
            {
                "Yes": 1,
                "No": 0,
                "No internet service": 0,
                "No phone service": 0,
            }
        )
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        .sum(axis=1)
    )

    # ---------------------------------------------------------
    # Feature 3: Monthly charge relative to lifetime average
    # ---------------------------------------------------------
    data["monthly_vs_average_ratio"] = (
        data["MonthlyCharges"]
        / data["avg_monthly_spend"].replace(0, pd.NA)
    )

    # ---------------------------------------------------------
    # Feature 4: Tenure bucket
    # ---------------------------------------------------------
    data["tenure_bucket"] = pd.cut(
        data["tenure"],
        bins=[-1, 6, 12, 24, 48, float("inf")],
        labels=[
            "0-6",
            "7-12",
            "13-24",
            "25-48",
            "49+",
        ],
    ).astype(str)

    # ---------------------------------------------------------
    # Feature 5: Contract risk indicator
    # ---------------------------------------------------------
    data["month_to_month_contract"] = (
        data["Contract"]
        .astype(str)
        .eq("Month-to-month")
        .astype(int)
    )

    # ---------------------------------------------------------
    # Feature 6: Electronic payment indicator
    # ---------------------------------------------------------
    data["electronic_payment"] = (
        data["PaymentMethod"]
        .astype(str)
        .str.contains("electronic check", case=False, na=False)
        .astype(int)
    )

    # ---------------------------------------------------------
    # Feature 7: Senior citizen indicator
    # ---------------------------------------------------------
    data["senior_citizen"] = pd.to_numeric(
        data["SeniorCitizen"], errors="coerce"
    ).fillna(0).astype(int)

    # ---------------------------------------------------------
    # Feature 8: Partner/dependent household indicator
    # ---------------------------------------------------------
    data["household_support"] = (
        data["Partner"].eq("Yes").astype(int)
        + data["Dependents"].eq("Yes").astype(int)
    )

    return data