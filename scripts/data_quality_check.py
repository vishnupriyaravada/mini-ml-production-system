from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAINING_DATA = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "telco_churn_processed.csv"
)


NUMERIC_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]


def check_missing_values(df):
    """Check for missing values in important numeric features."""

    print("\n=== MISSING VALUE CHECK ===")

    missing = df[NUMERIC_FEATURES].isna().sum()

    for column, count in missing.items():
        print(f"{column}: {count} missing")

    if missing.sum() > 0:
        print("WARNING: Missing values detected.")
    else:
        print("OK: No missing values in monitored numeric features.")


def check_ranges(df):
    """Check whether important values are within sensible ranges."""

    print("\n=== RANGE CHECK ===")

    checks = {
        "tenure": (0, 100),
        "MonthlyCharges": (0, 1000),
        "TotalCharges": (0, 100000),
    }

    quality_issue = False

    for column, (minimum, maximum) in checks.items():

        invalid = df[
            (df[column] < minimum)
            | (df[column] > maximum)
        ]

        print(
            f"{column}: {len(invalid)} values outside "
            f"expected range [{minimum}, {maximum}]"
        )

        if len(invalid) > 0:
            quality_issue = True

    if quality_issue:
        print("WARNING: Range issue detected.")
    else:
        print("OK: All monitored values are within expected ranges.")


def calculate_statistics(df):
    """Calculate statistics used as a simple drift baseline."""

    return df[NUMERIC_FEATURES].agg(
        ["mean", "std"]
    )


def check_drift(training_df, recent_df):
    """
    Compare training data with a recent batch.

    A simple relative mean difference is used as a lightweight
    drift indicator.
    """

    print("\n=== SIMPLE DRIFT CHECK ===")

    training_stats = calculate_statistics(training_df)
    recent_stats = calculate_statistics(recent_df)

    drift_detected = False

    for column in NUMERIC_FEATURES:

        training_mean = training_stats.loc["mean", column]
        recent_mean = recent_stats.loc["mean", column]

        if training_mean == 0:
            relative_difference = 0
        else:
            relative_difference = abs(
                recent_mean - training_mean
            ) / abs(training_mean)

        print(
            f"{column}: "
            f"training_mean={training_mean:.2f}, "
            f"recent_mean={recent_mean:.2f}, "
            f"relative_difference={relative_difference:.2%}"
        )

        # Alert if mean changes by more than 20%.
        if relative_difference > 0.20:
            print(
                f"WARNING: Potential drift detected in {column}"
            )
            drift_detected = True

    if not drift_detected:
        print("OK: No significant mean drift detected.")


def main():

    print("Loading training data...")

    df = pd.read_csv(TRAINING_DATA)

    print(f"Training dataset contains {len(df)} rows.")

    # ---------------------------------------------------------
    # Data quality checks
    # ---------------------------------------------------------

    check_missing_values(df)

    check_ranges(df)

    # ---------------------------------------------------------
    # Simulate a recent batch
    # ---------------------------------------------------------
    #
    # For this assignment we use the last 20% of the dataset
    # as a stand-in for a recent production batch.
    #
    # In a real system this would come from newly ingested data.
    # ---------------------------------------------------------

    recent_size = max(100, int(len(df) * 0.20))

    recent_df = df.tail(recent_size)

    print(
        f"\nUsing {len(recent_df)} rows as simulated recent batch."
    )

    check_drift(df, recent_df)


if __name__ == "__main__":
    main()