from pathlib import Path
from datetime import datetime
import shutil
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA = PROJECT_ROOT / "data" / "raw" / "telco_churn.csv"
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed" / "telco_churn_processed.csv"
LOG_FILE = PROJECT_ROOT / "artifacts" / "logs" / "ingestion.log"


REQUIRED_COLUMNS = {
    "customerID",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
}


def ingest_data():
    """Read, validate and save the Telco churn dataset."""

    if not RAW_DATA.exists():
        raise FileNotFoundError(f"Dataset not found: {RAW_DATA}")

    df = pd.read_csv(RAW_DATA)

    missing_columns = REQUIRED_COLUMNS - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing_columns)}"
        )

    rows_before = len(df)

    # Convert TotalCharges to numeric.
    # Some versions of the dataset contain blank values.
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    # Remove rows without a target.
    df = df.dropna(subset=["Churn"])

    PROCESSED_DATA.parent.mkdir(parents=True, exist_ok=True)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(PROCESSED_DATA, index=False)

    timestamp = datetime.now().isoformat(timespec="seconds")

    log_message = (
        f"{timestamp} | "
        f"source={RAW_DATA.name} | "
        f"rows_read={rows_before} | "
        f"rows_saved={len(df)} | "
        f"output={PROCESSED_DATA}"
    )

    with open(LOG_FILE, "a", encoding="utf-8") as file:
        file.write(log_message + "\n")

    print(log_message)

    return df


if __name__ == "__main__":
    ingest_data()