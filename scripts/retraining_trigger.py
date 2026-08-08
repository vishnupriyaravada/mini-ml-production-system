def should_retrain(
    new_days_of_data,
    recent_auc,
    baseline_auc,
    max_drift_percent,
):
    """
    Decide whether the churn model should be retrained.

    Retraining is triggered when:
    1. Enough new data has accumulated, OR
    2. Recent model AUC has dropped significantly, OR
    3. Feature drift exceeds the allowed threshold.
    """

    # Trigger 1: scheduled retraining
    if new_days_of_data >= 30:
        return True, "30 or more new days of data"

    # Trigger 2: model performance degradation
    if recent_auc < baseline_auc - 0.05:
        return True, "recent AUC dropped by more than 0.05"

    # Trigger 3: data drift
    if max_drift_percent > 20:
        return True, "feature drift exceeded 20%"

    return False, "no retraining condition met"


def main():

    # Example monitoring values.
    new_days = 10
    recent_auc = 0.84
    baseline_auc = 0.845
    max_drift = 0.99

    retrain, reason = should_retrain(
        new_days_of_data=new_days,
        recent_auc=recent_auc,
        baseline_auc=baseline_auc,
        max_drift_percent=max_drift,
    )

    print("=== RETRAINING DECISION ===")
    print(f"Retrain: {retrain}")
    print(f"Reason: {reason}")


if __name__ == "__main__":
    main()