
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)


ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = ROOT / "data" / "processed" / "traceguard_dataset.csv"
MODEL_PATH = ROOT / "models" / "anomaly_detector.joblib"
REPORT_DIR = ROOT / "reports"

FEATURES = [
    "cpu_percent",
    "memory_percent",
    "latency_ms",
    "error_rate",
    "request_rate",
]


def main():
    df = pd.read_csv(DATASET_PATH)

    model = joblib.load(MODEL_PATH)

    # Ground truth: normal baseline = 0, simulated fault = 1
    y_true = (df["scenario"] != "normal").astype(int)

    predictions = model.predict(df[FEATURES])

    # Isolation Forest: -1 = anomaly, 1 = normal
    y_pred = (predictions == -1).astype(int)

    print("\n===== ANOMALY DETECTION EVALUATION =====")
    print(f"Total records: {len(df)}")
    print(f"Actual normal records: {(y_true == 0).sum()}")
    print(f"Actual anomaly records: {(y_true == 1).sum()}")
    print(f"Detected anomalies: {y_pred.sum()}")

    print(f"\nAccuracy: {accuracy_score(y_true, y_pred):.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=["Normal", "Anomaly"],
            zero_division=0,
        )
    )

    matrix = confusion_matrix(y_true, y_pred)

    print("Confusion Matrix:")
    print(
        pd.DataFrame(
            matrix,
            index=["Actual Normal", "Actual Anomaly"],
            columns=["Predicted Normal", "Predicted Anomaly"],
        )
    )

    results = df[["scenario", "service_name"]].copy()
    results["actual_anomaly"] = y_true
    results["predicted_anomaly"] = y_pred

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = REPORT_DIR / "anomaly_evaluation.csv"
    results.to_csv(output_path, index=False)

    print(f"\nDetailed results saved to: {output_path}")


if __name__ == "__main__":
    main()
