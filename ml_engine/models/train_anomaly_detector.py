
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = ROOT / "data" / "processed" / "traceguard_dataset.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "anomaly_detector.joblib"

FEATURES = [
    "cpu_percent",
    "memory_percent",
    "latency_ms",
    "error_rate",
    "request_rate",
]


def main():
    df = pd.read_csv(DATASET_PATH)

    normal_df = df[
        (df["scenario"] == "normal") &
        (df["status"] == "healthy")
    ].copy()

    X_normal = normal_df[FEATURES]

    if len(X_normal) < 20:
        raise ValueError("Insufficient normal telemetry for training.")

    detector = Pipeline([
        ("scaler", StandardScaler()),
        (
            "isolation_forest",
            IsolationForest(
                n_estimators=200,
                contamination=0.25,
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ])

    print("Training Isolation Forest on normal telemetry...")

    detector.fit(X_normal)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(detector, MODEL_PATH)

    print("\n===== ANOMALY DETECTOR TRAINED =====")
    print(f"Normal training records: {len(X_normal)}")
    print(f"Features: {FEATURES}")
    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
