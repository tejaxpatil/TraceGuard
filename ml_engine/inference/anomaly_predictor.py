
from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "anomaly_detector.joblib"

FEATURES = [
    "cpu_percent",
    "memory_percent",
    "latency_ms",
    "error_rate",
    "request_rate",
]


class TraceGuardAnomalyDetector:

    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Anomaly model not found: {MODEL_PATH}"
            )

        self.model = joblib.load(MODEL_PATH)

    def predict(self, telemetry: dict) -> dict:
        missing = set(FEATURES) - set(telemetry)

        if missing:
            raise ValueError(
                f"Missing fields: {sorted(missing)}"
            )

        data = pd.DataFrame([
            {feature: float(telemetry[feature]) for feature in FEATURES}
        ])

        prediction = int(self.model.predict(data)[0])
        anomaly_score = float(
            self.model.decision_function(data)[0]
        )

        return {
            "is_anomaly": prediction == -1,
            "status": (
                "anomaly" if prediction == -1 else "normal"
            ),
            "anomaly_score": round(anomaly_score, 6),
        }
