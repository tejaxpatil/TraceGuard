
from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "scenario_classifier.joblib"

FEATURES = [
    "cpu_percent",
    "memory_percent",
    "latency_ms",
    "error_rate",
    "request_rate",
    "service_name",
]


class TraceGuardPredictor:

    def __init__(self, model_path=MODEL_PATH):
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Trained model not found: {model_path}"
            )

        self.model = joblib.load(model_path)

    def predict(self, telemetry: dict) -> dict:
        missing = set(FEATURES) - set(telemetry)

        if missing:
            raise ValueError(
                f"Missing telemetry fields: {sorted(missing)}"
            )

        input_df = pd.DataFrame(
            [{feature: telemetry[feature] for feature in FEATURES}]
        )

        probabilities = self.model.predict_proba(input_df)[0]
        classes = self.model.named_steps["classifier"].classes_

        ranked = sorted(
            zip(classes, probabilities),
            key=lambda item: item[1],
            reverse=True,
        )

        predicted_scenario = str(ranked[0][0])

        return {
            "predicted_scenario": predicted_scenario,
            "confidence": round(float(ranked[0][1]), 4),
            "top_predictions": [
                {
                    "scenario": str(label),
                    "probability": round(float(probability), 4),
                }
                for label, probability in ranked[:3]
            ],
        }
