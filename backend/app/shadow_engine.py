"""Loads Task 60 candidate artifacts and runs isolated shadow predictions."""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CANDIDATE_DIR = PROJECT_ROOT / "reports" / "task60" / "candidates"
DEFAULT_CLASSIFIER_PATH = DEFAULT_CANDIDATE_DIR / "task60_event_classifier_candidate.joblib"
DEFAULT_ANOMALY_PATH = DEFAULT_CANDIDATE_DIR / "task60_anomaly_detector_candidate.joblib"
DEFAULT_ANOMALY_THRESHOLD = 0.04978680397650337
CLASSIFIER_FEATURES = [
    "cpu_percent", "memory_percent", "latency_ms", "error_rate",
    "request_rate", "service_name",
]
ANOMALY_FEATURES = [
    "cpu_percent", "memory_percent", "latency_ms", "error_rate", "request_rate",
]


class ShadowModelEngine:
    def __init__(
        self,
        classifier_path: str | Path | None = None,
        anomaly_path: str | Path | None = None,
        anomaly_threshold: float | None = None,
    ) -> None:
        self.classifier_path = Path(
            classifier_path or os.getenv("TRACEGUARD_SHADOW_CLASSIFIER_PATH", str(DEFAULT_CLASSIFIER_PATH))
        )
        self.anomaly_path = Path(
            anomaly_path or os.getenv("TRACEGUARD_SHADOW_ANOMALY_PATH", str(DEFAULT_ANOMALY_PATH))
        )
        self.anomaly_threshold = float(
            anomaly_threshold if anomaly_threshold is not None
            else os.getenv("TRACEGUARD_SHADOW_ANOMALY_THRESHOLD", str(DEFAULT_ANOMALY_THRESHOLD))
        )
        missing = [str(path) for path in (self.classifier_path, self.anomaly_path) if not path.is_file()]
        if missing:
            raise FileNotFoundError("Shadow candidate artifact(s) not found: " + ", ".join(missing))

        self.classifier = joblib.load(self.classifier_path)
        self.anomaly_detector = joblib.load(self.anomaly_path)
        if not callable(getattr(self.classifier, "predict_proba", None)):
            raise TypeError("Shadow classifier must expose predict_proba().")
        if not callable(getattr(self.anomaly_detector, "decision_function", None)):
            raise TypeError("Shadow anomaly detector must expose decision_function().")
        if not hasattr(self.classifier, "named_steps") or "classifier" not in self.classifier.named_steps:
            raise TypeError("Unexpected classifier pipeline: expected named step 'classifier'.")

    def analyze(self, telemetry: dict[str, Any]) -> dict[str, Any]:
        missing = set(CLASSIFIER_FEATURES) - set(telemetry)
        if missing:
            raise ValueError(f"Missing shadow telemetry fields: {sorted(missing)}")

        classifier_frame = pd.DataFrame([
            {key: telemetry[key] for key in CLASSIFIER_FEATURES}
        ])
        anomaly_frame = pd.DataFrame([
            {key: float(telemetry[key]) for key in ANOMALY_FEATURES}
        ])

        total_start = time.perf_counter()
        classifier_start = time.perf_counter()
        probabilities = self.classifier.predict_proba(classifier_frame)[0]
        classifier_ms = (time.perf_counter() - classifier_start) * 1000.0

        classes = self.classifier.named_steps["classifier"].classes_
        ranked = sorted(
            zip(classes, probabilities), key=lambda pair: float(pair[1]), reverse=True
        )
        predicted_scenario = str(ranked[0][0])
        confidence = float(ranked[0][1])

        anomaly_start = time.perf_counter()
        anomaly_score = -float(self.anomaly_detector.decision_function(anomaly_frame)[0])
        anomaly_ms = (time.perf_counter() - anomaly_start) * 1000.0
        is_anomaly = bool(anomaly_score > self.anomaly_threshold)
        total_ms = (time.perf_counter() - total_start) * 1000.0

        return {
            "model_family": "task60_event_level_candidates",
            "classifier_artifact": self.classifier_path.name,
            "anomaly_artifact": self.anomaly_path.name,
            "predicted_scenario": predicted_scenario,
            "classification_confidence": round(confidence, 6),
            "top_predictions": [
                {"scenario": str(label), "probability": round(float(probability), 6)}
                for label, probability in ranked[:3]
            ],
            "is_anomaly": is_anomaly,
            "anomaly_score": round(anomaly_score, 6),
            "anomaly_threshold": self.anomaly_threshold,
            "timings_ms": {
                "classifier": round(classifier_ms, 4),
                "anomaly": round(anomaly_ms, 4),
                "total": round(total_ms, 4),
            },
        }
