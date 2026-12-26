"""Task 72 inference adapter for the frozen Task 69 resilient classifier.

This adapter predicts per-service event scenarios using one explicitly
correlated 3-of-4 or 4-of-4 snapshot. It never runs production inference.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from ml_engine.inference.snapshot_correlator import SnapshotAssembly
from ml_engine.preprocessing.event_features import EventFeatureEngineer, ENGINEERED_NUMERIC_FEATURES
from ml_engine.preprocessing.resilient_cross_service_features import (
    RESILIENT_CROSS_SERVICE_FEATURES,
    add_resilient_cross_service_features,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = (
    PROJECT_ROOT / "reports" / "task69" / "candidates" /
    "task69_resilient_cross_service_classifier_candidate.joblib"
)
EXPECTED_SKLEARN_VERSION = "1.9.1"
RAW_NUMERIC = ["cpu_percent", "memory_percent", "latency_ms", "error_rate", "request_rate"]
CATEGORICAL = ["service_name"]
BASE_INPUTS = RAW_NUMERIC + CATEGORICAL
MODEL_NUMERIC = list(ENGINEERED_NUMERIC_FEATURES) + list(RESILIENT_CROSS_SERVICE_FEATURES)


class SnapshotShadowEngine:
    def __init__(self, model_path: str | Path | None = None, *, model: Any | None = None) -> None:
        self.model_path = Path(
            model_path or os.getenv("TRACEGUARD_TASK69_CLASSIFIER_PATH", str(DEFAULT_MODEL_PATH))
        )
        if model is None:
            if sklearn.__version__ != EXPECTED_SKLEARN_VERSION:
                raise RuntimeError(
                    f"Task 69 candidate requires scikit-learn {EXPECTED_SKLEARN_VERSION}; "
                    f"found {sklearn.__version__}."
                )
            if not self.model_path.is_file():
                raise FileNotFoundError(f"Task 69 candidate not found: {self.model_path}")
            model = joblib.load(self.model_path)
        if not callable(getattr(model, "predict_proba", None)):
            raise TypeError("Task 69 classifier must expose predict_proba().")
        if not hasattr(model, "named_steps") or "classifier" not in model.named_steps:
            raise TypeError("Unexpected Task 69 pipeline: expected named step 'classifier'.")
        self.model = model

    @staticmethod
    def build_model_frame(assembly: SnapshotAssembly) -> pd.DataFrame:
        if not assembly.accepted:
            raise ValueError("Cannot build features from a rejected snapshot.")
        rows = [dict(record) for record in assembly.records]
        frame = pd.DataFrame(rows)
        frame["run_id"] = str(assembly.snapshot_id)
        frame["step_index"] = 0
        contextual = add_resilient_cross_service_features(frame)
        engineered = EventFeatureEngineer().transform(contextual[BASE_INPUTS])
        for feature in RESILIENT_CROSS_SERVICE_FEATURES:
            engineered[feature] = contextual[feature].to_numpy(dtype=float)
        model_frame = engineered[[*CATEGORICAL, *MODEL_NUMERIC]].copy()
        if not np.isfinite(model_frame[MODEL_NUMERIC].to_numpy(dtype=float)).all():
            raise ValueError("Task 69 snapshot features contain non-finite values.")
        return model_frame

    def analyze(self, assembly: SnapshotAssembly) -> dict[str, Any]:
        started = time.perf_counter()
        model_frame = self.build_model_frame(assembly)
        probabilities = self.model.predict_proba(model_frame)
        classes = self.model.named_steps["classifier"].classes_
        if probabilities.shape != (len(assembly.records), len(classes)):
            raise RuntimeError("Candidate returned an unexpected probability matrix shape.")

        predictions = []
        for index, record in enumerate(assembly.records):
            ranked = sorted(
                zip(classes, probabilities[index]),
                key=lambda pair: float(pair[1]),
                reverse=True,
            )
            predictions.append({
                "service_name": str(record["service_name"]),
                "timestamp": str(record["timestamp"]),
                "predicted_scenario": str(ranked[0][0]),
                "confidence": round(float(ranked[0][1]), 6),
                "top_predictions": [
                    {"scenario": str(label), "probability": round(float(probability), 6)}
                    for label, probability in ranked[:3]
                ],
            })

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return {
            "model_family": "task69_resilient_cross_service_candidate",
            "classifier_artifact": self.model_path.name if self.model_path else "injected-test-model",
            "predictions": predictions,
            "service_count": assembly.service_count,
            "missing_services": list(assembly.missing_services),
            "timestamp_span_seconds": assembly.timestamp_span_seconds,
            "duration_ms": round(elapsed_ms, 4),
        }
