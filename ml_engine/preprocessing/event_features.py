"""Small, causal feature transformations for per-service telemetry events."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class EventFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add domain-inspired features without using labels, status or future rows."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        required = {"cpu_percent", "memory_percent", "latency_ms", "error_rate", "request_rate", "service_name"}
        missing = required - set(X.columns)
        if missing:
            raise ValueError(f"Missing feature columns: {sorted(missing)}")

        result = X.copy()
        latency = pd.to_numeric(result["latency_ms"], errors="raise").clip(lower=0)
        request_rate = pd.to_numeric(result["request_rate"], errors="raise").clip(lower=0)
        error_rate = pd.to_numeric(result["error_rate"], errors="raise").clip(lower=0)
        cpu = pd.to_numeric(result["cpu_percent"], errors="raise")
        memory = pd.to_numeric(result["memory_percent"], errors="raise")

        log_latency = np.log1p(latency)
        result["log1p_latency_ms"] = log_latency
        result["log1p_request_rate"] = np.log1p(request_rate)
        result["error_requests_per_second"] = error_rate * request_rate
        result["resource_pressure_mean"] = (cpu + memory) / 2.0
        result["cpu_memory_gap"] = cpu - memory
        result["latency_error_interaction"] = log_latency * error_rate
        return result


ENGINEERED_NUMERIC_FEATURES = [
    "cpu_percent",
    "memory_percent",
    "latency_ms",
    "error_rate",
    "request_rate",
    "log1p_latency_ms",
    "log1p_request_rate",
    "error_requests_per_second",
    "resource_pressure_mean",
    "cpu_memory_gap",
    "latency_error_interaction",
]
