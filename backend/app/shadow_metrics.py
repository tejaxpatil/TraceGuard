"""Prometheus metrics for candidate shadow inference."""
from prometheus_client import Counter, Gauge, Histogram

SHADOW_INFERENCES = Counter(
    "traceguard_shadow_inferences_total",
    "Candidate shadow inference attempts by outcome.",
    labelnames=("status",),
)
SHADOW_DURATION = Histogram(
    "traceguard_shadow_inference_duration_seconds",
    "Candidate shadow inference duration in seconds.",
    labelnames=("component",),
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)
SHADOW_LAST_SUCCESS = Gauge(
    "traceguard_shadow_last_success_timestamp_seconds",
    "Unix timestamp of the latest successful candidate shadow inference.",
)
