"""Prometheus metrics for bounded cross-service snapshot shadow inference."""
from prometheus_client import Counter, Histogram

SNAPSHOT_SHADOW_SNAPSHOTS = Counter(
    "traceguard_cross_service_shadow_snapshots_total",
    "Cross-service shadow snapshot attempts by outcome.",
    labelnames=("status",),
)
SNAPSHOT_SHADOW_DURATION = Histogram(
    "traceguard_cross_service_shadow_duration_seconds",
    "Cross-service shadow snapshot processing duration in seconds.",
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)
