"""Missing-aware, bounded-skew cross-service telemetry features.

Only observed telemetry rows are scored. Missing services are represented by
availability flags; they are never fabricated or imputed as telemetry events.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from ml_engine.preprocessing.cross_service_features import (
    CROSS_SERVICE_FEATURES,
    EXPECTED_SERVICES,
    RAW_METRICS,
    SNAPSHOT_KEYS,
)

AVAILABILITY_FEATURES = (
    "snapshot_service_count",
    "snapshot_service_coverage",
    "snapshot_timestamp_span_seconds",
    "snapshot_timestamp_max_skew_seconds",
    "peer_count",
    "missing_service_auth",
    "missing_service_order",
    "missing_service_payment",
    "missing_service_database",
)
RESILIENT_CROSS_SERVICE_FEATURES = tuple(CROSS_SERVICE_FEATURES) + AVAILABILITY_FEATURES


def _validate_base(frame: pd.DataFrame, expected_services: Iterable[str]) -> pd.DataFrame:
    required = set(SNAPSHOT_KEYS) | {"timestamp", "service_name", *RAW_METRICS}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required resilient cross-service columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Cannot create resilient cross-service features from an empty frame.")
    result = frame.copy().reset_index(drop=True)
    if result[list(SNAPSHOT_KEYS)].isna().any().any():
        raise ValueError("Snapshot keys run_id and step_index cannot contain null values.")
    result["service_name"] = result["service_name"].astype(str)
    expected = set(expected_services)
    unknown = sorted(set(result["service_name"]) - expected)
    if unknown:
        raise ValueError(f"Unexpected service names: {unknown}")
    numeric = result[list(RAW_METRICS)].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any() or not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Telemetry metrics must be finite numeric values.")
    if (numeric < 0).any().any():
        raise ValueError("Telemetry metrics cannot be negative.")
    result[list(RAW_METRICS)] = numeric
    result["_timestamp_utc"] = pd.to_datetime(result["timestamp"], utc=True, errors="coerce", format="mixed")
    if result["_timestamp_utc"].isna().any():
        raise ValueError("Every telemetry timestamp must be parseable and timezone-aware or UTC-normalizable.")
    return result


def validate_snapshot_availability(
    frame: pd.DataFrame,
    *,
    expected_services: Iterable[str] = EXPECTED_SERVICES,
    min_services: int = 3,
    max_timestamp_skew_seconds: float = 1.25,
) -> dict[str, int | float]:
    """Validate each (run_id, step_index) snapshot and return coverage counts."""
    if min_services < 2:
        raise ValueError("min_services must be at least 2 to provide peer context.")
    if max_timestamp_skew_seconds < 0:
        raise ValueError("max_timestamp_skew_seconds cannot be negative.")
    base = _validate_base(frame, expected_services)
    expected = set(expected_services)
    snapshots = 0
    accepted = 0
    for key, group in base.groupby(list(SNAPSHOT_KEYS), sort=False, dropna=False):
        snapshots += 1
        services = group["service_name"].tolist()
        if len(services) != len(set(services)):
            raise ValueError(f"Snapshot {key!r} contains duplicate service rows.")
        present = set(services)
        if not present.issubset(expected):
            raise ValueError(f"Snapshot {key!r} contains an unknown service.")
        if len(present) < min_services:
            raise ValueError(
                f"Snapshot {key!r} has {len(present)} services; minimum is {min_services}."
            )
        skew = float((group["_timestamp_utc"].max() - group["_timestamp_utc"].min()).total_seconds())
        if skew > max_timestamp_skew_seconds:
            raise ValueError(
                f"Snapshot {key!r} timestamp skew {skew:.6f}s exceeds "
                f"the {max_timestamp_skew_seconds:.6f}s tolerance."
            )
        accepted += 1
    return {"snapshots": snapshots, "accepted_snapshots": accepted, "rejected_snapshots": 0}


def add_resilient_cross_service_features(
    frame: pd.DataFrame,
    *,
    expected_services: Iterable[str] = EXPECTED_SERVICES,
    min_services: int = 3,
    max_timestamp_skew_seconds: float = 1.25,
) -> pd.DataFrame:
    """Append peer context with explicit coverage and bounded timestamp skew.

    Snapshot identity is (run_id, step_index). A timestamp span up to the
    configured tolerance is treated as one snapshot; the measured span is added
    as a feature. For a missing service, all peer aggregates use only services
    actually observed. No row or telemetry value is invented for a missing peer.
    """
    validate_snapshot_availability(
        frame,
        expected_services=expected_services,
        min_services=min_services,
        max_timestamp_skew_seconds=max_timestamp_skew_seconds,
    )
    result = _validate_base(frame, expected_services)
    expected_list = tuple(expected_services)
    expected = set(expected_list)
    for feature in RESILIENT_CROSS_SERVICE_FEATURES:
        result[feature] = 0.0

    grouped = result.groupby(list(SNAPSHOT_KEYS), sort=False, dropna=False).indices
    for _key, row_indices in grouped.items():
        indices = np.asarray(row_indices, dtype=int)
        snapshot = result.iloc[indices]
        services = snapshot["service_name"].tolist()
        present = set(services)
        metric_values = snapshot[list(RAW_METRICS)].to_numpy(dtype=float)
        timestamp_values = snapshot["_timestamp_utc"]
        timestamp_span = float((timestamp_values.max() - timestamp_values.min()).total_seconds())
        service_count = len(present)

        for local_index, row_index in enumerate(indices):
            peers = np.delete(metric_values, local_index, axis=0)
            current = metric_values[local_index]
            values: dict[str, float] = {}
            for metric_index, metric in enumerate(RAW_METRICS):
                peer_values = peers[:, metric_index]
                values[f"peer_{metric}_mean"] = float(np.mean(peer_values))
                values[f"peer_{metric}_median"] = float(np.median(peer_values))
                values[f"peer_{metric}_max"] = float(np.max(peer_values))
                values[f"peer_{metric}_std"] = float(np.std(peer_values, ddof=0))
            for metric in ("cpu_percent", "memory_percent", "latency_ms", "error_rate"):
                metric_index = RAW_METRICS.index(metric)
                all_values = metric_values[:, metric_index]
                values[f"snapshot_{metric}_mean"] = float(np.mean(all_values))
                values[f"snapshot_{metric}_max"] = float(np.max(all_values))
                values[f"snapshot_{metric}_std"] = float(np.std(all_values, ddof=0))

            peer_latency_median = values["peer_latency_ms_median"]
            peer_error_median = values["peer_error_rate_median"]
            peer_cpu_mean = values["peer_cpu_percent_mean"]
            peer_memory_mean = values["peer_memory_percent_mean"]
            values.update({
                "latency_vs_peer_median": float(current[2] / (peer_latency_median + 1.0)),
                "latency_delta_vs_peer_median": float(current[2] - peer_latency_median),
                "error_vs_peer_median": float(current[3] / (peer_error_median + 0.001)),
                "error_delta_vs_peer_median": float(current[3] - peer_error_median),
                "cpu_vs_peer_mean": float(current[0] / (peer_cpu_mean + 1.0)),
                "memory_vs_peer_mean": float(current[1] / (peer_memory_mean + 1.0)),
                "peer_latency_range": float(np.max(peers[:, 2]) - np.min(peers[:, 2])),
                "peer_error_range": float(np.max(peers[:, 3]) - np.min(peers[:, 3])),
                "service_latency_rank_fraction": float(np.mean(metric_values[:, 2] <= current[2])),
                "service_error_rank_fraction": float(np.mean(metric_values[:, 3] <= current[3])),
                "snapshot_service_count": float(service_count),
                "snapshot_service_coverage": float(service_count / len(expected)),
                "snapshot_timestamp_span_seconds": timestamp_span,
                "snapshot_timestamp_max_skew_seconds": timestamp_span,
                "peer_count": float(len(peers)),
                "missing_service_auth": float("auth-service" not in present),
                "missing_service_order": float("order-service" not in present),
                "missing_service_payment": float("payment-service" not in present),
                "missing_service_database": float("database-service" not in present),
            })
            for feature, value in values.items():
                result.at[row_index, feature] = value

    feature_values = result[list(RESILIENT_CROSS_SERVICE_FEATURES)].to_numpy(dtype=float)
    if not np.isfinite(feature_values).all():
        raise RuntimeError("Resilient cross-service feature generation produced non-finite values.")
    return result.drop(columns=["_timestamp_utc"])
