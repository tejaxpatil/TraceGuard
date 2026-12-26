"""Causal cross-service context features for aligned telemetry snapshots.

This transformer uses only same-snapshot telemetry values and metadata needed to
align service events. It never reads labels, status, scenario names, or future rows.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

SNAPSHOT_KEYS = ("run_id", "step_index")
EXPECTED_SERVICES = (
    "auth-service",
    "order-service",
    "payment-service",
    "database-service",
)
RAW_METRICS = (
    "cpu_percent",
    "memory_percent",
    "latency_ms",
    "error_rate",
    "request_rate",
)

CROSS_SERVICE_FEATURES = tuple(
    [f"peer_{metric}_{stat}" for metric in RAW_METRICS for stat in ("mean", "median", "max", "std")]
    + [f"snapshot_{metric}_{stat}" for metric in ("cpu_percent", "memory_percent", "latency_ms", "error_rate") for stat in ("mean", "max", "std")]
    + [
        "latency_vs_peer_median",
        "latency_delta_vs_peer_median",
        "error_vs_peer_median",
        "error_delta_vs_peer_median",
        "cpu_vs_peer_mean",
        "memory_vs_peer_mean",
        "peer_latency_range",
        "peer_error_range",
        "service_latency_rank_fraction",
        "service_error_rank_fraction",
    ]
)


def _validate_snapshots(frame: pd.DataFrame, expected_services: Iterable[str]) -> None:
    required = set(SNAPSHOT_KEYS) | {"timestamp", "service_name", *RAW_METRICS}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required cross-service columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Cannot create cross-service features from an empty telemetry frame.")
    if frame[list(SNAPSHOT_KEYS)].isna().any().any():
        raise ValueError("Snapshot keys run_id and step_index cannot contain null values.")

    numeric = frame[list(RAW_METRICS)].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any() or not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Telemetry metrics must be finite numeric values.")
    if (numeric < 0).any().any():
        raise ValueError("Telemetry metrics cannot be negative.")

    expected = set(expected_services)
    grouped = frame.groupby(list(SNAPSHOT_KEYS), sort=False, dropna=False)
    for key, group in grouped:
        services = group["service_name"].astype(str).tolist()
        if len(services) != len(expected) or len(set(services)) != len(expected) or set(services) != expected:
            raise ValueError(
                f"Snapshot {key!r} must contain exactly one row for each expected service; "
                f"found {services!r}."
            )
        if group["timestamp"].astype(str).nunique(dropna=False) != 1:
            raise ValueError(f"Snapshot {key!r} contains misaligned timestamps.")


def add_cross_service_context_features(
    frame: pd.DataFrame,
    *,
    expected_services: Iterable[str] = EXPECTED_SERVICES,
) -> pd.DataFrame:
    """Append peer and snapshot context to each service event, preserving row order.

    A snapshot is identified by (run_id, step_index), with exactly one telemetry
    record for each of the four services. Peer statistics exclude the current
    service; snapshot statistics include all services. No target/label columns
    participate in feature calculations.
    """
    _validate_snapshots(frame, expected_services)
    result = frame.copy().reset_index(drop=True)
    result[list(RAW_METRICS)] = result[list(RAW_METRICS)].apply(pd.to_numeric, errors="raise")

    # Allocate columns up front; write by integer position to preserve duplicate-free
    # row ordering irrespective of how snapshots are ordered in the source frame.
    for feature in CROSS_SERVICE_FEATURES:
        result[feature] = np.nan

    grouped = result.groupby(list(SNAPSHOT_KEYS), sort=False, dropna=False).indices
    for _snapshot_key, row_indices in grouped.items():
        indices = np.asarray(row_indices, dtype=int)
        snapshot = result.iloc[indices]
        metric_values = snapshot[list(RAW_METRICS)].to_numpy(dtype=float)

        for local_index, row_index in enumerate(indices):
            peers = np.delete(metric_values, local_index, axis=0)
            current = metric_values[local_index]
            feature_values: dict[str, float] = {}

            for metric_index, metric in enumerate(RAW_METRICS):
                values = peers[:, metric_index]
                feature_values[f"peer_{metric}_mean"] = float(np.mean(values))
                feature_values[f"peer_{metric}_median"] = float(np.median(values))
                feature_values[f"peer_{metric}_max"] = float(np.max(values))
                feature_values[f"peer_{metric}_std"] = float(np.std(values, ddof=0))

            for metric in ("cpu_percent", "memory_percent", "latency_ms", "error_rate"):
                metric_index = RAW_METRICS.index(metric)
                values = metric_values[:, metric_index]
                feature_values[f"snapshot_{metric}_mean"] = float(np.mean(values))
                feature_values[f"snapshot_{metric}_max"] = float(np.max(values))
                feature_values[f"snapshot_{metric}_std"] = float(np.std(values, ddof=0))

            peer_latency_median = feature_values["peer_latency_ms_median"]
            peer_error_median = feature_values["peer_error_rate_median"]
            peer_cpu_mean = feature_values["peer_cpu_percent_mean"]
            peer_memory_mean = feature_values["peer_memory_percent_mean"]
            feature_values.update({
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
            })
            for feature, value in feature_values.items():
                result.at[row_index, feature] = value

    feature_values = result[list(CROSS_SERVICE_FEATURES)].to_numpy(dtype=float)
    if not np.isfinite(feature_values).all():
        raise RuntimeError("Cross-service feature generation produced non-finite values.")
    return result


def assert_disjoint_run_splits(train: pd.DataFrame, validation: pd.DataFrame, holdout: pd.DataFrame) -> None:
    """Fail closed if any replay run appears in more than one split."""
    for name, frame in (("train", train), ("validation", validation), ("holdout", holdout)):
        if "run_id" not in frame.columns:
            raise ValueError(f"{name} split is missing run_id.")
    train_ids = set(train["run_id"].astype(str))
    validation_ids = set(validation["run_id"].astype(str))
    holdout_ids = set(holdout["run_id"].astype(str))
    overlaps = {
        "train_validation": sorted(train_ids & validation_ids),
        "train_holdout": sorted(train_ids & holdout_ids),
        "validation_holdout": sorted(validation_ids & holdout_ids),
    }
    if any(overlaps.values()):
        raise ValueError(f"Run leakage detected between replay splits: {overlaps}")
