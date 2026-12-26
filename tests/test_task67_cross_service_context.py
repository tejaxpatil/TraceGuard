from __future__ import annotations

import pandas as pd
import pytest

from ml_engine.preprocessing.cross_service_features import (
    CROSS_SERVICE_FEATURES,
    EXPECTED_SERVICES,
    add_cross_service_context_features,
    assert_disjoint_run_splits,
)


def _snapshot() -> pd.DataFrame:
    rows = []
    values = {
        "auth-service": (20, 30, 100, 0.01, 50),
        "order-service": (25, 35, 600, 0.10, 45),
        "payment-service": (30, 40, 700, 0.12, 60),
        "database-service": (90, 92, 120, 0.01, 80),
    }
    for service in EXPECTED_SERVICES:
        cpu, memory, latency, error, requests = values[service]
        rows.append({
            "timestamp": "2026-01-01T00:00:00Z",
            "run_id": "run-1",
            "step_index": 0,
            "service_name": service,
            "cpu_percent": cpu,
            "memory_percent": memory,
            "latency_ms": latency,
            "error_rate": error,
            "request_rate": requests,
            "event_scenario": "must_not_be_used",
            "status": "degraded",
        })
    return pd.DataFrame(rows)


def test_adds_peer_and_snapshot_context_without_changing_row_count():
    frame = _snapshot()
    result = add_cross_service_context_features(frame)
    assert len(result) == len(frame)
    assert set(CROSS_SERVICE_FEATURES).issubset(result.columns)
    order = result.loc[result.service_name == "order-service"].iloc[0]
    # Database service is one of the order service's peers.
    assert order["peer_cpu_percent_max"] == 90
    assert order["snapshot_latency_ms_max"] == 700
    assert order["latency_vs_peer_median"] > 1


def test_features_are_order_invariant():
    frame = _snapshot()
    first = add_cross_service_context_features(frame)
    shuffled = add_cross_service_context_features(frame.sample(frac=1, random_state=7))
    key = ["run_id", "step_index", "service_name"]
    cols = list(CROSS_SERVICE_FEATURES)
    left = first.sort_values(key).reset_index(drop=True)
    right = shuffled.sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(left[key + cols], right[key + cols])


def test_rejects_missing_service_in_snapshot():
    frame = _snapshot().iloc[:-1]
    with pytest.raises(ValueError, match="exactly one row"):
        add_cross_service_context_features(frame)


def test_rejects_duplicate_service_in_snapshot():
    frame = _snapshot()
    frame.loc[3, "service_name"] = "auth-service"
    with pytest.raises(ValueError, match="exactly one row"):
        add_cross_service_context_features(frame)


def test_rejects_misaligned_snapshot_timestamps():
    frame = _snapshot()
    frame.loc[0, "timestamp"] = "2026-01-01T00:00:30Z"
    with pytest.raises(ValueError, match="misaligned timestamps"):
        add_cross_service_context_features(frame)


def test_split_guard_rejects_run_leakage():
    train = pd.DataFrame({"run_id": ["a", "b"]})
    validation = pd.DataFrame({"run_id": ["c"]})
    holdout = pd.DataFrame({"run_id": ["b", "d"]})
    with pytest.raises(ValueError, match="Run leakage"):
        assert_disjoint_run_splits(train, validation, holdout)


def test_split_guard_accepts_disjoint_runs():
    train = pd.DataFrame({"run_id": ["a", "b"]})
    validation = pd.DataFrame({"run_id": ["c"]})
    holdout = pd.DataFrame({"run_id": ["d"]})
    assert_disjoint_run_splits(train, validation, holdout)
