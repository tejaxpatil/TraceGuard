from __future__ import annotations

import pandas as pd
import pytest

from ml_engine.evaluation.evaluate_task68_cross_service_robustness import (
    apply_normal_profile_drift,
    apply_relative_noise,
    assess_snapshot_failure,
    snapshot_count,
    require_sklearn_compatibility,
)
from ml_engine.preprocessing.cross_service_features import EXPECTED_SERVICES


def _frame() -> pd.DataFrame:
    rows = []
    for step in range(2):
        for service in EXPECTED_SERVICES:
            rows.append({
                "timestamp": f"2026-01-01T00:00:{step:02d}Z",
                "run_id": "run-1",
                "step_index": step,
                "service_name": service,
                "cpu_percent": 30.0,
                "memory_percent": 40.0,
                "latency_ms": 100.0,
                "error_rate": 0.01,
                "request_rate": 50.0,
                "event_scenario": "normal" if step == 0 else "network_degradation",
            })
    return pd.DataFrame(rows)


def test_noise_is_deterministic_and_does_not_change_labels():
    frame = _frame()
    a = apply_relative_noise(frame, 0.10, seed=42)
    b = apply_relative_noise(frame, 0.10, seed=42)
    pd.testing.assert_frame_equal(a, b)
    assert a["event_scenario"].equals(frame["event_scenario"])
    assert (a[["cpu_percent", "memory_percent", "latency_ms", "error_rate", "request_rate"]] >= 0).all().all()


def test_noise_rejects_invalid_level():
    with pytest.raises(ValueError, match="between 0 and 1"):
        apply_relative_noise(_frame(), 1.5, seed=1)


def test_normal_drift_changes_only_normal_rows():
    frame = _frame()
    drifted = apply_normal_profile_drift(frame)
    normal = drifted[drifted.event_scenario == "normal"]
    fault = drifted[drifted.event_scenario != "normal"]
    assert (normal["cpu_percent"] == 36.0).all()
    assert (normal["memory_percent"] == 44.0).all()
    assert (normal["latency_ms"] == 125.0).all()
    assert (normal["error_rate"] == 0.015).all()
    assert (fault["cpu_percent"] == 30.0).all()
    assert (fault["latency_ms"] == 100.0).all()


def test_incomplete_or_skewed_snapshots_are_rejected_and_reported_as_abstentions():
    frame = _frame()
    result = assess_snapshot_failure(frame)
    assert result["complete_snapshots"] == snapshot_count(frame) == 2
    assert result["one_peer_missing"]["rejected_by_feature_builder"] is True
    assert result["one_peer_missing"]["would_abstain_snapshots"] == 2
    assert result["one_peer_timestamp_skewed_1s"]["rejected_by_feature_builder"] is True
    assert result["one_peer_timestamp_skewed_1s"]["would_abstain_snapshots"] == 2


def test_snapshot_count_is_by_run_and_step():
    assert snapshot_count(_frame()) == 2


def test_runtime_guard_accepts_model_sklearn_version():
    require_sklearn_compatibility("1.9.1")


def test_runtime_guard_rejects_incompatible_sklearn_version():
    with pytest.raises(RuntimeError, match="were created with scikit-learn 1.9.1"):
        require_sklearn_compatibility("1.8.0")
