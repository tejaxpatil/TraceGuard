from __future__ import annotations

import pandas as pd
import pytest

from ml_engine.preprocessing.cross_service_features import EXPECTED_SERVICES
from ml_engine.preprocessing.resilient_cross_service_features import (
    RESILIENT_CROSS_SERVICE_FEATURES,
    add_resilient_cross_service_features,
)


def make_snapshot(services=EXPECTED_SERVICES, timestamps=None):
    if timestamps is None:
        timestamps = ["2026-12-25T10:00:00Z"] * len(services)
    rows = []
    for index, service in enumerate(services):
        rows.append({
            "timestamp": timestamps[index],
            "run_id": "test-run",
            "step_index": 0,
            "service_name": service,
            "cpu_percent": 25.0 + index,
            "memory_percent": 40.0 + index,
            "latency_ms": 80.0 + index * 10,
            "error_rate": 0.01 + index * 0.005,
            "request_rate": 50.0 + index * 5,
            "event_scenario": "normal",
            "status": "healthy",
        })
    return pd.DataFrame(rows)


def test_complete_snapshot_creates_finite_features():
    result = add_resilient_cross_service_features(make_snapshot())
    assert len(result) == 4
    assert set(RESILIENT_CROSS_SERVICE_FEATURES).issubset(result.columns)
    assert result[list(RESILIENT_CROSS_SERVICE_FEATURES)].notna().all().all()
    assert result["snapshot_service_coverage"].eq(1.0).all()
    assert result["snapshot_timestamp_span_seconds"].eq(0.0).all()


def test_one_missing_peer_is_explicit_and_not_fabricated():
    services = [s for s in EXPECTED_SERVICES if s != "database-service"]
    result = add_resilient_cross_service_features(make_snapshot(services))
    assert len(result) == 3
    assert result["snapshot_service_count"].eq(3.0).all()
    assert result["snapshot_service_coverage"].eq(0.75).all()
    assert result["missing_service_database"].eq(1.0).all()
    assert result["peer_count"].eq(2.0).all()


def test_one_second_timestamp_skew_is_accepted_and_measured():
    timestamps = ["2026-12-25T10:00:00Z", "2026-12-25T10:00:00Z", "2026-12-25T10:00:01Z", "2026-12-25T10:00:00Z"]
    result = add_resilient_cross_service_features(make_snapshot(timestamps=timestamps))
    assert result["snapshot_timestamp_span_seconds"].eq(1.0).all()


def test_two_missing_peers_are_rejected():
    services = list(EXPECTED_SERVICES[:2])
    with pytest.raises(ValueError, match="minimum is 3"):
        add_resilient_cross_service_features(make_snapshot(services))


def test_timestamp_skew_above_tolerance_is_rejected():
    timestamps = ["2026-12-25T10:00:00Z", "2026-12-25T10:00:00Z", "2026-12-25T10:00:03Z", "2026-12-25T10:00:00Z"]
    with pytest.raises(ValueError, match="exceeds"):
        add_resilient_cross_service_features(make_snapshot(timestamps=timestamps))


def test_duplicate_service_row_is_rejected():
    frame = make_snapshot()
    frame.loc[3, "service_name"] = frame.loc[2, "service_name"]
    with pytest.raises(ValueError, match="duplicate service rows"):
        add_resilient_cross_service_features(frame)


def test_label_changes_do_not_change_derived_context_features():
    frame_a = make_snapshot()
    frame_b = frame_a.copy()
    frame_b["event_scenario"] = "database_failure"
    result_a = add_resilient_cross_service_features(frame_a)
    result_b = add_resilient_cross_service_features(frame_b)
    pd.testing.assert_frame_equal(
        result_a[list(RESILIENT_CROSS_SERVICE_FEATURES)],
        result_b[list(RESILIENT_CROSS_SERVICE_FEATURES)],
    )


def test_mixed_iso_timestamp_formats_are_normalized_for_validation():
    timestamps = [
        "2026-12-25 10:00:00+00:00",
        "2026-12-25T10:00:00Z",
        "2026-12-25T10:00:00.500000+00:00",
        "2026-12-25 10:00:00+00:00",
    ]
    result = add_resilient_cross_service_features(make_snapshot(timestamps=timestamps))
    assert result["snapshot_timestamp_span_seconds"].eq(0.5).all()


def test_training_augmentation_uses_unique_snapshot_keys_and_remains_buildable():
    from ml_engine.evaluation.evaluate_task69_resilient_snapshots import (
        _augment_training_snapshots,
        _build_task69_model_frame,
    )

    parts = []
    for step in range(4):
        part = make_snapshot()
        part["step_index"] = step
        part["timestamp"] = f"2026-12-25T10:00:{step:02d}Z"
        parts.append(part)
    training = pd.concat(parts, ignore_index=True)
    augmented, summary = _augment_training_snapshots(training, seed=69069)
    snapshot_sizes = augmented.groupby(["run_id", "step_index"]).size()
    assert snapshot_sizes.isin([3, 4]).all()
    assert summary["augmented_snapshot_variants"] >= 1
    features, _ = _build_task69_model_frame(augmented)
    assert len(features) == len(augmented)
