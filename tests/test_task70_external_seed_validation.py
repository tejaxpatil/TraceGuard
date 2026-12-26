from __future__ import annotations

import pandas as pd
import pytest

from ml_engine.evaluation.evaluate_task70_external_seed_validation import (
    MAX_TIMESTAMP_SKEW_SECONDS,
    SEEDS,
    classification_metrics,
    drop_one_peer_per_snapshot,
    skew_one_peer_per_snapshot,
)
from ml_engine.preprocessing.resilient_cross_service_features import add_resilient_cross_service_features


def _snapshot() -> pd.DataFrame:
    services = ["auth-service", "order-service", "payment-service", "database-service"]
    rows = []
    for i, service in enumerate(services):
        rows.append({
            "timestamp": "2026-01-01T00:00:00.000000Z",
            "run_id": "seed-test-run",
            "step_index": 0,
            "service_name": service,
            "cpu_percent": 20.0 + i,
            "memory_percent": 40.0 + i,
            "latency_ms": 100.0 + i * 10,
            "error_rate": 0.01 + i * 0.001,
            "request_rate": 50.0 + i,
            "event_scenario": "normal",
        })
    return pd.DataFrame(rows)


def test_task70_seeds_are_five_unique_unseen_seeds():
    assert len(SEEDS) == 5
    assert len(set(SEEDS)) == 5
    assert not set(SEEDS).intersection({20261267, 20261269})


def test_drop_one_peer_keeps_three_real_rows():
    reduced = drop_one_peer_per_snapshot(_snapshot(), seed=701)
    assert len(reduced) == 3
    assert reduced["service_name"].nunique() == 3


def test_one_peer_missing_frame_is_accepted_by_resilient_features():
    reduced = drop_one_peer_per_snapshot(_snapshot(), seed=702)
    result = add_resilient_cross_service_features(reduced)
    assert len(result) == 3
    assert (result["snapshot_service_count"] == 3).all()
    assert (result["snapshot_service_coverage"] == 0.75).all()


def test_one_second_skew_is_within_task69_tolerance():
    skewed = skew_one_peer_per_snapshot(_snapshot(), offset_seconds=1.0)
    result = add_resilient_cross_service_features(skewed)
    assert len(result) == 4
    assert result["snapshot_timestamp_span_seconds"].max() == pytest.approx(1.0)
    assert MAX_TIMESTAMP_SKEW_SECONDS == 1.25


def test_missing_peer_plus_one_second_skew_is_accepted():
    reduced = drop_one_peer_per_snapshot(_snapshot(), seed=703)
    skewed = skew_one_peer_per_snapshot(reduced, offset_seconds=1.0)
    result = add_resilient_cross_service_features(skewed)
    assert len(result) == 3
    assert result["snapshot_timestamp_span_seconds"].max() == pytest.approx(1.0)
    assert (result["snapshot_service_count"] == 3).all()


def test_skew_beyond_configured_tolerance_is_rejected():
    skewed = _snapshot().copy()
    skewed.loc[0, "timestamp"] = "2026-01-01T00:00:03.000000Z"
    with pytest.raises(ValueError, match="exceeds"):
        add_resilient_cross_service_features(skewed)


def test_classification_metrics_are_correct_for_perfect_predictions():
    actual = pd.Series(["normal", "network_degradation", "database_failure"])
    result = classification_metrics(actual, actual.to_numpy())
    assert result["records_scored"] == 3
    assert result["accuracy"] == 1.0
    assert result["balanced_accuracy"] == 1.0


def test_metrics_capture_misclassification():
    actual = pd.Series([
        "normal", "network_degradation", "database_failure",
        "auth_cpu_spike", "database_saturation", "payment_latency",
    ])
    predicted = [
        "normal", "database_saturation", "database_failure",
        "auth_cpu_spike", "database_saturation", "payment_latency",
    ]
    result = classification_metrics(actual, predicted)
    assert result["accuracy"] == pytest.approx(5 / 6)
    assert result["per_class_recall"]["network_degradation"] == 0.0
