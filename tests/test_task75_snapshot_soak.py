from datetime import datetime, timezone

import pytest

from scripts.run_task75_snapshot_soak import (
    build_snapshot,
    percentile,
    summarize_wave,
    validate_limits,
)


def test_percentile_interpolates():
    assert percentile([10, 20, 30, 40], 50) == 25
    assert percentile([10, 20, 30, 40], 95) == pytest.approx(38.5)


def test_percentile_empty_and_singleton():
    assert percentile([], 50) is None
    assert percentile([7], 95) == 7


def test_percentile_rejects_out_of_range():
    with pytest.raises(ValueError):
        percentile([1, 2], 101)


def test_snapshot_has_four_correlated_services():
    payload = build_snapshot(3, 2, datetime(2026, 12, 26, tzinfo=timezone.utc))
    assert payload["snapshot_id"].startswith("task75-soak-w2-0003-")
    assert len(payload["events"]) == 4
    assert {e["service_name"] for e in payload["events"]} == {
        "auth-service", "order-service", "payment-service", "database-service"
    }
    assert [e["timestamp"] for e in payload["events"]] == sorted(
        e["timestamp"] for e in payload["events"]
    )


def test_snapshot_requires_timezone_aware_anchor():
    with pytest.raises(ValueError):
        build_snapshot(1, 1, datetime(2026, 12, 26))


def test_validation_accepts_default_bounds():
    validate_limits(60, 20, 4, 2.0, 15.0)


@pytest.mark.parametrize(
    "args",
    [
        (0, 20, 4, 2.0, 15.0),
        (121, 20, 4, 2.0, 15.0),
        (60, 41, 4, 2.0, 15.0),
        (60, 20, 5, 2.0, 15.0),
        (60, 20, 4, 11.0, 15.0),
        (60, 20, 4, 2.0, 121.0),
    ],
)
def test_validation_rejects_unsafe_limits(args):
    with pytest.raises(ValueError):
        validate_limits(*args)


def test_summarize_wave_counts_outcomes_and_metrics():
    rows = [
        {"status": "success", "http_status": 200, "duration_ms": 100.0, "service_predictions": 4},
        {"status": "rejected", "http_status": 422, "duration_ms": 200.0, "service_predictions": 0},
        {"status": "client_error", "http_status": None, "duration_ms": 300.0, "service_predictions": 0},
    ]
    summary = summarize_wave(1, rows, 1.5)
    assert summary["successful"] == 1
    assert summary["rejected"] == 1
    assert summary["errors"] == 1
    assert summary["predictions_returned"] == 4
    assert summary["latency_p50_ms"] == 200.0
