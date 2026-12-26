from datetime import datetime, timezone, timedelta

import pytest

from ml_engine.inference.snapshot_correlator import assemble_snapshot

BASE = datetime(2026, 12, 26, 0, 0, tzinfo=timezone.utc)
SERVICES = ["auth-service", "order-service", "payment-service", "database-service"]


def make_event(service, offset=0.0, snapshot_id="run-1:step-1"):
    return {
        "snapshot_id": snapshot_id,
        "timestamp": (BASE + timedelta(seconds=offset)).isoformat().replace("+00:00", "Z"),
        "service_name": service,
        "cpu_percent": 30.0,
        "memory_percent": 40.0,
        "latency_ms": 80.0,
        "error_rate": 0.01,
        "request_rate": 50.0,
    }


def test_accepts_complete_snapshot_and_stably_orders_services():
    events = [make_event(s) for s in reversed(SERVICES)]
    result = assemble_snapshot(events)
    assert result.accepted is True
    assert result.service_count == 4
    assert result.missing_services == ()
    assert [row["service_name"] for row in result.records] == SERVICES


def test_accepts_three_of_four_services_without_fabricating_missing_row():
    result = assemble_snapshot([make_event(s) for s in SERVICES[:3]])
    assert result.accepted is True
    assert result.service_count == 3
    assert result.missing_services == ("database-service",)
    assert len(result.records) == 3


def test_rejects_two_services():
    result = assemble_snapshot([make_event(s) for s in SERVICES[:2]])
    assert result.accepted is False
    assert result.reason == "insufficient_services"


def test_accepts_out_of_order_arrival_and_one_second_skew():
    offsets = [0.0, 0.2, 0.6, 1.0]
    events = [make_event(s, offsets[i]) for i, s in enumerate(SERVICES)]
    result = assemble_snapshot(list(reversed(events)))
    assert result.accepted is True
    assert result.timestamp_span_seconds == pytest.approx(1.0)


def test_rejects_timestamp_skew_above_limit():
    events = [make_event(s, 3.0 if i == 3 else 0.0) for i, s in enumerate(SERVICES)]
    result = assemble_snapshot(events)
    assert result.accepted is False
    assert result.reason == "timestamp_skew_exceeded"
    assert result.timestamp_span_seconds == pytest.approx(3.0)


def test_rejects_duplicate_service_in_snapshot():
    events = [make_event(s) for s in SERVICES]
    events.append(make_event("auth-service", 0.1))
    result = assemble_snapshot(events)
    assert result.accepted is False
    assert result.reason == "duplicate_service_event"


def test_rejects_mixed_snapshot_ids():
    events = [make_event(s, snapshot_id="snapshot-A") for s in SERVICES[:3]]
    events[-1]["snapshot_id"] = "snapshot-B"
    result = assemble_snapshot(events)
    assert result.accepted is False
    assert result.reason == "mixed_snapshot_ids"


def test_rejects_missing_snapshot_id():
    events = [make_event(s) for s in SERVICES]
    del events[0]["snapshot_id"]
    result = assemble_snapshot(events)
    assert result.accepted is False
    assert result.reason == "snapshot_id_missing"


def test_rejects_naive_timestamp():
    events = [make_event(s) for s in SERVICES]
    events[0]["timestamp"] = "2026-12-26T00:00:00"
    result = assemble_snapshot(events)
    assert result.accepted is False
    assert result.reason == "timestamp_must_include_timezone"


def test_rejects_unknown_service():
    events = [make_event(s) for s in SERVICES[:3]]
    events[0]["service_name"] = "search-service"
    result = assemble_snapshot(events)
    assert result.accepted is False
    assert result.reason == "unknown_service"


def test_empty_input_is_rejected():
    result = assemble_snapshot([])
    assert result.accepted is False
    assert result.reason == "empty_snapshot"


def test_invalid_configuration_raises():
    with pytest.raises(ValueError):
        assemble_snapshot([make_event(s) for s in SERVICES], min_services=5)
