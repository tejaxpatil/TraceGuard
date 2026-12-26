from __future__ import annotations

from datetime import datetime, timezone, timedelta

import pytest
from pydantic import ValidationError

from backend.app.snapshot_shadow_schemas import SnapshotShadowRequest


def event(service="auth-service", *, timestamp=None, **overrides):
    body = {
        "timestamp": timestamp or datetime(2026, 12, 26, tzinfo=timezone.utc).isoformat(),
        "service_name": service,
        "host": "task77-test",
        "cpu_percent": 35.0,
        "memory_percent": 48.0,
        "latency_ms": 70.0,
        "error_rate": 0.01,
        "request_rate": 40.0,
        "status": "healthy",
    }
    body.update(overrides)
    return body


def valid_payload():
    base = datetime(2026, 12, 26, tzinfo=timezone.utc)
    return {
        "snapshot_id": "task77-valid-001",
        "events": [
            event("auth-service", timestamp=base.isoformat()),
            event("order-service", timestamp=(base + timedelta(milliseconds=100)).isoformat()),
            event("payment-service", timestamp=(base + timedelta(milliseconds=200)).isoformat()),
        ],
    }


def test_accepts_three_unique_known_services():
    parsed = SnapshotShadowRequest.model_validate(valid_payload())
    assert len(parsed.events) == 3


def test_accepts_all_four_known_services():
    payload = valid_payload()
    payload["events"].append(event("database-service"))
    parsed = SnapshotShadowRequest.model_validate(payload)
    assert len(parsed.events) == 4


def test_rejects_unknown_service():
    payload = valid_payload()
    payload["events"][0]["service_name"] = "admin-service"
    with pytest.raises(ValidationError):
        SnapshotShadowRequest.model_validate(payload)


def test_rejects_duplicate_service_names():
    payload = valid_payload()
    payload["events"][1]["service_name"] = "auth-service"
    with pytest.raises(ValidationError, match="at most once"):
        SnapshotShadowRequest.model_validate(payload)


def test_rejects_less_than_three_events():
    payload = valid_payload()
    payload["events"] = payload["events"][:2]
    with pytest.raises(ValidationError):
        SnapshotShadowRequest.model_validate(payload)


def test_rejects_more_than_four_events():
    payload = valid_payload()
    payload["events"].append(event("database-service"))
    payload["events"].append(event("database-service"))
    with pytest.raises(ValidationError):
        SnapshotShadowRequest.model_validate(payload)


@pytest.mark.parametrize("snapshot_id", ["../escape", "bad id", "x\nforged", "", "  ", "a" * 121])
def test_rejects_invalid_snapshot_ids(snapshot_id):
    payload = valid_payload()
    payload["snapshot_id"] = snapshot_id
    with pytest.raises(ValidationError):
        SnapshotShadowRequest.model_validate(payload)


def test_normalizes_surrounding_snapshot_id_whitespace():
    payload = valid_payload()
    payload["snapshot_id"] = "  task77-id  "
    assert SnapshotShadowRequest.model_validate(payload).snapshot_id == "task77-id"


def test_rejects_naive_timestamps():
    payload = valid_payload()
    payload["events"][0]["timestamp"] = "2026-12-26T10:00:00"
    with pytest.raises(ValidationError, match="timezone"):
        SnapshotShadowRequest.model_validate(payload)


@pytest.mark.parametrize(("field", "value"), [
    ("cpu_percent", 101.0), ("memory_percent", -0.1),
    ("latency_ms", float("inf")), ("request_rate", float("nan")),
    ("error_rate", 1.01),
])
def test_rejects_out_of_range_or_non_finite_metrics(field, value):
    payload = valid_payload()
    payload["events"][0][field] = value
    with pytest.raises(ValidationError):
        SnapshotShadowRequest.model_validate(payload)


def test_rejects_unknown_top_level_and_event_fields():
    payload = valid_payload()
    payload["unexpected"] = "value"
    with pytest.raises(ValidationError):
        SnapshotShadowRequest.model_validate(payload)
    payload = valid_payload()
    payload["events"][0]["debug_override"] = True
    with pytest.raises(ValidationError):
        SnapshotShadowRequest.model_validate(payload)


def test_rejects_blank_host():
    payload = valid_payload()
    payload["events"][0]["host"] = "   "
    with pytest.raises(ValidationError, match="host"):
        SnapshotShadowRequest.model_validate(payload)


def test_first_response_includes_durable_id_and_replay_flag():
    from backend.app.snapshot_shadow_response import attach_persistence_metadata

    first = attach_persistence_metadata(
        {"status": "success", "snapshot_id": "same-id", "_request_hash": "secret"},
        {"id": 107, "created_at": "2026-12-26T08:52:06+00:00", "duplicate": False},
    )
    assert first["id"] == 107
    assert first["idempotent_replay"] is False
    assert first["created_at"].startswith("2026-12-26")
    assert "_request_hash" not in first


def test_replay_response_uses_same_id_and_marks_replay():
    from backend.app.snapshot_shadow_response import attach_persistence_metadata

    replay = attach_persistence_metadata(
        {"status": "success", "snapshot_id": "same-id"},
        {"id": 107, "created_at": "2026-12-26T08:52:06+00:00", "duplicate": True},
    )
    assert replay["id"] == 107
    assert replay["idempotent_replay"] is True
