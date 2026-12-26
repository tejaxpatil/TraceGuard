from datetime import datetime, timezone

import pytest

from scripts.run_task74_snapshot_load import (
    MAX_CONCURRENCY,
    MAX_REQUESTS,
    SERVICES,
    build_snapshot,
    percentile,
    run_load_test,
)


def test_build_snapshot_contains_four_distinct_services_and_shared_snapshot_id():
    base = datetime(2026, 12, 26, tzinfo=timezone.utc)
    snapshot = build_snapshot(3, base)
    assert len(snapshot["events"]) == 4
    assert {event["service_name"] for event in snapshot["events"]} == set(SERVICES)
    assert all(event["status"] == "healthy" for event in snapshot["events"])
    assert snapshot["snapshot_id"].startswith("task74-load-0003-")


def test_build_snapshot_uses_bounded_timestamp_span():
    snapshot = build_snapshot(0, datetime(2026, 12, 26, tzinfo=timezone.utc))
    stamps = [datetime.fromisoformat(event["timestamp"]) for event in snapshot["events"]]
    assert (max(stamps) - min(stamps)).total_seconds() == pytest.approx(0.3)


def test_build_snapshot_rejects_negative_index_and_naive_time():
    with pytest.raises(ValueError):
        build_snapshot(-1)
    with pytest.raises(ValueError):
        build_snapshot(0, datetime(2026, 12, 26))


def test_percentile_uses_linear_interpolation():
    assert percentile([10, 20, 30, 40], 50) == pytest.approx(25)
    assert percentile([10, 20, 30, 40], 95) == pytest.approx(38.5)
    assert percentile([], 95) is None


def test_percentile_rejects_invalid_percentile():
    with pytest.raises(ValueError):
        percentile([1, 2], 101)


def test_live_runner_rejects_unready_endpoint(monkeypatch):
    import scripts.run_task74_snapshot_load as load_module

    monkeypatch.setattr(load_module, "_request_json", lambda *args, **kwargs: (200, {"enabled": True, "ready": False}))
    with pytest.raises(RuntimeError, match="not ready"):
        run_load_test("http://localhost:8000", 1, 1, 1)


def test_caps_are_intentionally_bounded():
    assert MAX_REQUESTS == 200
    assert MAX_CONCURRENCY == 8
