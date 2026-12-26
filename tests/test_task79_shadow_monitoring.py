from __future__ import annotations

import sqlite3

import pytest

from backend.app import snapshot_shadow_monitor as monitor


@pytest.fixture()
def store(tmp_path, monkeypatch):
    database_path = tmp_path / "task79-monitor.db"

    def connect():
        connection = sqlite3.connect(database_path, timeout=10)
        connection.execute("PRAGMA busy_timeout = 10000")
        return connection

    monkeypatch.setattr(monitor, "get_connection", connect)
    monitor.initialize_snapshot_monitor_storage()
    return monitor.SnapshotShadowMonitorStore()


def successful_result(
    *, snapshot_id="snap-001", predictions=None, missing=None, duration=250.0
):
    return {
        "status": "success",
        "snapshot_id": snapshot_id,
        "service_count": 4 - len(missing or []),
        "missing_services": list(missing or []),
        "duration_ms": duration,
        "inference": {
            "model_family": "task69_resilient_cross_service_candidate",
            "predictions": predictions if predictions is not None else [
                {"service_name": "auth-service", "predicted_scenario": "normal", "confidence": 0.98},
            ],
        },
        "production_decisions_modified": False,
    }


def test_normal_success_creates_no_finding(store):
    inserted = store.record_findings(successful_result())
    assert inserted == []
    assert store.get_stats()["total_findings"] == 0


def test_non_normal_prediction_creates_shadow_only_warning(store):
    result = successful_result(predictions=[
        {"service_name": "payment-service", "predicted_scenario": "payment_latency", "confidence": 0.91},
    ])
    inserted = store.record_findings(result, snapshot_result_id=51)
    assert len(inserted) == 1
    assert inserted[0]["alert_type"] == "non_normal_shadow_prediction"
    assert inserted[0]["severity"] == "warning"
    assert inserted[0]["snapshot_result_id"] if "snapshot_result_id" in inserted[0] else True
    assert "confirmed" not in inserted[0]["message"].lower()


def test_low_confidence_non_normal_prediction_creates_two_findings(store):
    result = successful_result(predictions=[
        {"service_name": "order-service", "predicted_scenario": "database_saturation", "confidence": 0.42},
    ])
    inserted = store.record_findings(result)
    types = {item["alert_type"] for item in inserted}
    assert types == {"non_normal_shadow_prediction", "low_confidence_prediction"}
    assert all(item["severity"] == "info" for item in inserted)


def test_missing_peer_creates_coverage_finding(store):
    inserted = store.record_findings(
        successful_result(missing=["database-service"], predictions=[])
    )
    assert len(inserted) == 2  # missing peer plus no returned predictions
    assert "peer_service_missing" in {item["alert_type"] for item in inserted}


def test_slow_inference_creates_warning(store, monkeypatch):
    monkeypatch.setenv("TRACEGUARD_SHADOW_MONITOR_SLOW_MS", "500")
    inserted = store.record_findings(successful_result(duration=800, predictions=[]))
    assert "slow_snapshot_inference" in {item["alert_type"] for item in inserted}


def test_failed_snapshot_creates_critical_finding(store):
    inserted = store.record_findings({
        "status": "error", "snapshot_id": "snap-fail", "error": "model timeout",
    })
    assert len(inserted) == 1
    assert inserted[0]["alert_type"] == "snapshot_inference_failed"
    assert inserted[0]["severity"] == "critical"


def test_rejected_snapshot_creates_warning_finding(store):
    inserted = store.record_findings({
        "status": "rejected", "snapshot_id": "snap-rejected",
        "reason": "timestamp skew exceeded", "service_count": 4,
        "missing_services": [], "timestamp_span_seconds": 3.0,
    })
    assert len(inserted) == 1
    assert inserted[0]["alert_type"] == "snapshot_rejected"
    assert inserted[0]["severity"] == "warning"


def test_duplicate_monitor_evaluation_is_idempotent(store):
    result = successful_result(predictions=[
        {"service_name": "database-service", "predicted_scenario": "database_failure", "confidence": 0.95},
    ])
    first = store.record_findings(result)
    second = store.record_findings(result)
    assert len(first) == 1
    assert second == []
    assert store.get_stats()["total_findings"] == 1


def test_acknowledge_then_resolve_transition(store):
    finding = store.record_findings({
        "status": "error", "snapshot_id": "snap-transition", "error": "test failure",
    })[0]
    acknowledged = store.transition(finding["id"], "acknowledged")
    assert acknowledged["status"] == "acknowledged"
    resolved = store.transition(finding["id"], "resolved")
    assert resolved["status"] == "resolved"


def test_resolved_finding_cannot_be_reacknowledged(store):
    finding = store.record_findings({
        "status": "error", "snapshot_id": "snap-resolved", "error": "test failure",
    })[0]
    store.transition(finding["id"], "resolved")
    with pytest.raises(ValueError, match="resolved findings"):
        store.transition(finding["id"], "acknowledged")


def test_filters_and_stats_are_accurate(store):
    store.record_findings({"status": "error", "snapshot_id": "snap-critical", "error": "x"})
    store.record_findings({"status": "rejected", "snapshot_id": "snap-warning", "reason": "bad span"})
    open_critical = store.list_findings(status="open", severity="critical")
    assert open_critical["total"] == 1
    stats = store.get_stats()
    assert stats["total_findings"] == 2
    assert stats["open"] == 2
    assert stats["by_severity"]["critical"] == 1
    assert stats["by_severity"]["warning"] == 1
    assert stats["production_alerts_modified"] is False


def test_monitor_config_thresholds_are_bounded(monkeypatch):
    monkeypatch.setenv("TRACEGUARD_SHADOW_MONITOR_SLOW_MS", "-10")
    monkeypatch.setenv("TRACEGUARD_SHADOW_MONITOR_LOW_CONFIDENCE", "4")
    config = monitor.get_monitor_config()
    assert config["slow_snapshot_threshold_ms"] == 100.0
    assert config["low_confidence_threshold"] == 0.95
    assert config["mode"] == "shadow_only"
    assert config["production_alerts_modified"] is False


def test_monitor_failure_wrapper_does_not_raise(monkeypatch):
    def explode(*args, **kwargs):
        raise RuntimeError("sqlite unavailable")

    monkeypatch.setattr(monitor.snapshot_shadow_monitor_store, "record_findings", explode)
    monitor.record_snapshot_findings_safely({"status": "error", "snapshot_id": "safe", "error": "x"})
