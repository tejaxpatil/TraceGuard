from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from backend.app import snapshot_shadow_correlation as correlation
from backend.app import snapshot_shadow_monitor as monitor


@pytest.fixture()
def stores(tmp_path, monkeypatch):
    database_path = tmp_path / "task81-correlation.db"

    def connect():
        connection = sqlite3.connect(database_path, timeout=10)
        connection.execute("PRAGMA busy_timeout = 10000")
        return connection

    monkeypatch.setattr(correlation, "get_connection", connect)
    monkeypatch.setattr(monitor, "get_connection", connect)
    correlation.initialize_snapshot_shadow_correlation_storage()
    monitor.initialize_snapshot_monitor_storage()
    return correlation.snapshot_shadow_correlation_store, monitor.snapshot_shadow_monitor_store


def finding(
    finding_id: int,
    *,
    snapshot_id: str,
    alert_type: str = "non_normal_shadow_prediction",
    severity: str = "warning",
    service_name: str | None = "payment-service",
    scenario: str | None = "payment_latency",
    created_at: datetime | None = None,
    details: dict | None = None,
):
    created_at = created_at or datetime(2026, 12, 26, 10, 0, tzinfo=timezone.utc)
    return {
        "id": finding_id,
        "snapshot_id": snapshot_id,
        "alert_type": alert_type,
        "severity": severity,
        "service_name": service_name,
        "scenario": scenario,
        "confidence": 0.92,
        "message": f"Finding {finding_id}",
        "created_at": created_at.isoformat(),
        "details": details or {},
    }


def insert_raw_finding(item):
    with correlation.get_connection() as connection:
        connection.execute(
            """INSERT INTO cross_service_shadow_monitor_events (
                id, dedupe_key, snapshot_id, snapshot_result_id, created_at, updated_at,
                alert_type, severity, service_name, scenario, confidence, message, status, details
            ) VALUES (?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?)""",
            (
                item["id"], f"test-dedupe-{item['id']}", item["snapshot_id"],
                item["created_at"], item["created_at"], item["alert_type"],
                item["severity"], item["service_name"], item["scenario"],
                item["confidence"], item["message"], __import__("json").dumps(item["details"]),
            ),
        )


def test_repeated_same_signature_is_grouped_and_noise_counted(stores):
    store, _ = stores
    t0 = datetime(2026, 12, 26, 10, 0, tzinfo=timezone.utc)
    refs = store.correlate_findings([
        finding(1, snapshot_id="snap-1", created_at=t0),
        finding(2, snapshot_id="snap-2", created_at=t0 + timedelta(seconds=45)),
        finding(3, snapshot_id="snap-3", created_at=t0 + timedelta(seconds=90)),
    ])
    assert len({item["episode_id"] for item in refs}) == 1
    stats = store.get_stats()
    assert stats["total_episodes"] == 1
    assert stats["grouped_findings"] == 3
    assert stats["suppressed_findings"] == 2
    assert stats["noise_reduction_percent"] == pytest.approx(66.67, abs=0.01)


def test_non_normal_and_low_confidence_for_same_prediction_share_episode(stores):
    store, _ = stores
    items = [
        finding(1, snapshot_id="snap-1", alert_type="non_normal_shadow_prediction"),
        finding(2, snapshot_id="snap-1", alert_type="low_confidence_prediction", severity="info"),
    ]
    for item in items:
        insert_raw_finding(item)
    refs = store.correlate_findings(items)
    assert refs[0]["episode_id"] == refs[1]["episode_id"]
    episode = store.get_episode(refs[0]["episode_id"])
    assert episode["family"] == "service_prediction"
    assert episode["occurrence_count"] == 2
    assert len(episode["findings"]) == 2


def test_different_services_or_scenarios_do_not_merge(stores):
    store, _ = stores
    refs = store.correlate_findings([
        finding(1, snapshot_id="snap-1", service_name="payment-service", scenario="payment_latency"),
        finding(2, snapshot_id="snap-2", service_name="order-service", scenario="payment_latency"),
        finding(3, snapshot_id="snap-3", service_name="payment-service", scenario="database_saturation"),
    ])
    assert len({item["episode_id"] for item in refs}) == 3


def test_findings_in_different_windows_do_not_merge(stores):
    store, _ = stores
    t0 = datetime(2026, 12, 26, 10, 0, tzinfo=timezone.utc)
    refs = store.correlate_findings([
        finding(1, snapshot_id="snap-1", created_at=t0),
        finding(2, snapshot_id="snap-2", created_at=t0 + timedelta(minutes=6)),
    ])
    assert refs[0]["episode_id"] != refs[1]["episode_id"]


def test_severity_escalates_within_episode(stores):
    store, _ = stores
    t0 = datetime(2026, 12, 26, 10, 0, tzinfo=timezone.utc)
    refs = store.correlate_findings([
        finding(1, snapshot_id="snap-1", severity="info", created_at=t0),
        finding(2, snapshot_id="snap-2", severity="critical", created_at=t0 + timedelta(seconds=10)),
    ])
    episode = store.get_episode(refs[0]["episode_id"])
    assert episode["severity"] == "critical"
    assert episode["occurrence_count"] == 2


def test_acknowledge_resolve_and_new_episode_after_resolution(stores):
    store, _ = stores
    t0 = datetime(2026, 12, 26, 10, 0, tzinfo=timezone.utc)
    first = store.correlate_findings([finding(1, snapshot_id="snap-1", created_at=t0)])[0]
    assert store.transition(first["episode_id"], "acknowledged")["status"] == "acknowledged"
    assert store.transition(first["episode_id"], "resolved")["status"] == "resolved"
    second = store.correlate_findings([
        finding(2, snapshot_id="snap-2", created_at=t0 + timedelta(seconds=20))
    ])[0]
    assert second["episode_id"] != first["episode_id"]
    with pytest.raises(ValueError, match="resolved episodes"):
        store.transition(first["episode_id"], "acknowledged")


def test_missing_peer_findings_correlate_by_missing_peer_set(stores):
    store, _ = stores
    t0 = datetime(2026, 12, 26, 10, 0, tzinfo=timezone.utc)
    refs = store.correlate_findings([
        finding(1, snapshot_id="snap-1", alert_type="peer_service_missing", service_name=None,
                scenario=None, details={"missing_services": ["database-service"]}, created_at=t0),
        finding(2, snapshot_id="snap-2", alert_type="peer_service_missing", service_name=None,
                scenario=None, details={"missing_services": ["database-service"]}, created_at=t0 + timedelta(seconds=20)),
    ])
    assert refs[0]["episode_id"] == refs[1]["episode_id"]
    assert store.get_episode(refs[0]["episode_id"])["family"] == "peer_coverage"


def test_pipeline_failure_and_latency_are_separate_families(stores):
    store, _ = stores
    refs = store.correlate_findings([
        finding(1, snapshot_id="snap-1", alert_type="snapshot_inference_failed", service_name=None, scenario=None),
        finding(2, snapshot_id="snap-2", alert_type="slow_snapshot_inference", service_name=None, scenario=None),
    ])
    assert refs[0]["episode_id"] != refs[1]["episode_id"]


def test_episode_filter_and_detail_include_original_findings(stores):
    store, _ = stores
    items = [
        finding(1, snapshot_id="snap-1", severity="warning"),
        finding(2, snapshot_id="snap-2", severity="critical"),
    ]
    for item in items:
        insert_raw_finding(item)
    refs = store.correlate_findings(items)
    episode_id = refs[0]["episode_id"]
    results = store.list_episodes(status="open", severity="critical")
    assert results["total"] == 1
    episode = store.get_episode(episode_id)
    assert len(episode["findings"]) == 2
    assert episode["distinct_snapshots"] == 2


def test_resolution_state_and_episode_counts_are_isolated(stores):
    store, _ = stores
    ref = store.correlate_findings([finding(1, snapshot_id="snap-1")])[0]
    store.transition(ref["episode_id"], "resolved")
    stats = store.get_stats()
    assert stats["resolved"] == 1
    assert stats["open"] == 0
    assert stats["production_alerts_modified"] is False


def test_monitor_store_links_new_findings_to_episodes(stores):
    _, monitor_store = stores
    result = {
        "status": "success",
        "snapshot_id": "snapshot-integration",
        "service_count": 4,
        "missing_services": [],
        "duration_ms": 150.0,
        "inference": {
            "model_family": "task69_resilient_cross_service_candidate",
            "predictions": [{
                "service_name": "payment-service",
                "predicted_scenario": "payment_latency",
                "confidence": 0.92,
            }],
        },
    }
    inserted = monitor_store.record_findings(result)
    assert len(inserted) == 1
    assert inserted[0]["episode_id"] is not None
    assert monitor_store.get_stats()["total_findings"] == 1


def test_correlation_window_is_bounded(monkeypatch):
    monkeypatch.setenv("TRACEGUARD_SHADOW_CORRELATION_WINDOW_SECONDS", "5")
    assert correlation.get_correlation_window_seconds() == 60
    monkeypatch.setenv("TRACEGUARD_SHADOW_CORRELATION_WINDOW_SECONDS", "99999")
    assert correlation.get_correlation_window_seconds() == 3600
