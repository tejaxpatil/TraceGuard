from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone, timedelta

import pytest

from backend.app import snapshot_shadow_store as store_module
from backend.app.snapshot_shadow_store import SnapshotIdConflict, SnapshotShadowStore
from backend.app import snapshot_shadow_service as service_module


def _event(service="auth-service", offset_ms=0, cpu=30.0):
    ts = datetime(2026, 12, 26, tzinfo=timezone.utc) + timedelta(milliseconds=offset_ms)
    return {
        "timestamp": ts.isoformat(), "service_name": service, "host": "task76-test",
        "cpu_percent": cpu, "memory_percent": 45.0, "latency_ms": 70.0,
        "error_rate": 0.01, "request_rate": 40.0, "status": "healthy",
    }


def _sqlite_store(tmp_path, monkeypatch):
    path = tmp_path / "task76.db"
    monkeypatch.setattr(store_module, "get_connection", lambda: sqlite3.connect(path, timeout=5))
    store = SnapshotShadowStore()
    store_module.initialize_snapshot_shadow_storage()
    return store


def test_store_migrates_task72_table_with_request_hash(tmp_path, monkeypatch):
    path = tmp_path / "legacy.db"
    with sqlite3.connect(path) as conn:
        conn.execute("""CREATE TABLE cross_service_shadow_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT, snapshot_id TEXT NOT NULL,
            created_at TEXT NOT NULL, status TEXT NOT NULL,
            service_count INTEGER NOT NULL DEFAULT 0, duration_ms REAL, payload TEXT NOT NULL
        )""")
        conn.execute("INSERT INTO cross_service_shadow_results VALUES (1,'old-1','2026-12-26','success',3,1.0,'{}')")
    monkeypatch.setattr(store_module, "get_connection", lambda: sqlite3.connect(path, timeout=5))
    store_module.initialize_snapshot_shadow_storage()
    with sqlite3.connect(path) as conn:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(cross_service_shadow_results)")}
        indexes = [row[1] for row in conn.execute("PRAGMA index_list(cross_service_shadow_results)")]
    assert "request_hash" in cols
    assert "uq_cross_service_shadow_results_snapshot_id" in indexes


def test_store_returns_same_record_for_same_id_and_hash(tmp_path, monkeypatch):
    store = _sqlite_store(tmp_path, monkeypatch)
    first = store.add_result({"status": "success", "snapshot_id": "same", "service_count": 3,
                              "duration_ms": 10, "_request_hash": "abc"})
    second = store.add_result({"status": "success", "snapshot_id": "same", "service_count": 3,
                               "duration_ms": 20, "_request_hash": "abc"})
    assert first["id"] == second["id"]
    assert second["duplicate"] is True
    assert store.get_stats()["total_snapshots"] == 1


def test_store_rejects_same_id_with_different_hash(tmp_path, monkeypatch):
    store = _sqlite_store(tmp_path, monkeypatch)
    store.add_result({"status": "success", "snapshot_id": "same", "_request_hash": "abc"})
    with pytest.raises(SnapshotIdConflict):
        store.add_result({"status": "success", "snapshot_id": "same", "_request_hash": "xyz"})
    assert store.get_stats()["total_snapshots"] == 1


def test_fingerprint_is_independent_of_event_order():
    events = [_event("auth-service", 0), _event("order-service", 100), _event("payment-service", 200)]
    assert service_module._request_fingerprint(events) == service_module._request_fingerprint(list(reversed(events)))


def test_process_replay_returns_cached_result_without_second_inference(monkeypatch):
    events = [_event("auth-service", 0), _event("order-service", 100), _event("payment-service", 200)]
    fingerprint = service_module._request_fingerprint(events)
    cached = {"status": "success", "snapshot_id": "retry-1", "service_count": 3,
              "inference": {"predictions": []}, "id": 7, "created_at": "2026-12-26"}
    monkeypatch.setenv("TRACEGUARD_CROSS_SERVICE_SHADOW_ENABLED", "true")
    monkeypatch.setattr(service_module.snapshot_shadow_store, "get_existing",
                        lambda snapshot_id: {"request_hash": fingerprint, "result": cached})
    monkeypatch.setattr(service_module, "get_snapshot_shadow_engine",
                        lambda: (_ for _ in ()).throw(AssertionError("inference must not run on replay")))
    replay = service_module.process_snapshot_shadow("retry-1", events)
    assert replay["idempotent_replay"] is True
    assert replay["id"] == 7


def test_process_rejects_snapshot_id_reused_for_changed_payload(monkeypatch):
    events = [_event("auth-service", 0), _event("order-service", 100), _event("payment-service", 200)]
    monkeypatch.setenv("TRACEGUARD_CROSS_SERVICE_SHADOW_ENABLED", "true")
    monkeypatch.setattr(service_module.snapshot_shadow_store, "get_existing",
                        lambda snapshot_id: {"request_hash": "different", "result": {"snapshot_id": snapshot_id}})
    with pytest.raises(SnapshotIdConflict):
        service_module.process_snapshot_shadow("retry-2", events)


def test_store_rejects_legacy_record_reuse_without_fingerprint(tmp_path, monkeypatch):
    store = _sqlite_store(tmp_path, monkeypatch)
    store.add_result({"status": "success", "snapshot_id": "legacy-no-hash"})
    with pytest.raises(SnapshotIdConflict):
        store.add_result({"status": "success", "snapshot_id": "legacy-no-hash", "_request_hash": "abc"})


def test_idempotency_hash_not_exposed_in_persisted_payload(tmp_path, monkeypatch):
    store = _sqlite_store(tmp_path, monkeypatch)
    store.add_result({"status": "success", "snapshot_id": "private-hash", "_request_hash": "abc"})
    result = store.list_results()["results"][0]
    assert "_request_hash" not in result
    existing = store.get_existing("private-hash")
    assert existing["request_hash"] == "abc"


def test_concurrent_duplicate_requests_run_inference_once(tmp_path, monkeypatch):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    _sqlite_store(tmp_path, monkeypatch)
    events = [_event("auth-service", 0), _event("order-service", 100), _event("payment-service", 200)]
    monkeypatch.setenv("TRACEGUARD_CROSS_SERVICE_SHADOW_ENABLED", "true")
    counter = {"calls": 0}
    counter_lock = threading.Lock()

    class SlowEngine:
        def analyze(self, assembly):
            with counter_lock:
                counter["calls"] += 1
            time.sleep(0.05)
            return {"model_family": "test", "predictions": []}

    monkeypatch.setattr(service_module, "get_snapshot_shadow_engine", lambda: SlowEngine())
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(service_module.process_snapshot_shadow, "concurrent-retry", events)
                   for _ in range(2)]
        results = [future.result(timeout=5) for future in futures]

    assert counter["calls"] == 1
    assert sum(bool(result.get("idempotent_replay")) for result in results) == 1
    assert service_module.snapshot_shadow_store.get_stats()["total_snapshots"] == 1
