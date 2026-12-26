from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app import snapshot_shadow_engine as engine_module
from backend.app import snapshot_shadow_routes as routes_module
from backend.app import snapshot_shadow_service as service_module
from backend.app.snapshot_shadow_engine import SnapshotShadowEngine
from backend.app.snapshot_shadow_routes import SnapshotShadowRequest, router
from backend.app.snapshot_shadow_service import process_snapshot_shadow
from ml_engine.inference.snapshot_correlator import assemble_snapshot


SERVICES = ["auth-service", "order-service", "payment-service", "database-service"]


def event(service: str, index: int = 0, *, timestamp=None) -> dict:
    return {
        "timestamp": timestamp or (datetime(2026, 12, 26, tzinfo=timezone.utc) + timedelta(milliseconds=index * 100)).isoformat(),
        "service_name": service,
        "host": "task72-test",
        "cpu_percent": 30.0 + index,
        "memory_percent": 45.0 + index,
        "latency_ms": 60.0 + index * 5,
        "error_rate": 0.01,
        "request_rate": 40.0 + index,
        "status": "healthy",
    }


class FakeModel:
    def __init__(self):
        self.named_steps = {"classifier": SimpleNamespace(classes_=np.array(["normal", "network_degradation"]))}
        self.seen_columns = None
        self.seen_rows = None

    def predict_proba(self, frame):
        self.seen_columns = list(frame.columns)
        self.seen_rows = len(frame)
        return np.tile(np.array([[0.8, 0.2]]), (len(frame), 1))


class FakeEngine:
    model_path = SimpleNamespace(name="task69_resilient_cross_service_classifier_candidate.joblib")

    def analyze(self, assembly):
        return {
            "model_family": "task69_resilient_cross_service_candidate",
            "predictions": [
                {"service_name": row["service_name"], "predicted_scenario": "normal", "confidence": 0.8}
                for row in assembly.records
            ],
        }


def records_for(snapshot_id="snap-001", count=4, skew_seconds=0.0):
    result = []
    for index, service in enumerate(SERVICES[:count]):
        ts = datetime(2026, 12, 26, tzinfo=timezone.utc) + timedelta(milliseconds=index * 100)
        if index == count - 1:
            ts += timedelta(seconds=skew_seconds)
        record = event(service, index, timestamp=ts.isoformat())
        record["snapshot_id"] = snapshot_id
        result.append(record)
    return result


def test_engine_builds_expected_task69_feature_frame_for_four_services():
    rows = records_for()
    assembly = assemble_snapshot(rows)
    model = FakeModel()
    engine = SnapshotShadowEngine(model=model)
    result = engine.analyze(assembly)
    assert model.seen_rows == 4
    assert "service_name" in model.seen_columns
    assert "snapshot_service_coverage" in model.seen_columns
    assert len(result["predictions"]) == 4
    assert result["model_family"] == "task69_resilient_cross_service_candidate"


def test_engine_scores_three_of_four_without_fabricating_missing_service():
    assembly = assemble_snapshot(records_for(count=3))
    result = SnapshotShadowEngine(model=FakeModel()).analyze(assembly)
    assert assembly.missing_services == ("database-service",)
    assert len(result["predictions"]) == 3
    assert {item["service_name"] for item in result["predictions"]} == set(SERVICES[:3])


def test_engine_rejects_feature_build_on_rejected_snapshot():
    assembly = assemble_snapshot(records_for(count=2))
    with pytest.raises(ValueError, match="rejected snapshot"):
        SnapshotShadowEngine.build_model_frame(assembly)


def test_snapshot_request_limits_payload_to_four_events():
    with pytest.raises(Exception):
        SnapshotShadowRequest(snapshot_id="too-many", events=[event(s) for s in SERVICES] + [event("auth-service")])


def test_snapshot_request_rejects_blank_snapshot_id():
    with pytest.raises(Exception):
        SnapshotShadowRequest(snapshot_id="   ", events=[event(s) for s in SERVICES[:3]])


def test_process_snapshot_shadow_success_is_separate_and_persisted(monkeypatch):
    saved = []
    monkeypatch.setenv("TRACEGUARD_CROSS_SERVICE_SHADOW_ENABLED", "true")
    monkeypatch.setattr(service_module, "get_snapshot_shadow_engine", lambda: FakeEngine())
    monkeypatch.setattr(service_module.snapshot_shadow_store, "add_result", lambda result: saved.append(result) or {"id": 11, "created_at": "2026-12-26T00:00:00+00:00"})
    result = process_snapshot_shadow("snap-success", [event(s, i) for i, s in enumerate(SERVICES)])
    assert result["status"] == "success"
    assert result["production_decisions_modified"] is False
    assert len(result["inference"]["predictions"]) == 4
    assert saved and saved[0]["snapshot_id"] == "snap-success"


def test_process_snapshot_shadow_accepts_three_services(monkeypatch):
    saved = []
    monkeypatch.setenv("TRACEGUARD_CROSS_SERVICE_SHADOW_ENABLED", "true")
    monkeypatch.setattr(service_module, "get_snapshot_shadow_engine", lambda: FakeEngine())
    monkeypatch.setattr(service_module.snapshot_shadow_store, "add_result", lambda result: saved.append(result) or {"id": 12, "created_at": "2026-12-26T00:00:00+00:00"})
    result = process_snapshot_shadow("snap-three", [event(s, i) for i, s in enumerate(SERVICES[:3])])
    assert result["status"] == "success"
    assert result["service_count"] == 3
    assert result["missing_services"] == ["database-service"]
    assert len(result["inference"]["predictions"]) == 3


def test_process_snapshot_shadow_rejects_two_services(monkeypatch):
    saved = []
    monkeypatch.setenv("TRACEGUARD_CROSS_SERVICE_SHADOW_ENABLED", "true")
    monkeypatch.setattr(service_module.snapshot_shadow_store, "add_result", lambda result: saved.append(result) or {"id": 13, "created_at": "2026-12-26T00:00:00+00:00"})
    result = process_snapshot_shadow("snap-two", [event(s, i) for i, s in enumerate(SERVICES[:2])])
    assert result["status"] == "rejected"
    assert result["reason"] == "insufficient_services"
    assert not result.get("inference")
    assert saved[0]["status"] == "rejected"


def test_process_snapshot_shadow_rejects_skew_over_limit(monkeypatch):
    saved = []
    monkeypatch.setenv("TRACEGUARD_CROSS_SERVICE_SHADOW_ENABLED", "true")
    monkeypatch.setattr(service_module.snapshot_shadow_store, "add_result", lambda result: saved.append(result) or {"id": 14, "created_at": "2026-12-26T00:00:00+00:00"})
    result = process_snapshot_shadow("snap-skew", [event(s, i) for i, s in enumerate(SERVICES[:3])] + [event(SERVICES[3], 3, timestamp=(datetime(2026, 12, 26, tzinfo=timezone.utc) + timedelta(seconds=2)).isoformat())])
    assert result["status"] == "rejected"
    assert result["reason"] == "timestamp_skew_exceeded"


def test_process_snapshot_shadow_is_disabled_by_default(monkeypatch):
    monkeypatch.delenv("TRACEGUARD_CROSS_SERVICE_SHADOW_ENABLED", raising=False)
    with pytest.raises(RuntimeError, match="disabled"):
        process_snapshot_shadow("snap-disabled", [event(s, i) for i, s in enumerate(SERVICES)])


def test_process_snapshot_shadow_enforces_request_bound(monkeypatch):
    monkeypatch.setenv("TRACEGUARD_CROSS_SERVICE_SHADOW_ENABLED", "true")
    with pytest.raises(ValueError, match="between 1 and 4"):
        process_snapshot_shadow("snap-too-big", [event(s) for s in SERVICES] + [event("auth-service")])


def test_api_route_validates_and_returns_shadow_result(monkeypatch):
    app = FastAPI()
    app.include_router(router)
    monkeypatch.setenv("TRACEGUARD_CROSS_SERVICE_SHADOW_ENABLED", "true")
    monkeypatch.setattr(routes_module, "get_snapshot_shadow_status", lambda: {"enabled": True, "ready": True})
    monkeypatch.setattr(routes_module, "process_snapshot_shadow", lambda snapshot_id, events: {
        "status": "success", "snapshot_id": snapshot_id, "service_count": len(events),
        "inference": {"predictions": []}, "production_decisions_modified": False,
    })
    response = TestClient(app).post("/api/v1/shadow/snapshots", json={
        "snapshot_id": "api-snap-001",
        "events": [event(s, i) for i, s in enumerate(SERVICES[:3])],
    })
    assert response.status_code == 200
    assert response.json()["snapshot_id"] == "api-snap-001"
    assert response.json()["production_decisions_modified"] is False


def test_api_route_rejects_more_than_four_events(monkeypatch):
    app = FastAPI()
    app.include_router(router)
    monkeypatch.setenv("TRACEGUARD_CROSS_SERVICE_SHADOW_ENABLED", "true")
    monkeypatch.setattr(routes_module, "get_snapshot_shadow_status", lambda: {"enabled": True, "ready": True})
    response = TestClient(app).post("/api/v1/shadow/snapshots", json={
        "snapshot_id": "api-snap-too-many",
        "events": [event(s, i) for i, s in enumerate(SERVICES)] + [event("auth-service")],
    })
    assert response.status_code == 422


def test_snapshot_store_persists_and_filters_results(tmp_path, monkeypatch):
    import sqlite3
    from backend.app import snapshot_shadow_store as store_module

    db_path = tmp_path / "task72.db"
    monkeypatch.setattr(store_module, "get_connection", lambda: sqlite3.connect(db_path))
    store_module.initialize_snapshot_shadow_storage()
    saved = store_module.snapshot_shadow_store.add_result({
        "status": "success", "snapshot_id": "persist-001", "service_count": 3,
        "duration_ms": 12.5, "inference": {"predictions": []},
    })
    assert saved["id"] == 1
    listing = store_module.snapshot_shadow_store.list_results(status="success")
    assert listing["total"] == 1
    assert listing["results"][0]["snapshot_id"] == "persist-001"
    stats = store_module.snapshot_shadow_store.get_stats()
    assert stats["successful"] == 1
    assert stats["retention_limit"] == 5000


def test_engine_rejects_unexpected_model_output_shape():
    class BadShapeModel(FakeModel):
        def predict_proba(self, frame):
            return np.array([[0.8, 0.2]])

    assembly = assemble_snapshot(records_for(count=3))
    with pytest.raises(RuntimeError, match="probability matrix shape"):
        SnapshotShadowEngine(model=BadShapeModel()).analyze(assembly)
