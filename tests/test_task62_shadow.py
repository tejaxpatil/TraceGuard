from __future__ import annotations

import sqlite3

import numpy as np
import pytest

from backend.app import shadow_store as store_module
from backend.app import shadow_service
from backend.app.shadow_engine import ShadowModelEngine
from backend.app.shadow_store import initialize_shadow_storage, shadow_store


@pytest.fixture
def isolated_shadow_db(tmp_path, monkeypatch):
    db_path = tmp_path / "shadow-test.db"

    def connect():
        connection = sqlite3.connect(db_path, timeout=30)
        connection.execute("PRAGMA busy_timeout=30000")
        return connection

    monkeypatch.setattr(store_module, "get_connection", connect)
    initialize_shadow_storage()
    return db_path


def _record(service="auth-service", status="success", is_anomaly=False):
    return {
        "status": status,
        "telemetry": {"timestamp": "2026-12-25T10:00:00Z", "service_name": service},
        "production": {"predicted_scenario": "auth_cpu_spike", "is_anomaly": True},
        "shadow": {
            "predicted_scenario": "auth_cpu_spike",
            "classification_confidence": 0.91,
            "is_anomaly": is_anomaly,
            "anomaly_score": 0.07,
            "anomaly_threshold": 0.0497868,
        },
        "timings_ms": {"classifier": 1.1, "anomaly": 0.8, "total": 2.0},
        "error": None if status == "success" else "candidate unavailable",
    }


def test_shadow_store_persists_and_lists_results(isolated_shadow_db):
    inserted = shadow_store.add_result(_record())
    response = shadow_store.list_results()
    assert inserted["id"] == 1
    assert response["total"] == 1
    assert response["results"][0]["telemetry"]["service_name"] == "auth-service"
    assert shadow_store.get_stats()["successful"] == 1


def test_shadow_store_filters_service_status_and_anomalies(isolated_shadow_db):
    shadow_store.add_result(_record(service="auth-service", is_anomaly=True))
    shadow_store.add_result(_record(service="payment-service", status="error"))
    assert shadow_store.list_results(service_name="auth-service")["total"] == 1
    assert shadow_store.list_results(status="error")["total"] == 1
    assert shadow_store.list_results(anomaly_only=True)["total"] == 1
    stats = shadow_store.get_stats()
    assert stats["total_records"] == 2
    assert stats["failed"] == 1


def test_candidate_engine_applies_calibrated_score_threshold():
    class FakeClassifierStep:
        classes_ = np.array(["normal", "payment_latency"])

    class FakeClassifier:
        named_steps = {"classifier": FakeClassifierStep()}

        def predict_proba(self, frame):
            assert "service_name" in frame.columns
            return np.array([[0.15, 0.85]])

    class FakeAnomaly:
        def decision_function(self, frame):
            return np.array([-0.06])

    engine = ShadowModelEngine.__new__(ShadowModelEngine)
    engine.classifier = FakeClassifier()
    engine.anomaly_detector = FakeAnomaly()
    engine.classifier_path = type("P", (), {"name": "classifier.joblib"})()
    engine.anomaly_path = type("P", (), {"name": "anomaly.joblib"})()
    engine.anomaly_threshold = 0.0497868
    telemetry = {
        "cpu_percent": 45, "memory_percent": 50, "latency_ms": 800,
        "error_rate": 0.1, "request_rate": 30, "service_name": "payment-service",
    }
    result = engine.analyze(telemetry)
    assert result["predicted_scenario"] == "payment_latency"
    assert result["is_anomaly"] is True
    assert result["anomaly_score"] == pytest.approx(0.06)


def test_shadow_service_persists_success_without_changing_production(isolated_shadow_db, monkeypatch):
    class FakeEngine:
        def analyze(self, telemetry):
            return {
                "predicted_scenario": "auth_cpu_spike",
                "classification_confidence": 0.9,
                "top_predictions": [],
                "is_anomaly": True,
                "anomaly_score": 0.08,
                "anomaly_threshold": 0.0497868,
                "timings_ms": {"classifier": 1.0, "anomaly": 1.0, "total": 2.0},
            }

    monkeypatch.setenv("TRACEGUARD_SHADOW_ENABLED", "true")
    monkeypatch.setattr(shadow_service, "get_shadow_engine", lambda: FakeEngine())
    production = {"predicted_scenario": "legacy_context", "is_anomaly": False}
    telemetry = {
        "timestamp": "2026-12-25T10:00:00Z", "service_name": "auth-service",
        "host": "test", "cpu_percent": 95, "memory_percent": 60,
        "latency_ms": 500, "error_rate": 0.1, "request_rate": 20, "status": "degraded",
    }
    outcome = shadow_service.run_shadow_safely(telemetry, production)
    assert outcome["stored"] is True
    saved = shadow_store.list_results()["results"][0]
    assert saved["production"]["is_anomaly"] is False
    assert saved["shadow"]["is_anomaly"] is True
    assert shadow_store.get_stats()["successful"] == 1


def test_shadow_failure_is_recorded_and_contained(isolated_shadow_db, monkeypatch):
    class BrokenEngine:
        def analyze(self, telemetry):
            raise RuntimeError("candidate inference error")

    monkeypatch.setenv("TRACEGUARD_SHADOW_ENABLED", "true")
    monkeypatch.setattr(shadow_service, "get_shadow_engine", lambda: BrokenEngine())
    outcome = shadow_service.run_shadow_safely(
        {"service_name": "order-service", "timestamp": "2026-12-25T10:00:00Z"},
        {"predicted_scenario": "normal", "is_anomaly": False},
    )
    assert outcome is not None and outcome["status"] == "error"
    assert shadow_store.get_stats()["failed"] == 1


def test_disabled_shadow_skips_inference_and_storage(isolated_shadow_db, monkeypatch):
    monkeypatch.setenv("TRACEGUARD_SHADOW_ENABLED", "false")
    monkeypatch.setattr(
        shadow_service,
        "get_shadow_engine",
        lambda: (_ for _ in ()).throw(AssertionError("must not load model")),
    )
    result = shadow_service.run_shadow_safely(
        {"service_name": "auth-service"}, {"is_anomaly": False}
    )
    assert result is None
    assert shadow_store.get_stats()["total_records"] == 0
