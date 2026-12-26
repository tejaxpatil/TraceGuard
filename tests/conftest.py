"""Shared fixtures for isolated TraceGuard API tests."""
from __future__ import annotations

import importlib
from typing import Callable

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def app_module(tmp_path, monkeypatch):
    """Import the application against a fresh SQLite database per test."""
    database = importlib.import_module("backend.app.database")

    test_data_dir = tmp_path / "data"
    test_data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(database, "DATA_DIR", test_data_dir)
    monkeypatch.setattr(database, "DATABASE_PATH", test_data_dir / "traceguard_test.db")

    # The stores resolve get_connection() dynamically, so changing these module
    # paths before initialization isolates every test from data/traceguard.db.
    database.initialize_database()

    alert_store_module = importlib.import_module("backend.app.alert_store")
    alert_store_module.alert_store._ensure_incident_schema()

    return importlib.import_module("backend.app.main")


@pytest.fixture
def client(app_module):
    """FastAPI TestClient backed by the per-test temporary database."""
    with TestClient(app_module.app) as test_client:
        yield test_client


@pytest.fixture
def stub_analysis(app_module, monkeypatch) -> Callable[..., None]:
    """Install deterministic ML output for alert/workflow tests."""
    def install(
        *,
        scenario: str = "auth_cpu_spike",
        confidence: float = 0.88,
        is_anomaly: bool = True,
    ) -> None:
        def fake_analyze_event(event):
            return {
                "timestamp": event.timestamp.isoformat(),
                "service_name": event.service_name,
                "host": event.host,
                "assessment": (
                    "Potential anomaly detected" if is_anomaly else "Normal behaviour"
                ),
                "is_anomaly": is_anomaly,
                "anomaly_status": "anomaly" if is_anomaly else "normal",
                "anomaly_score": -0.12 if is_anomaly else 0.08,
                "predicted_scenario": scenario,
                "classification_confidence": confidence,
                "confidence_level": (
                    "high" if confidence >= 0.80
                    else "moderate" if confidence >= 0.60
                    else "low"
                ),
                "top_predictions": [
                    {"scenario": scenario, "probability": confidence}
                ],
                "interpretation": (
                    "Test fixture output; a prediction is not a confirmed root cause."
                ),
            }

        monkeypatch.setattr(app_module, "analyze_event", fake_analyze_event)

    return install
