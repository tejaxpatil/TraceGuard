from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from ml_engine.evaluation.evaluate_task64_shadow import build_report, read_records, write_outputs


def _create_db(path: Path) -> None:
    connection = sqlite3.connect(path)
    connection.execute("""CREATE TABLE shadow_inference_results (
        id INTEGER PRIMARY KEY, created_at TEXT, event_timestamp TEXT, service_name TEXT,
        status TEXT, production_scenario TEXT, production_is_anomaly INTEGER,
        shadow_scenario TEXT, shadow_confidence REAL, shadow_is_anomaly INTEGER,
        shadow_anomaly_score REAL, anomaly_threshold REAL,
        classifier_duration_ms REAL, anomaly_duration_ms REAL, total_duration_ms REAL,
        error TEXT, payload TEXT NOT NULL
    )""")
    rows = [
        (1, "2026-12-25T10:00:00Z", "2026-12-25T09:59:59Z", "auth-service", "success",
         "database_failure", 0, "normal", 0.99, 0, -0.02, 0.05, 10.0, 5.0, 15.0, None,
         json.dumps({"telemetry": {"host": "test-host"}})),
        (2, "2026-12-25T10:00:01Z", "2026-12-25T10:00:00Z", "payment-service", "success",
         "payment_latency", 1, "payment_latency", 0.8, 1, 0.2, 0.05, 12.0, 6.0, 18.0, None,
         json.dumps({"telemetry": {"host": "test-host"}})),
        (3, "2026-12-25T10:00:02Z", "2026-12-25T10:00:01Z", "auth-service", "error",
         None, None, None, None, None, None, None, None, None, None, "candidate failed",
         json.dumps({"telemetry": {"host": "other-host"}})),
    ]
    connection.executemany(
        "INSERT INTO shadow_inference_results VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows
    )
    connection.commit()
    connection.close()


def test_read_records_is_filterable_and_reports_are_read_only(tmp_path: Path) -> None:
    db_path = tmp_path / "traceguard.db"
    _create_db(db_path)

    records = read_records(db_path, host="test-host")
    assert len(records) == 2
    assert all(item["host"] == "test-host" for item in records)

    # Read-only contract: analysis doesn't alter source database contents.
    connection = sqlite3.connect(db_path)
    count = connection.execute("SELECT COUNT(*) FROM shadow_inference_results").fetchone()[0]
    connection.close()
    assert count == 3


def test_report_computes_agreement_and_holds_small_samples() -> None:
    records = [
        {"id": 1, "status": "success", "service_name": "auth-service", "production_scenario": "db", "shadow_scenario": "normal", "production_is_anomaly": False, "shadow_is_anomaly": False, "shadow_confidence": 0.9, "total_duration_ms": 12.0, "classifier_duration_ms": 8.0, "anomaly_duration_ms": 4.0},
        {"id": 2, "status": "success", "service_name": "auth-service", "production_scenario": "auth", "shadow_scenario": "auth", "production_is_anomaly": True, "shadow_is_anomaly": True, "shadow_confidence": 0.7, "total_duration_ms": 18.0, "classifier_duration_ms": 12.0, "anomaly_duration_ms": 6.0},
        {"id": 3, "status": "error", "service_name": "payment-service", "production_scenario": None, "shadow_scenario": None, "production_is_anomaly": None, "shadow_is_anomaly": None, "shadow_confidence": None, "total_duration_ms": None, "classifier_duration_ms": None, "anomaly_duration_ms": None},
    ]
    report = build_report(records, None, minimum_observations=100)
    assert report["sample"]["successful"] == 2
    assert report["sample"]["failed"] == 1
    assert report["production_shadow_comparison"]["scenario_agreement_percent"] == 50.0
    assert report["production_shadow_comparison"]["anomaly_agreement_percent"] == 100.0
    assert report["promotion_review"]["status"] == "HOLD_INSUFFICIENT_SHADOW_SAMPLE"
    assert report["promotion_review"]["eligible_for_automatic_promotion"] is False


def test_outputs_include_csv_json_and_markdown(tmp_path: Path) -> None:
    records = [{
        "id": 1, "created_at": "now", "host": "host-a", "service_name": "auth-service",
        "status": "success", "production_scenario": "old", "shadow_scenario": "normal",
        "production_is_anomaly": False, "shadow_is_anomaly": False,
        "shadow_confidence": 1.0, "shadow_anomaly_score": -0.02, "anomaly_threshold": 0.05,
        "classifier_duration_ms": 8.0, "anomaly_duration_ms": 4.0, "total_duration_ms": 12.0,
        "error": None,
    }]
    report = build_report(records, None, minimum_observations=100)
    write_outputs(records, report, tmp_path)
    assert (tmp_path / "task64_shadow_summary.json").is_file()
    assert (tmp_path / "task64_shadow_records.csv").is_file()
    assert (tmp_path / "TASK64_SHADOW_ANALYSIS.md").is_file()
