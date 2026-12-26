"""Persistent storage for non-production shadow inference results."""
from __future__ import annotations

import json
from contextlib import closing
from datetime import datetime, timezone
from typing import Any

from backend.app.database import get_connection


TABLE_NAME = "shadow_inference_results"


def initialize_shadow_storage() -> None:
    """Create the shadow results table and indexes; safe to call repeatedly."""
    with closing(get_connection()) as connection:
        with connection:
            connection.execute(
                f"""CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    event_timestamp TEXT,
                    service_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    production_scenario TEXT,
                    production_is_anomaly INTEGER,
                    shadow_scenario TEXT,
                    shadow_confidence REAL,
                    shadow_is_anomaly INTEGER,
                    shadow_anomaly_score REAL,
                    anomaly_threshold REAL,
                    classifier_duration_ms REAL,
                    anomaly_duration_ms REAL,
                    total_duration_ms REAL,
                    error TEXT,
                    payload TEXT NOT NULL
                )"""
            )
            connection.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{TABLE_NAME}_created_at "
                f"ON {TABLE_NAME}(created_at DESC)"
            )
            connection.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{TABLE_NAME}_service "
                f"ON {TABLE_NAME}(service_name, created_at DESC)"
            )
            connection.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{TABLE_NAME}_status "
                f"ON {TABLE_NAME}(status, created_at DESC)"
            )


class ShadowResultStore:
    """SQLite-backed store; intentionally separate from production intelligence."""

    def add_result(self, result: dict[str, Any]) -> dict[str, Any]:
        created_at = datetime.now(timezone.utc).isoformat()
        event = result.get("telemetry") or {}
        production = result.get("production") or {}
        shadow = result.get("shadow") or {}
        timings = result.get("timings_ms") or {}
        payload = dict(result)
        payload["created_at"] = created_at

        with closing(get_connection()) as connection:
            with connection:
                cursor = connection.execute(
                    f"""INSERT INTO {TABLE_NAME} (
                        created_at, event_timestamp, service_name, status,
                        production_scenario, production_is_anomaly,
                        shadow_scenario, shadow_confidence, shadow_is_anomaly,
                        shadow_anomaly_score, anomaly_threshold,
                        classifier_duration_ms, anomaly_duration_ms,
                        total_duration_ms, error, payload
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        created_at,
                        event.get("timestamp"),
                        str(event.get("service_name", "unknown")),
                        str(result.get("status", "error")),
                        production.get("predicted_scenario"),
                        _as_int_or_none(production.get("is_anomaly")),
                        shadow.get("predicted_scenario"),
                        _as_float_or_none(shadow.get("classification_confidence")),
                        _as_int_or_none(shadow.get("is_anomaly")),
                        _as_float_or_none(shadow.get("anomaly_score")),
                        _as_float_or_none(shadow.get("anomaly_threshold")),
                        _as_float_or_none(timings.get("classifier")),
                        _as_float_or_none(timings.get("anomaly")),
                        _as_float_or_none(timings.get("total")),
                        result.get("error"),
                        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                    ),
                )
                result_id = int(cursor.lastrowid)
                # Bound storage growth without adding a DELETE on every event.
                if result_id % 500 == 0:
                    connection.execute(
                        f"DELETE FROM {TABLE_NAME} WHERE id NOT IN "
                        f"(SELECT id FROM {TABLE_NAME} ORDER BY id DESC LIMIT 50000)"
                    )
        return {"id": result_id, "created_at": created_at}

    def list_results(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        service_name: str | None = None,
        status: str = "all",
        anomaly_only: bool = False,
    ) -> dict[str, Any]:
        clauses: list[str] = []
        params: list[Any] = []
        if service_name:
            clauses.append("service_name = ?")
            params.append(service_name)
        if status != "all":
            clauses.append("status = ?")
            params.append(status)
        if anomaly_only:
            clauses.append("shadow_is_anomaly = 1")
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""

        with closing(get_connection()) as connection:
            total = int(
                connection.execute(
                    f"SELECT COUNT(*) FROM {TABLE_NAME}{where}", params
                ).fetchone()[0]
            )
            rows = connection.execute(
                f"SELECT id, created_at, payload FROM {TABLE_NAME}{where} "
                "ORDER BY id DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
        results = []
        for row_id, created_at, payload in rows:
            item = json.loads(payload)
            item["id"] = int(row_id)
            item["created_at"] = created_at
            results.append(item)
        return {
            "count": len(results),
            "total": total,
            "limit": limit,
            "offset": offset,
            "results": results,
        }

    def get_stats(self) -> dict[str, Any]:
        with closing(get_connection()) as connection:
            row = connection.execute(
                f"""SELECT
                    COUNT(*),
                    SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END),
                    SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END),
                    AVG(total_duration_ms),
                    MAX(CASE WHEN status = 'success' THEN created_at END)
                FROM {TABLE_NAME}"""
            ).fetchone()
        return {
            "total_records": int(row[0] or 0),
            "successful": int(row[1] or 0),
            "failed": int(row[2] or 0),
            "average_duration_ms": round(float(row[3]), 4) if row[3] is not None else None,
            "last_success_at": row[4],
        }



def _as_float_or_none(value: Any) -> float | None:
    return None if value is None else float(value)


def _as_int_or_none(value: Any) -> int | None:
    return None if value is None else int(bool(value))


shadow_store = ShadowResultStore()
