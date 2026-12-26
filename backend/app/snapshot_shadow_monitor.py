"""Task 79: isolated operational findings for cross-service shadow snapshots.

These findings describe candidate-model outputs and shadow-pipeline health only.
They never create or modify production alert/incident records.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from typing import Any, Mapping

from backend.app.database import get_connection

TABLE_NAME = "cross_service_shadow_monitor_events"
MAX_RECORDS = 10_000
KNOWN_SEVERITIES = {"critical", "warning", "info"}
KNOWN_STATUSES = {"open", "acknowledged", "resolved"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _thresholds() -> dict[str, float]:
    try:
        slow_ms = float(os.getenv("TRACEGUARD_SHADOW_MONITOR_SLOW_MS", "1000"))
    except (TypeError, ValueError):
        slow_ms = 1000.0
    try:
        low_confidence = float(os.getenv("TRACEGUARD_SHADOW_MONITOR_LOW_CONFIDENCE", "0.60"))
    except (TypeError, ValueError):
        low_confidence = 0.60
    return {
        "slow_snapshot_ms": min(max(slow_ms, 100.0), 60_000.0),
        "low_confidence": min(max(low_confidence, 0.05), 0.95),
    }


def get_monitor_config() -> dict[str, Any]:
    thresholds = _thresholds()
    return {
        "enabled": True,
        "mode": "shadow_only",
        "slow_snapshot_threshold_ms": thresholds["slow_snapshot_ms"],
        "low_confidence_threshold": thresholds["low_confidence"],
        "non_normal_prediction_is_confirmed_incident": False,
        "production_alerts_modified": False,
        "retention_limit": MAX_RECORDS,
        "correlated_episodes_enabled": True,
        "correlation_mode": "fixed_window_signature_grouping",
    }


def initialize_snapshot_monitor_storage() -> None:
    with closing(get_connection()) as connection:
        with connection:
            connection.execute(
                f"""CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dedupe_key TEXT NOT NULL UNIQUE,
                    snapshot_id TEXT NOT NULL,
                    snapshot_result_id INTEGER,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    alert_type TEXT NOT NULL,
                    severity TEXT NOT NULL CHECK(severity IN ('critical','warning','info')),
                    service_name TEXT,
                    scenario TEXT,
                    confidence REAL,
                    message TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'open'
                        CHECK(status IN ('open','acknowledged','resolved')),
                    details TEXT NOT NULL
                )"""
            )
            connection.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{TABLE_NAME}_status_created "
                f"ON {TABLE_NAME}(status, created_at DESC)"
            )
            connection.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{TABLE_NAME}_snapshot "
                f"ON {TABLE_NAME}(snapshot_id)"
            )


def build_findings(snapshot_result: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Pure, deterministic monitor rules for a persisted snapshot response."""
    status = str(snapshot_result.get("status", "error"))
    snapshot_id = str(snapshot_result.get("snapshot_id", "unknown"))
    duration = snapshot_result.get("duration_ms")
    findings: list[dict[str, Any]] = []
    thresholds = _thresholds()

    def add(
        alert_type: str,
        severity: str,
        message: str,
        *,
        service_name: str | None = None,
        scenario: str | None = None,
        confidence: float | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        identity = "|".join((snapshot_id, alert_type, service_name or "", scenario or ""))
        dedupe_key = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        findings.append({
            "dedupe_key": dedupe_key,
            "snapshot_id": snapshot_id,
            "alert_type": alert_type,
            "severity": severity,
            "service_name": service_name,
            "scenario": scenario,
            "confidence": confidence,
            "message": message,
            "details": dict(details or {}),
        })

    if status == "error":
        add(
            "snapshot_inference_failed", "critical",
            f"Cross-service shadow inference failed for snapshot {snapshot_id}.",
            details={"error": snapshot_result.get("error")},
        )
        return findings

    if status == "rejected":
        add(
            "snapshot_rejected", "warning",
            f"Cross-service snapshot {snapshot_id} was rejected by correlation validation.",
            details={
                "reason": snapshot_result.get("reason"),
                "service_count": snapshot_result.get("service_count"),
                "missing_services": snapshot_result.get("missing_services", []),
                "timestamp_span_seconds": snapshot_result.get("timestamp_span_seconds"),
            },
        )
        return findings

    if status != "success":
        add(
            "snapshot_unknown_status", "warning",
            f"Snapshot {snapshot_id} has unrecognized status {status!r}.",
            details={"status": status},
        )
        return findings

    missing = list(snapshot_result.get("missing_services") or [])
    if missing:
        add(
            "peer_service_missing", "warning",
            f"Snapshot {snapshot_id} was evaluated with {len(missing)} peer service(s) missing.",
            details={
                "missing_services": missing,
                "service_count": snapshot_result.get("service_count"),
            },
        )

    try:
        duration_value = float(duration) if duration is not None else None
    except (TypeError, ValueError):
        duration_value = None
    if duration_value is not None and duration_value >= thresholds["slow_snapshot_ms"]:
        add(
            "slow_snapshot_inference", "warning",
            f"Snapshot {snapshot_id} inference took {duration_value:.1f} ms.",
            details={
                "duration_ms": duration_value,
                "threshold_ms": thresholds["slow_snapshot_ms"],
            },
        )

    inference = snapshot_result.get("inference") or {}
    predictions = inference.get("predictions") or []
    for prediction in predictions:
        service = str(prediction.get("service_name") or "unknown-service")
        scenario = str(prediction.get("predicted_scenario") or "unknown")
        try:
            confidence = float(prediction.get("confidence"))
        except (TypeError, ValueError):
            confidence = None
        confidence_ok = confidence is not None and 0.0 <= confidence <= 1.0

        # A non-normal scenario is a model finding, not a confirmed production incident.
        if scenario != "normal":
            severity = "warning" if confidence_ok and confidence >= 0.80 else "info"
            add(
                "non_normal_shadow_prediction", severity,
                f"Shadow candidate predicted {scenario} for {service}.",
                service_name=service,
                scenario=scenario,
                confidence=confidence if confidence_ok else None,
                details={"model_family": inference.get("model_family")},
            )

        if not confidence_ok or confidence < thresholds["low_confidence"]:
            add(
                "low_confidence_prediction", "info",
                f"Shadow prediction confidence is below threshold for {service}.",
                service_name=service,
                scenario=scenario,
                confidence=confidence if confidence_ok else None,
                details={"threshold": thresholds["low_confidence"]},
            )

    if not predictions:
        add(
            "snapshot_without_predictions", "warning",
            f"Successful snapshot {snapshot_id} returned no service predictions.",
            details={"service_count": snapshot_result.get("service_count")},
        )
    return findings


class SnapshotShadowMonitorStore:
    def record_findings(
        self, snapshot_result: Mapping[str, Any], *, snapshot_result_id: int | None = None
    ) -> list[dict[str, Any]]:
        initialize_snapshot_monitor_storage()
        findings = build_findings(snapshot_result)
        if not findings:
            return []
        now = _utc_now()
        inserted: list[dict[str, Any]] = []
        with closing(get_connection()) as connection:
            with connection:
                for finding in findings:
                    cursor = connection.execute(
                        f"""INSERT OR IGNORE INTO {TABLE_NAME} (
                            dedupe_key, snapshot_id, snapshot_result_id,
                            created_at, updated_at, alert_type, severity,
                            service_name, scenario, confidence, message, status, details
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?)""",
                        (
                            finding["dedupe_key"], finding["snapshot_id"], snapshot_result_id,
                            now, now, finding["alert_type"], finding["severity"],
                            finding["service_name"], finding["scenario"], finding["confidence"],
                            finding["message"], json.dumps(finding["details"], ensure_ascii=False),
                        ),
                    )
                    if cursor.rowcount:
                        inserted.append({**finding, "id": int(cursor.lastrowid), "snapshot_result_id": snapshot_result_id, "status": "open", "created_at": now})
                max_id = connection.execute(f"SELECT COALESCE(MAX(id), 0) FROM {TABLE_NAME}").fetchone()[0]
                if max_id and max_id % 100 == 0:
                    connection.execute(
                        f"DELETE FROM {TABLE_NAME} WHERE id NOT IN "
                        f"(SELECT id FROM {TABLE_NAME} ORDER BY id DESC LIMIT ?)",
                        (MAX_RECORDS,),
                    )
        if inserted:
            # Correlation is best-effort and shadow-only. Original findings stay
            # persisted even if the secondary episode aggregation is unavailable.
            try:
                from backend.app.snapshot_shadow_correlation import snapshot_shadow_correlation_store

                references = snapshot_shadow_correlation_store.correlate_findings(
                    inserted, connection_factory=get_connection
                )
                by_finding = {item["finding_id"]: item for item in references}
                for finding in inserted:
                    reference = by_finding.get(finding["id"])
                    if reference:
                        finding.update({
                            "episode_id": reference["episode_id"],
                            "episode_occurrence_count": reference["occurrence_count"],
                            "episode_suppressed_count": reference["suppressed_count"],
                        })
            except Exception:
                import logging
                logging.getLogger("traceguard.snapshot_shadow.correlation").exception(
                    "Could not aggregate Task 79 findings into episodes; findings remain available."
                )
        return inserted

    def get_stats(self) -> dict[str, Any]:
        initialize_snapshot_monitor_storage()
        with closing(get_connection()) as connection:
            total = int(connection.execute(f"SELECT COUNT(*) FROM {TABLE_NAME}").fetchone()[0])
            by_status = {
                row[0]: int(row[1])
                for row in connection.execute(
                    f"SELECT status, COUNT(*) FROM {TABLE_NAME} GROUP BY status"
                ).fetchall()
            }
            by_severity = {
                row[0]: int(row[1])
                for row in connection.execute(
                    f"SELECT severity, COUNT(*) FROM {TABLE_NAME} GROUP BY severity"
                ).fetchall()
            }
            by_type = [
                {"alert_type": row[0], "count": int(row[1])}
                for row in connection.execute(
                    f"SELECT alert_type, COUNT(*) FROM {TABLE_NAME} "
                    "WHERE status != 'resolved' GROUP BY alert_type ORDER BY COUNT(*) DESC"
                ).fetchall()
            ]
        return {
            "total_findings": total,
            "open": by_status.get("open", 0),
            "acknowledged": by_status.get("acknowledged", 0),
            "resolved": by_status.get("resolved", 0),
            "by_severity": {s: by_severity.get(s, 0) for s in sorted(KNOWN_SEVERITIES)},
            "active_by_type": by_type,
            "retention_limit": MAX_RECORDS,
            "production_alerts_modified": False,
        }

    def list_findings(
        self, *, limit: int = 50, offset: int = 0,
        status: str = "all", severity: str = "all", alert_type: str = "all",
    ) -> dict[str, Any]:
        initialize_snapshot_monitor_storage()
        clauses: list[str] = []
        params: list[Any] = []
        if status != "all":
            clauses.append("status = ?")
            params.append(status)
        if severity != "all":
            clauses.append("severity = ?")
            params.append(severity)
        if alert_type != "all":
            clauses.append("alert_type = ?")
            params.append(alert_type)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with closing(get_connection()) as connection:
            total = int(connection.execute(
                f"SELECT COUNT(*) FROM {TABLE_NAME}{where}", params
            ).fetchone()[0])
            rows = connection.execute(
                f"SELECT id, dedupe_key, snapshot_id, snapshot_result_id, created_at, updated_at, "
                f"alert_type, severity, service_name, scenario, confidence, message, status, details "
                f"FROM {TABLE_NAME}{where} ORDER BY id DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
        results = []
        for row in rows:
            results.append({
                "id": int(row[0]), "snapshot_id": row[2], "snapshot_result_id": row[3],
                "created_at": row[4], "updated_at": row[5], "alert_type": row[6],
                "severity": row[7], "service_name": row[8], "scenario": row[9],
                "confidence": row[10], "message": row[11], "status": row[12],
                "details": json.loads(row[13]),
            })
        return {"count": len(results), "total": total, "limit": limit, "offset": offset, "results": results}

    def transition(self, alert_id: int, target_status: str) -> dict[str, Any] | None:
        if target_status not in {"acknowledged", "resolved"}:
            raise ValueError("target_status must be acknowledged or resolved")
        initialize_snapshot_monitor_storage()
        now = _utc_now()
        with closing(get_connection()) as connection:
            with connection:
                row = connection.execute(
                    f"SELECT status FROM {TABLE_NAME} WHERE id = ?", (alert_id,)
                ).fetchone()
                if row is None:
                    return None
                current = row[0]
                if current == "resolved":
                    if target_status == "resolved":
                        pass
                    else:
                        raise ValueError("resolved findings cannot be acknowledged")
                elif current == "acknowledged" and target_status == "acknowledged":
                    pass
                else:
                    connection.execute(
                        f"UPDATE {TABLE_NAME} SET status = ?, updated_at = ? WHERE id = ?",
                        (target_status, now, alert_id),
                    )
        return self.get_finding(alert_id)

    def get_finding(self, alert_id: int) -> dict[str, Any] | None:
        # Direct lookup avoids exposing dedupe keys from public API.
        with closing(get_connection()) as connection:
            row = connection.execute(
                f"SELECT id, snapshot_id, snapshot_result_id, created_at, updated_at, alert_type, "
                f"severity, service_name, scenario, confidence, message, status, details "
                f"FROM {TABLE_NAME} WHERE id = ?", (alert_id,)
            ).fetchone()
        if row is None:
            return None
        return {
            "id": int(row[0]), "snapshot_id": row[1], "snapshot_result_id": row[2],
            "created_at": row[3], "updated_at": row[4], "alert_type": row[5],
            "severity": row[6], "service_name": row[7], "scenario": row[8],
            "confidence": row[9], "message": row[10], "status": row[11],
            "details": json.loads(row[12]),
        }


snapshot_shadow_monitor_store = SnapshotShadowMonitorStore()


def record_snapshot_findings_safely(
    snapshot_result: Mapping[str, Any], *, snapshot_result_id: int | None = None
) -> None:
    """Best-effort monitoring; monitor failure must never break shadow inference."""
    try:
        snapshot_shadow_monitor_store.record_findings(
            snapshot_result, snapshot_result_id=snapshot_result_id
        )
    except Exception:
        import logging
        logging.getLogger("traceguard.snapshot_shadow.monitor").exception(
            "Could not persist Task 79 shadow findings; inference result remains available."
        )
