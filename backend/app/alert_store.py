from __future__ import annotations

import math
import json
from datetime import datetime, timedelta, timezone
from threading import Lock
from contextlib import closing

from backend.app.database import get_connection, initialize_database


METRIC_LABELS = {
    "cpu_percent": "CPU utilization (%)",
    "memory_percent": "Memory utilization (%)",
    "latency_ms": "Latency (ms)",
    "error_rate_percent": "Error rate (%)",
    "request_rate": "Request rate (requests/sec)",
    "anomaly_score": "Isolation Forest anomaly score",
    "classification_confidence_percent": "Classification confidence (%)",
}

ALLOWED_OPERATORS = {">", ">=", "<", "<="}
ALLOWED_SERVICES = {
    "auth-service",
    "payment-service",
    "database-service",
    "order-service",
}
ALLOWED_SCENARIOS = {
    "normal",
    "database_saturation",
    "database_failure",
    "payment_latency",
    "auth_cpu_spike",
    "network_degradation",
}


class AlertStore:
    def __init__(self, max_events: int = 10_000):
        self.max_events = max_events
        self._lock = Lock()
        initialize_database()
        self._ensure_incident_schema()

    def _ensure_incident_schema(self) -> None:
        """Apply additive SQLite migrations for incident correlation."""
        with closing(get_connection()) as connection:
            with connection:
                columns = {
                    row[1]
                    for row in connection.execute("PRAGMA table_info(alert_events)").fetchall()
                }
                if "incident_id" not in columns:
                    connection.execute(
                        "ALTER TABLE alert_events ADD COLUMN incident_id INTEGER"
                    )
                if "evidence_json" not in columns:
                    connection.execute(
                        "ALTER TABLE alert_events ADD COLUMN evidence_json TEXT"
                    )

                connection.execute("""
                    CREATE TABLE IF NOT EXISTS alert_incidents (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        fingerprint TEXT NOT NULL,
                        rule_id INTEGER,
                        rule_name TEXT NOT NULL,
                        service_name TEXT NOT NULL,
                        metric TEXT NOT NULL,
                        operator TEXT NOT NULL,
                        threshold REAL NOT NULL,
                        latest_observed_value REAL NOT NULL,
                        predicted_scenario TEXT,
                        status TEXT NOT NULL DEFAULT 'open',
                        severity TEXT NOT NULL DEFAULT 'warning',
                        event_count INTEGER NOT NULL DEFAULT 1,
                        summary TEXT NOT NULL,
                        first_seen TEXT NOT NULL,
                        last_seen TEXT NOT NULL,
                        acknowledged_at TEXT,
                        resolved_at TEXT
                    )
                """)
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_alert_incidents_status_last_seen "
                    "ON alert_incidents(status, last_seen DESC)"
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_alert_incidents_fingerprint "
                    "ON alert_incidents(fingerprint, id DESC)"
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_alert_events_incident_id "
                    "ON alert_events(incident_id)"
                )

                connection.execute("""
                    CREATE TABLE IF NOT EXISTS alert_notifications (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        event_id INTEGER NOT NULL UNIQUE,
                        incident_id INTEGER,
                        rule_id INTEGER,
                        title TEXT NOT NULL,
                        message TEXT NOT NULL,
                        severity TEXT NOT NULL DEFAULT 'warning',
                        service_name TEXT NOT NULL,
                        predicted_scenario TEXT,
                        created_at TEXT NOT NULL,
                        read_at TEXT
                    )
                """)
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_alert_notifications_created "
                    "ON alert_notifications(created_at DESC, id DESC)"
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_alert_notifications_unread "
                    "ON alert_notifications(read_at, created_at DESC)"
                )

                # Backfill existing alert history as notifications. Alerts from the
                # last 24 hours remain unread; older history is retained as read.
                recent_cutoff = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
                connection.execute(
                    """
                    INSERT OR IGNORE INTO alert_notifications (
                        event_id, incident_id, rule_id, title, message, severity,
                        service_name, predicted_scenario, created_at, read_at
                    )
                    SELECT
                        e.id,
                        e.incident_id,
                        e.rule_id,
                        UPPER(COALESCE(i.severity, 'warning')) || ' alert · ' || e.service_name,
                        e.message,
                        COALESCE(i.severity, 'warning'),
                        e.service_name,
                        e.predicted_scenario,
                        e.created_at,
                        CASE WHEN e.created_at >= ? THEN NULL ELSE e.created_at END
                    FROM alert_events e
                    LEFT JOIN alert_incidents i ON i.id = e.incident_id
                    """,
                    (recent_cutoff,),
                )

    @staticmethod
    def _incident_dict(row):
        if row is None:
            return None
        keys = (
            "id", "rule_id", "rule_name", "service_name", "metric", "operator",
            "threshold", "latest_observed_value", "predicted_scenario", "status",
            "severity", "event_count", "summary", "first_seen", "last_seen",
            "acknowledged_at", "resolved_at",
        )
        return dict(zip(keys, row))

    def _correlate_event(
        self,
        connection,
        *,
        rule_id: int,
        rule_name: str,
        service_name: str,
        metric: str,
        operator: str,
        threshold: float,
        observed_value: float,
        predicted_scenario: str | None,
        message: str,
        now: str,
    ) -> int:
        """Attach a firing event to a matching active incident within 15 minutes."""
        fingerprint = f"{rule_id}:{service_name}:{metric}"
        cutoff = (datetime.fromisoformat(now) - timedelta(minutes=15)).isoformat()
        existing = connection.execute(
            """
            SELECT id, event_count
            FROM alert_incidents
            WHERE fingerprint = ?
              AND status IN ('open', 'acknowledged')
              AND last_seen >= ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (fingerprint, cutoff),
        ).fetchone()

        if existing:
            incident_id, previous_count = existing
            event_count = previous_count + 1
            severity = "critical" if event_count >= 10 else "high" if event_count >= 3 else "warning"
            connection.execute(
                """
                UPDATE alert_incidents
                SET latest_observed_value = ?, predicted_scenario = ?,
                    event_count = ?, severity = ?, summary = ?, last_seen = ?
                WHERE id = ?
                """,
                (
                    observed_value, predicted_scenario, event_count,
                    severity, message, now, incident_id,
                ),
            )
            return incident_id

        cursor = connection.execute(
            """
            INSERT INTO alert_incidents (
                fingerprint, rule_id, rule_name, service_name, metric, operator,
                threshold, latest_observed_value, predicted_scenario, status,
                severity, event_count, summary, first_seen, last_seen
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', 'warning', 1, ?, ?, ?)
            """,
            (
                fingerprint, rule_id, rule_name, service_name, metric, operator,
                threshold, observed_value, predicted_scenario, message, now, now,
            ),
        )
        return int(cursor.lastrowid)

    @staticmethod
    def _rule_dict(row):
        if row is None:
            return None
        return {
            "id": row[0],
            "name": row[1],
            "metric": row[2],
            "operator": row[3],
            "threshold": row[4],
            "service_name": row[5],
            "predicted_scenario": row[6],
            "cooldown_seconds": row[7],
            "enabled": bool(row[8]),
            "created_at": row[9],
            "updated_at": row[10],
            "last_triggered_at": row[11],
        }

    def list_rules(self) -> list[dict]:
        with closing(get_connection()) as connection:
            rows = connection.execute(
                """
                SELECT id, name, metric, operator, threshold, service_name,
                       predicted_scenario, cooldown_seconds, enabled,
                       created_at, updated_at, last_triggered_at
                FROM alert_rules
                ORDER BY id DESC
                """
            ).fetchall()
        return [self._rule_dict(row) for row in rows]

    def get_rule(self, rule_id: int) -> dict | None:
        with closing(get_connection()) as connection:
            row = connection.execute(
                """
                SELECT id, name, metric, operator, threshold, service_name,
                       predicted_scenario, cooldown_seconds, enabled,
                       created_at, updated_at, last_triggered_at
                FROM alert_rules
                WHERE id = ?
                """,
                (rule_id,),
            ).fetchone()
        return self._rule_dict(row)

    def create_rule(self, payload: dict) -> dict:
        name = str(payload.get("name", "")).strip()
        metric = payload.get("metric")
        operator = payload.get("operator")
        threshold = payload.get("threshold")
        service_name = payload.get("service_name") or None
        predicted_scenario = payload.get("predicted_scenario") or None
        cooldown_seconds = payload.get("cooldown_seconds", 300)

        if not 3 <= len(name) <= 80:
            raise ValueError("Rule name must contain 3 to 80 characters")
        if metric not in METRIC_LABELS:
            raise ValueError("Unsupported alert metric")
        if operator not in ALLOWED_OPERATORS:
            raise ValueError("Unsupported comparison operator")
        try:
            threshold = float(threshold)
        except (TypeError, ValueError):
            raise ValueError("Threshold must be a valid number")
        if not math.isfinite(threshold):
            raise ValueError("Threshold must be finite")
        if service_name is not None and service_name not in ALLOWED_SERVICES:
            raise ValueError("Unsupported service name")
        if predicted_scenario is not None and predicted_scenario not in ALLOWED_SCENARIOS:
            raise ValueError("Unsupported predicted scenario")
        if isinstance(cooldown_seconds, bool) or not isinstance(cooldown_seconds, int):
            raise ValueError("Cooldown must be an integer")
        if not 0 <= cooldown_seconds <= 86_400:
            raise ValueError("Cooldown must be between 0 and 86400 seconds")

        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with closing(get_connection()) as connection:
                with connection:
                    cursor = connection.execute(
                        """
                        INSERT INTO alert_rules (
                            name, metric, operator, threshold, service_name,
                            predicted_scenario, cooldown_seconds, enabled,
                            created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                        """,
                        (
                            name,
                            metric,
                            operator,
                            threshold,
                            service_name,
                            predicted_scenario,
                            cooldown_seconds,
                            now,
                            now,
                        ),
                    )
                    rule_id = cursor.lastrowid
        return self.get_rule(rule_id)

    def update_rule(self, rule_id: int, payload: dict) -> dict | None:
        name = str(payload.get("name", "")).strip()
        metric = payload.get("metric")
        operator = payload.get("operator")
        threshold = payload.get("threshold")
        service_name = payload.get("service_name") or None
        predicted_scenario = payload.get("predicted_scenario") or None
        cooldown_seconds = payload.get("cooldown_seconds", 300)

        if not 3 <= len(name) <= 80:
            raise ValueError("Rule name must contain 3 to 80 characters")
        if metric not in METRIC_LABELS:
            raise ValueError("Unsupported alert metric")
        if operator not in ALLOWED_OPERATORS:
            raise ValueError("Unsupported comparison operator")
        try:
            threshold = float(threshold)
        except (TypeError, ValueError):
            raise ValueError("Threshold must be a valid number")
        if not math.isfinite(threshold):
            raise ValueError("Threshold must be finite")
        if service_name is not None and service_name not in ALLOWED_SERVICES:
            raise ValueError("Unsupported service name")
        if predicted_scenario is not None and predicted_scenario not in ALLOWED_SCENARIOS:
            raise ValueError("Unsupported predicted scenario")
        if isinstance(cooldown_seconds, bool) or not isinstance(cooldown_seconds, int):
            raise ValueError("Cooldown must be an integer")
        if not 0 <= cooldown_seconds <= 86_400:
            raise ValueError("Cooldown must be between 0 and 86400 seconds")

        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with closing(get_connection()) as connection:
                with connection:
                    cursor = connection.execute(
                        """
                        UPDATE alert_rules
                        SET name = ?, metric = ?, operator = ?, threshold = ?,
                            service_name = ?, predicted_scenario = ?,
                            cooldown_seconds = ?, updated_at = ?,
                            last_triggered_at = NULL
                        WHERE id = ?
                        """,
                        (
                            name,
                            metric,
                            operator,
                            threshold,
                            service_name,
                            predicted_scenario,
                            cooldown_seconds,
                            now,
                            rule_id,
                        ),
                    )
                    if cursor.rowcount == 0:
                        return None
        return self.get_rule(rule_id)

    def set_enabled(self, rule_id: int, enabled: bool) -> dict | None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with closing(get_connection()) as connection:
                with connection:
                    cursor = connection.execute(
                        "UPDATE alert_rules SET enabled = ?, updated_at = ? WHERE id = ?",
                        (int(enabled), now, rule_id),
                    )
                    if cursor.rowcount == 0:
                        return None
        return self.get_rule(rule_id)

    def delete_rule(self, rule_id: int) -> bool:
        # Existing alert events are intentionally retained as history.
        with self._lock:
            with closing(get_connection()) as connection:
                with connection:
                    cursor = connection.execute(
                        "DELETE FROM alert_rules WHERE id = ?",
                        (rule_id,),
                    )
        return cursor.rowcount > 0

    def evaluate(self, telemetry: dict, intelligence: dict) -> list[dict]:
        service_name = str(
            telemetry.get("service_name") or intelligence.get("service_name") or "unknown"
        )
        predicted_scenario = intelligence.get("predicted_scenario")

        raw_confidence = intelligence.get("classification_confidence")
        metric_values = {
            "cpu_percent": telemetry.get("cpu_percent"),
            "memory_percent": telemetry.get("memory_percent"),
            "latency_ms": telemetry.get("latency_ms"),
            "error_rate_percent": (
                float(telemetry["error_rate"]) * 100
                if telemetry.get("error_rate") is not None else None
            ),
            "request_rate": telemetry.get("request_rate"),
            "anomaly_score": intelligence.get("anomaly_score"),
            "classification_confidence_percent": (
                float(raw_confidence) * 100 if raw_confidence is not None else None
            ),
        }
        comparators = {
            ">": lambda value, limit: value > limit,
            ">=": lambda value, limit: value >= limit,
            "<": lambda value, limit: value < limit,
            "<=": lambda value, limit: value <= limit,
        }

        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        created_events = []

        # BEGIN IMMEDIATE serializes cooldown checks across API worker processes.
        with self._lock:
            with closing(get_connection()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                try:
                    rules = connection.execute(
                        """
                        SELECT id, name, metric, operator, threshold, service_name,
                               predicted_scenario, cooldown_seconds, last_triggered_at
                        FROM alert_rules
                        WHERE enabled = 1
                        ORDER BY id
                        """
                    ).fetchall()

                    for rule in rules:
                        (
                            rule_id, rule_name, metric, operator, threshold,
                            rule_service, rule_scenario, cooldown_seconds,
                            last_triggered_at,
                        ) = rule

                        if rule_service and rule_service != service_name:
                            continue
                        if rule_scenario and rule_scenario != predicted_scenario:
                            continue
                        if metric not in metric_values or metric_values[metric] is None:
                            continue

                        try:
                            observed_value = float(metric_values[metric])
                            threshold_value = float(threshold)
                        except (TypeError, ValueError):
                            continue

                        if not math.isfinite(observed_value):
                            continue
                        if not comparators[operator](observed_value, threshold_value):
                            continue

                        if last_triggered_at and cooldown_seconds > 0:
                            last_dt = datetime.fromisoformat(
                                last_triggered_at.replace("Z", "+00:00")
                            )
                            if last_dt.tzinfo is None:
                                last_dt = last_dt.replace(tzinfo=timezone.utc)
                            if now_dt - last_dt < timedelta(seconds=cooldown_seconds):
                                continue

                        metric_label = METRIC_LABELS[metric]
                        message = (
                            f"{metric_label}: {observed_value:g} {operator} "
                            f"{threshold_value:g}"
                        )
                        cursor = connection.execute(
                            """
                            INSERT INTO alert_events (
                                rule_id, rule_name, service_name, metric,
                                observed_value, operator, threshold,
                                predicted_scenario, message, created_at, incident_id,
                                evidence_json
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                rule_id,
                                rule_name,
                                service_name,
                                metric,
                                observed_value,
                                operator,
                                threshold_value,
                                predicted_scenario,
                                message,
                                now,
                                None,
                                json.dumps(
                                    {"telemetry": telemetry, "intelligence": intelligence},
                                    ensure_ascii=False,
                                    default=str,
                                    allow_nan=False,
                                ),
                            ),
                        )
                        incident_id = self._correlate_event(
                            connection,
                            rule_id=rule_id,
                            rule_name=rule_name,
                            service_name=service_name,
                            metric=metric,
                            operator=operator,
                            threshold=threshold_value,
                            observed_value=observed_value,
                            predicted_scenario=predicted_scenario,
                            message=message,
                            now=now,
                        )
                        connection.execute(
                            "UPDATE alert_events SET incident_id = ? WHERE id = ?",
                            (incident_id, cursor.lastrowid),
                        )
                        incident_row = connection.execute(
                            "SELECT severity FROM alert_incidents WHERE id = ?",
                            (incident_id,),
                        ).fetchone()
                        incident_severity = incident_row[0] if incident_row else "warning"
                        connection.execute(
                            """
                            INSERT INTO alert_notifications (
                                event_id, incident_id, rule_id, title, message, severity,
                                service_name, predicted_scenario, created_at, read_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                            """,
                            (
                                cursor.lastrowid,
                                incident_id,
                                rule_id,
                                f"{incident_severity.upper()} alert · {service_name}",
                                message,
                                incident_severity,
                                service_name,
                                predicted_scenario,
                                now,
                            ),
                        )
                        connection.execute(
                            """
                            UPDATE alert_rules
                            SET last_triggered_at = ?, updated_at = ?
                            WHERE id = ?
                            """,
                            (now, now, rule_id),
                        )
                        created_events.append({
                            "id": cursor.lastrowid,
                            "incident_id": incident_id,
                            "rule_id": rule_id,
                            "rule_name": rule_name,
                            "service_name": service_name,
                            "metric": metric,
                            "observed_value": observed_value,
                            "operator": operator,
                            "threshold": threshold_value,
                            "predicted_scenario": predicted_scenario,
                            "message": message,
                            "created_at": now,
                        })

                    connection.execute(
                        """
                        DELETE FROM alert_events
                        WHERE id NOT IN (
                            SELECT id FROM alert_events
                            ORDER BY id DESC
                            LIMIT ?
                        )
                        """,
                        (self.max_events,),
                    )
                    connection.commit()
                except Exception:
                    connection.rollback()
                    raise

        return created_events

    def list_incidents(
        self,
        limit: int = 50,
        offset: int = 0,
        status: str | None = None,
        service_name: str | None = None,
    ) -> dict:
        clauses = []
        params: list[object] = []
        if status and status != "all":
            clauses.append("status = ?")
            params.append(status)
        if service_name:
            clauses.append("service_name = ?")
            params.append(service_name)
        where_clause = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        columns = """
            id, rule_id, rule_name, service_name, metric, operator, threshold,
            latest_observed_value, predicted_scenario, status, severity,
            event_count, summary, first_seen, last_seen, acknowledged_at, resolved_at
        """
        with closing(get_connection()) as connection:
            total = connection.execute(
                f"SELECT COUNT(*) FROM alert_incidents {where_clause}", params
            ).fetchone()[0]
            rows = connection.execute(
                f"SELECT {columns} FROM alert_incidents {where_clause} "
                "ORDER BY CASE status WHEN 'open' THEN 0 WHEN 'acknowledged' THEN 1 ELSE 2 END, "
                "last_seen DESC LIMIT ? OFFSET ?",
                (*params, limit, offset),
            ).fetchall()

        return {
            "count": len(rows),
            "total": total,
            "limit": limit,
            "offset": offset,
            "incidents": [self._incident_dict(row) for row in rows],
        }

    def set_incident_status(self, incident_id: int, status: str) -> dict | None:
        if status not in {"open", "acknowledged", "resolved"}:
            raise ValueError("Status must be open, acknowledged, or resolved")
        now = datetime.now(timezone.utc).isoformat()
        with closing(get_connection()) as connection:
            with connection:
                cursor = connection.execute(
                    """
                    UPDATE alert_incidents
                    SET status = ?,
                        acknowledged_at = CASE
                            WHEN ? = 'acknowledged' THEN COALESCE(acknowledged_at, ?)
                            WHEN ? = 'open' THEN NULL
                            ELSE acknowledged_at
                        END,
                        resolved_at = CASE
                            WHEN ? = 'resolved' THEN ?
                            WHEN ? = 'open' THEN NULL
                            ELSE resolved_at
                        END
                    WHERE id = ?
                    """,
                    (status, status, now, status, status, now, status, incident_id),
                )
                if cursor.rowcount == 0:
                    return None
                row = connection.execute(
                    """SELECT id, rule_id, rule_name, service_name, metric, operator,
                              threshold, latest_observed_value, predicted_scenario, status,
                              severity, event_count, summary, first_seen, last_seen,
                              acknowledged_at, resolved_at
                       FROM alert_incidents WHERE id = ?""",
                    (incident_id,),
                ).fetchone()
        return self._incident_dict(row)

    def get_incident_detail(self, incident_id: int) -> dict | None:
        """Return one incident, its alert timeline, and captured trigger evidence."""
        with closing(get_connection()) as connection:
            incident_row = connection.execute(
                """
                SELECT id, rule_id, rule_name, service_name, metric, operator,
                       threshold, latest_observed_value, predicted_scenario, status,
                       severity, event_count, summary, first_seen, last_seen,
                       acknowledged_at, resolved_at
                FROM alert_incidents
                WHERE id = ?
                """,
                (incident_id,),
            ).fetchone()
            if incident_row is None:
                return None

            event_rows = connection.execute(
                """
                SELECT id, incident_id, rule_id, rule_name, service_name, metric,
                       observed_value, operator, threshold, predicted_scenario,
                       message, created_at, evidence_json
                FROM alert_events
                WHERE incident_id = ?
                ORDER BY created_at DESC, id DESC
                LIMIT 500
                """,
                (incident_id,),
            ).fetchall()

        event_keys = (
            "id", "incident_id", "rule_id", "rule_name", "service_name", "metric",
            "observed_value", "operator", "threshold", "predicted_scenario",
            "message", "created_at",
        )
        events = []
        evidence_available_count = 0
        for row in event_rows:
            event = dict(zip(event_keys, row[:12]))
            evidence = None
            if row[12]:
                try:
                    parsed = json.loads(row[12])
                    if isinstance(parsed, dict):
                        evidence = {
                            "telemetry": parsed.get("telemetry"),
                            "intelligence": parsed.get("intelligence"),
                        }
                        evidence_available_count += 1
                except (TypeError, ValueError, json.JSONDecodeError):
                    evidence = None
            event["evidence"] = evidence
            events.append(event)

        return {
            "incident": self._incident_dict(incident_row),
            "events": events,
            "total_events": len(events),
            "evidence_available_count": evidence_available_count,
        }

    @staticmethod
    def _notification_dict(row):
        if row is None:
            return None
        keys = (
            "id", "event_id", "incident_id", "rule_id", "title", "message",
            "severity", "service_name", "predicted_scenario", "created_at", "read_at",
        )
        return dict(zip(keys, row))

    def get_unread_notification_count(self) -> int:
        with closing(get_connection()) as connection:
            return int(connection.execute(
                "SELECT COUNT(*) FROM alert_notifications WHERE read_at IS NULL"
            ).fetchone()[0])

    def list_notifications(
        self,
        limit: int = 20,
        offset: int = 0,
        unread_only: bool = False,
    ) -> dict:
        where_clause = "WHERE read_at IS NULL" if unread_only else ""
        with closing(get_connection()) as connection:
            total = int(connection.execute(
                f"SELECT COUNT(*) FROM alert_notifications {where_clause}"
            ).fetchone()[0])
            unread_count = int(connection.execute(
                "SELECT COUNT(*) FROM alert_notifications WHERE read_at IS NULL"
            ).fetchone()[0])
            rows = connection.execute(
                f"""
                SELECT id, event_id, incident_id, rule_id, title, message, severity,
                       service_name, predicted_scenario, created_at, read_at
                FROM alert_notifications
                {where_clause}
                ORDER BY id DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        return {
            "count": len(rows),
            "total": total,
            "unread_count": unread_count,
            "limit": limit,
            "offset": offset,
            "notifications": [self._notification_dict(row) for row in rows],
        }

    def mark_notification_read(self, notification_id: int) -> dict | None:
        now = datetime.now(timezone.utc).isoformat()
        with closing(get_connection()) as connection:
            with connection:
                connection.execute(
                    "UPDATE alert_notifications SET read_at = COALESCE(read_at, ?) WHERE id = ?",
                    (now, notification_id),
                )
                row = connection.execute(
                    """
                    SELECT id, event_id, incident_id, rule_id, title, message, severity,
                           service_name, predicted_scenario, created_at, read_at
                    FROM alert_notifications WHERE id = ?
                    """,
                    (notification_id,),
                ).fetchone()
        return self._notification_dict(row)

    def mark_all_notifications_read(self) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with closing(get_connection()) as connection:
            with connection:
                cursor = connection.execute(
                    "UPDATE alert_notifications SET read_at = ? WHERE read_at IS NULL",
                    (now,),
                )
        return int(cursor.rowcount)

    def list_events(
        self,
        limit: int = 50,
        offset: int = 0,
        service_name: str | None = None,
    ) -> dict:
        where_clause = "WHERE service_name = ?" if service_name else ""
        params = (service_name,) if service_name else ()

        with closing(get_connection()) as connection:
            total = connection.execute(
                f"SELECT COUNT(*) FROM alert_events {where_clause}",
                params,
            ).fetchone()[0]
            rows = connection.execute(
                f"""
                SELECT id, incident_id, rule_id, rule_name, service_name, metric,
                       observed_value, operator, threshold, predicted_scenario,
                       message, created_at
                FROM alert_events
                {where_clause}
                ORDER BY id DESC
                LIMIT ? OFFSET ?
                """,
                (*params, limit, offset),
            ).fetchall()

        keys = (
            "id", "incident_id", "rule_id", "rule_name", "service_name", "metric",
            "observed_value", "operator", "threshold", "predicted_scenario",
            "message", "created_at",
        )
        return {
            "count": len(rows),
            "total": total,
            "limit": limit,
            "offset": offset,
            "events": [dict(zip(keys, row)) for row in rows],
        }


alert_store = AlertStore()
