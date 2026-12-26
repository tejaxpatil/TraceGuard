"""Task 81: correlate repeated Task 79 shadow findings into low-noise episodes.

Episodes are a shadow-only aggregation layer. Original findings remain immutable
and queryable; these records never touch production alerts or incidents.
"""
from __future__ import annotations

import hashlib
import json
import os
from contextlib import closing
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from backend.app.database import get_connection

EPISODE_TABLE = "cross_service_shadow_monitor_episodes"
MEMBERSHIP_TABLE = "cross_service_shadow_monitor_episode_findings"
SEVERITY_RANK = {"info": 1, "warning": 2, "critical": 3}
VALID_STATUSES = {"open", "acknowledged", "resolved"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_correlation_window_seconds() -> int:
    try:
        value = int(os.getenv("TRACEGUARD_SHADOW_CORRELATION_WINDOW_SECONDS", "300"))
    except (TypeError, ValueError):
        value = 300
    return min(max(value, 60), 3600)


def _parse_timestamp(value: Any) -> datetime:
    if isinstance(value, datetime):
        result = value
    else:
        text = str(value or "").strip()
        if not text:
            result = datetime.now(timezone.utc)
        else:
            result = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if result.tzinfo is None:
        result = result.replace(tzinfo=timezone.utc)
    return result.astimezone(timezone.utc)


def _correlation_identity(finding: Mapping[str, Any]) -> tuple[str, str, str, str | None, str | None]:
    """Return family/scope/title and optional service/scenario identity.

    Different monitor rules describing the same service prediction (non-normal
    prediction and low confidence) share an episode. Pipeline and coverage
    findings have their own stable scopes.
    """
    alert_type = str(finding.get("alert_type") or "unknown")
    service = str(finding.get("service_name") or "") or None
    scenario = str(finding.get("scenario") or "") or None
    details = finding.get("details") or {}

    if alert_type in {"non_normal_shadow_prediction", "low_confidence_prediction"}:
        family = "service_prediction"
        scope = "|".join((service or "unknown-service", scenario or "unknown-scenario"))
        title = f"{(scenario or 'Unknown').replace('_', ' ')} prediction — {service or 'unknown service'}"
        return family, scope, title, service, scenario

    if alert_type == "peer_service_missing":
        family = "peer_coverage"
        missing = sorted(str(item) for item in (details.get("missing_services") or []))
        scope = "|".join(missing) or "unknown-peer-set"
        title = "Missing peer services — " + (", ".join(missing) if missing else "unknown")
        return family, scope, title, None, None

    if alert_type == "slow_snapshot_inference":
        return "pipeline_latency", "snapshot-shadow-pipeline", "Slow shadow snapshot inference", None, None

    # Rejections, inference failures and empty/unknown outputs are correlated by
    # failure class; they are not merged with prediction findings.
    family = "pipeline_reliability"
    scope = alert_type
    title = alert_type.replace("_", " ").capitalize()
    return family, scope, title, service, scenario


def _key(family: str, scope: str, bucket_start: int) -> str:
    raw = f"{family}|{scope}|{bucket_start}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def initialize_snapshot_shadow_correlation_storage(connection_factory=None) -> None:
    connect = connection_factory or get_connection
    with closing(connect()) as connection:
        with connection:
            connection.execute(
                f"""CREATE TABLE IF NOT EXISTS {EPISODE_TABLE} (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    correlation_key TEXT NOT NULL,
                    family TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    title TEXT NOT NULL,
                    severity TEXT NOT NULL CHECK(severity IN ('critical','warning','info')),
                    service_name TEXT,
                    scenario TEXT,
                    status TEXT NOT NULL DEFAULT 'open'
                        CHECK(status IN ('open','acknowledged','resolved')),
                    first_seen TEXT NOT NULL,
                    last_seen TEXT NOT NULL,
                    first_snapshot_id TEXT NOT NULL,
                    last_snapshot_id TEXT NOT NULL,
                    occurrence_count INTEGER NOT NULL DEFAULT 1,
                    suppressed_count INTEGER NOT NULL DEFAULT 0,
                    last_message TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    details TEXT NOT NULL
                )"""
            )
            connection.execute(
                f"""CREATE TABLE IF NOT EXISTS {MEMBERSHIP_TABLE} (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    episode_id INTEGER NOT NULL,
                    finding_id INTEGER NOT NULL UNIQUE,
                    snapshot_id TEXT NOT NULL,
                    added_at TEXT NOT NULL,
                    FOREIGN KEY(episode_id) REFERENCES {EPISODE_TABLE}(id) ON DELETE CASCADE
                )"""
            )
            connection.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{EPISODE_TABLE}_status_last_seen "
                f"ON {EPISODE_TABLE}(status, last_seen DESC)"
            )
            connection.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{EPISODE_TABLE}_correlation_key "
                f"ON {EPISODE_TABLE}(correlation_key, id DESC)"
            )
            connection.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{MEMBERSHIP_TABLE}_episode "
                f"ON {MEMBERSHIP_TABLE}(episode_id, id DESC)"
            )


def _episode_dict(row: Sequence[Any]) -> dict[str, Any]:
    return {
        "id": int(row[0]),
        "correlation_key": row[1],
        "family": row[2],
        "scope": row[3],
        "title": row[4],
        "severity": row[5],
        "service_name": row[6],
        "scenario": row[7],
        "status": row[8],
        "first_seen": row[9],
        "last_seen": row[10],
        "first_snapshot_id": row[11],
        "last_snapshot_id": row[12],
        "occurrence_count": int(row[13]),
        "suppressed_count": int(row[14]),
        "last_message": row[15],
        "created_at": row[16],
        "updated_at": row[17],
        "details": json.loads(row[18] or "{}"),
    }


class SnapshotShadowCorrelationStore:
    def correlate_findings(
        self, findings: Sequence[Mapping[str, Any]], *, connection_factory=None
    ) -> list[dict[str, Any]]:
        """Attach newly persisted findings to 5-minute (configurable) episodes.

        BEGIN IMMEDIATE serializes episode upserts across API workers. A resolved
        episode is never reopened; a later finding starts a new episode sequence.
        """
        if not findings:
            return []
        connect = connection_factory or get_connection
        initialize_snapshot_shadow_correlation_storage(connect)
        window = get_correlation_window_seconds()
        now = _utc_now()
        refs: list[dict[str, Any]] = []
        with closing(connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                for finding in findings:
                    finding_id = int(finding["id"])
                    snapshot_id = str(finding.get("snapshot_id") or "unknown")
                    family, scope, title, service, scenario = _correlation_identity(finding)
                    created = _parse_timestamp(finding.get("created_at") or now)
                    epoch = int(created.timestamp())
                    bucket_start = (epoch // window) * window
                    correlation_key = _key(family, scope, bucket_start)
                    severity = str(finding.get("severity") or "info")
                    if severity not in SEVERITY_RANK:
                        severity = "info"
                    message = str(finding.get("message") or title)

                    existing = connection.execute(
                        f"""SELECT id, severity, occurrence_count, suppressed_count,
                                   first_seen, first_snapshot_id
                            FROM {EPISODE_TABLE}
                            WHERE correlation_key = ? AND status IN ('open','acknowledged')
                            ORDER BY id DESC LIMIT 1""",
                        (correlation_key,),
                    ).fetchone()
                    if existing:
                        episode_id = int(existing[0])
                        current_severity = str(existing[1])
                        merged_severity = max(
                            (current_severity, severity), key=lambda item: SEVERITY_RANK[item]
                        )
                        occurrence_count = int(existing[2]) + 1
                        suppressed_count = max(occurrence_count - 1, 0)
                        connection.execute(
                            f"""UPDATE {EPISODE_TABLE}
                                SET severity = ?, last_seen = ?, last_snapshot_id = ?,
                                    occurrence_count = ?, suppressed_count = ?,
                                    last_message = ?, updated_at = ?, details = ?
                                WHERE id = ?""",
                            (
                                merged_severity, created.isoformat(), snapshot_id,
                                occurrence_count, suppressed_count, message, now,
                                json.dumps({"window_seconds": window, "latest_finding_type": finding.get("alert_type")}),
                                episode_id,
                            ),
                        )
                    else:
                        cursor = connection.execute(
                            f"""INSERT INTO {EPISODE_TABLE} (
                                correlation_key, family, scope, title, severity,
                                service_name, scenario, status, first_seen, last_seen,
                                first_snapshot_id, last_snapshot_id, occurrence_count,
                                suppressed_count, last_message, created_at, updated_at, details
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'open', ?, ?, ?, ?, 1, 0, ?, ?, ?, ?)""",
                            (
                                correlation_key, family, scope, title, severity, service, scenario,
                                created.isoformat(), created.isoformat(), snapshot_id, snapshot_id,
                                message, now, now,
                                json.dumps({"window_seconds": window, "finding_types": [finding.get("alert_type")]}),
                            ),
                        )
                        episode_id = int(cursor.lastrowid)
                        occurrence_count = 1
                        suppressed_count = 0

                    connection.execute(
                        f"""INSERT OR IGNORE INTO {MEMBERSHIP_TABLE}
                            (episode_id, finding_id, snapshot_id, added_at)
                            VALUES (?, ?, ?, ?)""",
                        (episode_id, finding_id, snapshot_id, now),
                    )
                    refs.append({
                        "finding_id": finding_id,
                        "episode_id": episode_id,
                        "correlation_key": correlation_key,
                        "occurrence_count": occurrence_count,
                        "suppressed_count": suppressed_count,
                    })
                connection.commit()
            except Exception:
                connection.rollback()
                raise
        return refs

    def get_stats(self) -> dict[str, Any]:
        initialize_snapshot_shadow_correlation_storage()
        with closing(get_connection()) as connection:
            rows = connection.execute(
                f"SELECT status, COUNT(*), COALESCE(SUM(occurrence_count),0), "
                f"COALESCE(SUM(suppressed_count),0) FROM {EPISODE_TABLE} GROUP BY status"
            ).fetchall()
            severity_rows = connection.execute(
                f"SELECT severity, COUNT(*) FROM {EPISODE_TABLE} "
                "WHERE status != 'resolved' GROUP BY severity"
            ).fetchall()
        by_status = {row[0]: int(row[1]) for row in rows}
        grouped = sum(int(row[2]) for row in rows)
        suppressed = sum(int(row[3]) for row in rows)
        total = sum(by_status.values())
        return {
            "total_episodes": total,
            "open": by_status.get("open", 0),
            "acknowledged": by_status.get("acknowledged", 0),
            "resolved": by_status.get("resolved", 0),
            "grouped_findings": grouped,
            "suppressed_findings": suppressed,
            "noise_reduction_percent": round((suppressed / grouped) * 100.0, 2) if grouped else 0.0,
            "active_by_severity": {row[0]: int(row[1]) for row in severity_rows},
            "correlation_window_seconds": get_correlation_window_seconds(),
            "mode": "shadow_only",
            "production_alerts_modified": False,
        }

    def list_episodes(
        self, *, limit: int = 50, offset: int = 0,
        status: str = "all", severity: str = "all",
    ) -> dict[str, Any]:
        initialize_snapshot_shadow_correlation_storage()
        clauses: list[str] = []
        params: list[Any] = []
        if status != "all":
            clauses.append("status = ?")
            params.append(status)
        if severity != "all":
            clauses.append("severity = ?")
            params.append(severity)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with closing(get_connection()) as connection:
            total = int(connection.execute(
                f"SELECT COUNT(*) FROM {EPISODE_TABLE}{where}", params
            ).fetchone()[0])
            rows = connection.execute(
                f"SELECT id, correlation_key, family, scope, title, severity, service_name, scenario, "
                f"status, first_seen, last_seen, first_snapshot_id, last_snapshot_id, occurrence_count, "
                f"suppressed_count, last_message, created_at, updated_at, details "
                f"FROM {EPISODE_TABLE}{where} ORDER BY last_seen DESC, id DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
            results = [_episode_dict(row) for row in rows]
            for item in results:
                item["distinct_snapshots"] = int(connection.execute(
                    f"SELECT COUNT(DISTINCT snapshot_id) FROM {MEMBERSHIP_TABLE} WHERE episode_id = ?",
                    (item["id"],),
                ).fetchone()[0])
        return {"count": len(results), "total": total, "limit": limit, "offset": offset, "results": results}

    def get_episode(self, episode_id: int) -> dict[str, Any] | None:
        initialize_snapshot_shadow_correlation_storage()
        with closing(get_connection()) as connection:
            row = connection.execute(
                f"SELECT id, correlation_key, family, scope, title, severity, service_name, scenario, "
                f"status, first_seen, last_seen, first_snapshot_id, last_snapshot_id, occurrence_count, "
                f"suppressed_count, last_message, created_at, updated_at, details "
                f"FROM {EPISODE_TABLE} WHERE id = ?", (episode_id,),
            ).fetchone()
            if row is None:
                return None
            episode = _episode_dict(row)
            members = connection.execute(
                f"""SELECT f.id, f.snapshot_id, f.alert_type, f.severity, f.service_name,
                          f.scenario, f.confidence, f.message, f.status, f.created_at
                   FROM {MEMBERSHIP_TABLE} m
                   JOIN cross_service_shadow_monitor_events f ON f.id = m.finding_id
                   WHERE m.episode_id = ? ORDER BY f.id DESC LIMIT 100""",
                (episode_id,),
            ).fetchall()
            episode["findings"] = [
                {
                    "id": int(item[0]), "snapshot_id": item[1], "alert_type": item[2],
                    "severity": item[3], "service_name": item[4], "scenario": item[5],
                    "confidence": item[6], "message": item[7], "status": item[8],
                    "created_at": item[9],
                }
                for item in members
            ]
            episode["distinct_snapshots"] = int(connection.execute(
                f"SELECT COUNT(DISTINCT snapshot_id) FROM {MEMBERSHIP_TABLE} WHERE episode_id = ?",
                (episode_id,),
            ).fetchone()[0])
        return episode

    def transition(self, episode_id: int, target_status: str) -> dict[str, Any] | None:
        if target_status not in {"acknowledged", "resolved"}:
            raise ValueError("target_status must be acknowledged or resolved")
        initialize_snapshot_shadow_correlation_storage()
        now = _utc_now()
        with closing(get_connection()) as connection:
            with connection:
                row = connection.execute(
                    f"SELECT status FROM {EPISODE_TABLE} WHERE id = ?", (episode_id,)
                ).fetchone()
                if row is None:
                    return None
                current = str(row[0])
                if current == "resolved" and target_status == "acknowledged":
                    raise ValueError("resolved episodes cannot be acknowledged")
                connection.execute(
                    f"UPDATE {EPISODE_TABLE} SET status = ?, updated_at = ? WHERE id = ?",
                    (target_status, now, episode_id),
                )
        return self.get_episode(episode_id)


snapshot_shadow_correlation_store = SnapshotShadowCorrelationStore()
