"""SQLite persistence for Task 72 snapshots with Task 76 idempotency.

A snapshot_id identifies one logical request. Replaying the same canonical
payload returns the original result; reusing the ID for different content is
rejected. Existing Task 72 rows are migrated with a nullable request_hash.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from typing import Any

from backend.app.database import get_connection

TABLE_NAME = "cross_service_shadow_results"
MAX_RECORDS = 5000


class SnapshotIdConflict(RuntimeError):
    """Raised when a snapshot_id is reused for a different payload."""


def initialize_snapshot_shadow_storage() -> None:
    with closing(get_connection()) as connection:
        with connection:
            connection.execute(
                f"""CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    snapshot_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    service_count INTEGER NOT NULL DEFAULT 0,
                    duration_ms REAL,
                    payload TEXT NOT NULL,
                    request_hash TEXT
                )"""
            )
            columns = {
                row[1] for row in connection.execute(f"PRAGMA table_info({TABLE_NAME})")
            }
            if "request_hash" not in columns:
                connection.execute(
                    f"ALTER TABLE {TABLE_NAME} ADD COLUMN request_hash TEXT"
                )
            duplicates = connection.execute(
                f"SELECT snapshot_id, COUNT(*) AS n FROM {TABLE_NAME} "
                "GROUP BY snapshot_id HAVING COUNT(*) > 1 LIMIT 1"
            ).fetchone()
            if duplicates:
                raise RuntimeError(
                    "Cannot enable snapshot idempotency: duplicate legacy snapshot_id "
                    f"{duplicates[0]!r} already exists. Archive/resolve duplicate rows first."
                )
            connection.execute(
                f"CREATE UNIQUE INDEX IF NOT EXISTS uq_{TABLE_NAME}_snapshot_id "
                f"ON {TABLE_NAME}(snapshot_id)"
            )
            connection.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{TABLE_NAME}_created "
                f"ON {TABLE_NAME}(created_at DESC)"
            )
            connection.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{TABLE_NAME}_status "
                f"ON {TABLE_NAME}(status, created_at DESC)"
            )


class SnapshotShadowStore:
    def get_existing(self, snapshot_id: str) -> dict[str, Any] | None:
        with closing(get_connection()) as connection:
            row = connection.execute(
                f"SELECT id, created_at, payload, request_hash FROM {TABLE_NAME} "
                "WHERE snapshot_id = ?",
                (snapshot_id,),
            ).fetchone()
        if row is None:
            return None
        result = json.loads(row[2])
        result["id"] = int(row[0])
        result["created_at"] = row[1]
        return {"request_hash": row[3], "result": result}

    def add_result(self, result: dict[str, Any]) -> dict[str, Any]:
        payload = dict(result)
        request_hash = payload.pop("_request_hash", None)
        created_at = datetime.now(timezone.utc).isoformat()
        payload["created_at"] = created_at
        snapshot_id = str(payload.get("snapshot_id") or "unknown")
        status = str(payload.get("status") or "error")
        service_count = int(payload.get("service_count") or 0)
        duration_ms = payload.get("duration_ms")

        with closing(get_connection()) as connection:
            try:
                with connection:
                    existing = connection.execute(
                        f"SELECT id, created_at, payload, request_hash FROM {TABLE_NAME} "
                        "WHERE snapshot_id = ?",
                        (snapshot_id,),
                    ).fetchone()
                    if existing:
                        if request_hash and existing[3] == request_hash:
                            return {
                                "id": int(existing[0]),
                                "created_at": existing[1],
                                "duplicate": True,
                            }
                        raise SnapshotIdConflict(
                            f"snapshot_id {snapshot_id!r} is already associated with another payload "
                            "or a legacy record without a request fingerprint."
                        )
                    cursor = connection.execute(
                        f"""INSERT INTO {TABLE_NAME}
                        (snapshot_id, created_at, status, service_count, duration_ms, payload, request_hash)
                        VALUES (?, ?, ?, ?, ?, ?, ?)""",
                        (
                            snapshot_id,
                            created_at,
                            status,
                            service_count,
                            float(duration_ms) if duration_ms is not None else None,
                            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                            request_hash,
                        ),
                    )
                    result_id = int(cursor.lastrowid)
                    if result_id % 100 == 0:
                        connection.execute(
                            f"DELETE FROM {TABLE_NAME} WHERE id NOT IN "
                            f"(SELECT id FROM {TABLE_NAME} ORDER BY id DESC LIMIT ?)",
                            (MAX_RECORDS,),
                        )
            except sqlite3.IntegrityError:
                # A concurrent request may have inserted the same key after our
                # first lookup. Resolve it by fingerprint rather than duplicating.
                existing = self.get_existing(snapshot_id)
                if existing and request_hash and existing["request_hash"] == request_hash:
                    return {
                        "id": existing["result"]["id"],
                        "created_at": existing["result"]["created_at"],
                        "duplicate": True,
                    }
                raise SnapshotIdConflict(
                    f"snapshot_id {snapshot_id!r} is already associated with another payload."
                )
        return {"id": result_id, "created_at": created_at, "duplicate": False}

    def list_results(
        self, *, limit: int = 50, offset: int = 0, status: str = "all"
    ) -> dict[str, Any]:
        clauses: list[str] = []
        params: list[Any] = []
        if status != "all":
            clauses.append("status = ?")
            params.append(status)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with closing(get_connection()) as connection:
            total = int(connection.execute(
                f"SELECT COUNT(*) FROM {TABLE_NAME}{where}", params
            ).fetchone()[0])
            rows = connection.execute(
                f"SELECT id, created_at, payload FROM {TABLE_NAME}{where} "
                "ORDER BY id DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
        results = []
        for row_id, created_at, raw_payload in rows:
            item = json.loads(raw_payload)
            item["id"] = int(row_id)
            item["created_at"] = created_at
            results.append(item)
        return {"count": len(results), "total": total, "limit": limit,
                "offset": offset, "results": results}

    def get_stats(self) -> dict[str, Any]:
        with closing(get_connection()) as connection:
            row = connection.execute(
                f"""SELECT COUNT(*),
                    SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END),
                    SUM(CASE WHEN status = 'rejected' THEN 1 ELSE 0 END),
                    SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END),
                    AVG(duration_ms),
                    MAX(CASE WHEN status = 'success' THEN created_at END)
                    FROM {TABLE_NAME}"""
            ).fetchone()
        return {
            "total_snapshots": int(row[0] or 0),
            "successful": int(row[1] or 0),
            "rejected": int(row[2] or 0),
            "failed": int(row[3] or 0),
            "average_duration_ms": round(float(row[4]), 4) if row[4] is not None else None,
            "last_success_at": row[5],
            "retention_limit": MAX_RECORDS,
        }


snapshot_shadow_store = SnapshotShadowStore()
