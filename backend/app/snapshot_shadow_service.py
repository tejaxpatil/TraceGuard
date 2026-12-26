"""Bounded, isolated Task 72 cross-service shadow orchestration.

Task 76 adds idempotent snapshot IDs: a retry with the same payload returns the
previous persisted result; a changed payload using the same ID is a conflict.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from threading import Lock
from functools import lru_cache
from typing import Any, Mapping, Sequence

from ml_engine.inference.snapshot_correlator import assemble_snapshot
from backend.app.snapshot_shadow_engine import SnapshotShadowEngine
from backend.app.snapshot_shadow_metrics import SNAPSHOT_SHADOW_DURATION, SNAPSHOT_SHADOW_SNAPSHOTS
from backend.app.snapshot_shadow_store import SnapshotIdConflict, snapshot_shadow_store
from backend.app.snapshot_shadow_response import attach_persistence_metadata
from backend.app.snapshot_shadow_monitor import (
    get_monitor_config, record_snapshot_findings_safely,
)

logger = logging.getLogger("traceguard.snapshot_shadow")

# Fixed striped locks serialize duplicate snapshot IDs in this API process
# without retaining an unbounded lock object per client-supplied ID.
_SNAPSHOT_LOCKS = tuple(Lock() for _ in range(127))


def snapshot_shadow_enabled() -> bool:
    return os.getenv("TRACEGUARD_CROSS_SERVICE_SHADOW_ENABLED", "false").strip().lower() in {
        "1", "true", "yes", "on"
    }


@lru_cache(maxsize=1)
def get_snapshot_shadow_engine() -> SnapshotShadowEngine:
    return SnapshotShadowEngine()


def _request_fingerprint(events: Sequence[Mapping[str, Any]]) -> str:
    # Event order is not semantically meaningful for one correlated snapshot.
    canonical_events = sorted(
        (dict(event) for event in events),
        key=lambda event: (str(event.get("service_name", "")), str(event.get("timestamp", ""))),
    )
    canonical = json.dumps(
        canonical_events, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def get_snapshot_shadow_status() -> dict[str, Any]:
    enabled = snapshot_shadow_enabled()
    if not enabled:
        return {
            "enabled": False, "ready": False,
            "message": "Cross-service shadow inference is disabled.",
            "minimum_services": 3, "maximum_services": 4,
            "maximum_timestamp_skew_seconds": 1.25,
            "production_decisions_modified": False,
        }
    try:
        engine = get_snapshot_shadow_engine()
        return {
            "enabled": True, "ready": True,
            "classifier_artifact": engine.model_path.name,
            "minimum_services": 3, "maximum_services": 4,
            "maximum_timestamp_skew_seconds": 1.25,
            "request_event_limit": 4,
            "buffering_mode": "single-request-explicit-snapshot",
            "idempotency": "snapshot_id_and_payload_sha256",
            "monitoring": get_monitor_config(),
            "production_decisions_modified": False,
        }
    except Exception as exc:
        return {
            "enabled": True, "ready": False,
            "error": f"{type(exc).__name__}: {exc}",
            "production_decisions_modified": False,
        }


def process_snapshot_shadow(snapshot_id: str, events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Serialize same-process retries and process one idempotent snapshot."""
    lock = _SNAPSHOT_LOCKS[hash(snapshot_id) % len(_SNAPSHOT_LOCKS)]
    with lock:
        return _process_snapshot_shadow_locked(snapshot_id, events)


def _process_snapshot_shadow_locked(snapshot_id: str, events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Process one snapshot, deduplicating stable retries by snapshot_id + payload."""
    if not snapshot_shadow_enabled():
        raise RuntimeError("Cross-service shadow inference is disabled.")
    if not 1 <= len(events) <= 4:
        raise ValueError("A snapshot request must contain between 1 and 4 events.")

    request_hash = _request_fingerprint(events)
    existing = snapshot_shadow_store.get_existing(snapshot_id)
    if existing is not None:
        if existing.get("request_hash") != request_hash:
            raise SnapshotIdConflict(
                f"snapshot_id {snapshot_id!r} was already used with a different payload."
            )
        replay = dict(existing["result"])
        replay["idempotent_replay"] = True
        return replay

    started = time.perf_counter()
    correlated = []
    for event in events:
        record = dict(event)
        record["snapshot_id"] = snapshot_id
        correlated.append(record)

    assembly = assemble_snapshot(correlated, min_services=3, max_timestamp_skew_seconds=1.25)
    if not assembly.accepted:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        result = {
            "status": "rejected", "snapshot_id": snapshot_id,
            "reason": assembly.reason, "service_count": assembly.service_count,
            "missing_services": list(assembly.missing_services),
            "timestamp_span_seconds": assembly.timestamp_span_seconds,
            "duration_ms": round(elapsed_ms, 4),
            "production_decisions_modified": False,
            "_request_hash": request_hash,
        }
        persisted = snapshot_shadow_store.add_result(result)
        response = attach_persistence_metadata(result, persisted)
        record_snapshot_findings_safely(response, snapshot_result_id=persisted.get("id"))
        SNAPSHOT_SHADOW_SNAPSHOTS.labels(status="rejected").inc()
        SNAPSHOT_SHADOW_DURATION.observe(elapsed_ms / 1000.0)
        return response

    try:
        inference = get_snapshot_shadow_engine().analyze(assembly)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        result = {
            "status": "success", "snapshot_id": snapshot_id,
            "service_count": assembly.service_count,
            "missing_services": list(assembly.missing_services),
            "timestamp_span_seconds": assembly.timestamp_span_seconds,
            "duration_ms": round(elapsed_ms, 4), "inference": inference,
            "production_decisions_modified": False,
            "_request_hash": request_hash,
        }
        persisted = snapshot_shadow_store.add_result(result)
        response = attach_persistence_metadata(result, persisted)
        record_snapshot_findings_safely(response, snapshot_result_id=persisted.get("id"))
        SNAPSHOT_SHADOW_SNAPSHOTS.labels(status="success").inc()
        SNAPSHOT_SHADOW_DURATION.observe(elapsed_ms / 1000.0)
        return response
    except SnapshotIdConflict:
        raise
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        logger.exception("Task 72 shadow snapshot inference failed; production pipeline is unchanged")
        result = {
            "status": "error", "snapshot_id": snapshot_id,
            "service_count": assembly.service_count,
            "missing_services": list(assembly.missing_services),
            "duration_ms": round(elapsed_ms, 4),
            "error": f"{type(exc).__name__}: {exc}",
            "production_decisions_modified": False,
            "_request_hash": request_hash,
        }
        try:
            persisted = snapshot_shadow_store.add_result(result)
            record_snapshot_findings_safely(result, snapshot_result_id=persisted.get("id"))
        finally:
            SNAPSHOT_SHADOW_SNAPSHOTS.labels(status="error").inc()
            SNAPSHOT_SHADOW_DURATION.observe(elapsed_ms / 1000.0)
        raise RuntimeError("Cross-service shadow inference failed; see server logs.") from exc
