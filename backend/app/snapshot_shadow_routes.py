"""Task 72-81 bounded snapshot-shadow API, protected by Task 82 controls."""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from backend.app.snapshot_shadow_schemas import SnapshotShadowRequest
from backend.app.snapshot_shadow_service import (
    get_snapshot_shadow_status,
    process_snapshot_shadow,
)
from backend.app.snapshot_shadow_store import (
    SnapshotIdConflict,
    initialize_snapshot_shadow_storage,
    snapshot_shadow_store,
)
from backend.app.snapshot_shadow_monitor import (
    get_monitor_config,
    initialize_snapshot_monitor_storage,
    snapshot_shadow_monitor_store,
)
from backend.app.snapshot_shadow_correlation import (
    initialize_snapshot_shadow_correlation_storage,
    snapshot_shadow_correlation_store,
)
from backend.app.snapshot_shadow_security import (
    require_snapshot_api_access,
    snapshot_security_status,
)

router = APIRouter(
    prefix="/api/v1/shadow/snapshots",
    tags=["Cross-Service Shadow"],
    dependencies=[Depends(require_snapshot_api_access)],
)
initialize_snapshot_shadow_storage()
initialize_snapshot_monitor_storage()
initialize_snapshot_shadow_correlation_storage()


@router.get("/status")
def snapshot_shadow_status():
    result = get_snapshot_shadow_status()
    result["security"] = snapshot_security_status()
    return result


@router.get("/stats")
def snapshot_shadow_stats():
    return snapshot_shadow_store.get_stats()


@router.get("/results")
def snapshot_shadow_results(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    status: Literal["all", "success", "rejected", "error"] = "all",
):
    return snapshot_shadow_store.list_results(limit=limit, offset=offset, status=status)


@router.get("/monitor/status")
def snapshot_shadow_monitor_status():
    result = get_monitor_config()
    result["security"] = snapshot_security_status()
    return result


@router.get("/monitor/stats")
def snapshot_shadow_monitor_stats():
    return snapshot_shadow_monitor_store.get_stats()


@router.get("/monitor/alerts")
def snapshot_shadow_monitor_alerts(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    status: Literal["all", "open", "acknowledged", "resolved"] = "all",
    severity: Literal["all", "critical", "warning", "info"] = "all",
    alert_type: str = Query(default="all", min_length=1, max_length=80),
):
    return snapshot_shadow_monitor_store.list_findings(
        limit=limit, offset=offset, status=status, severity=severity, alert_type=alert_type
    )


@router.get("/monitor/episodes/stats")
def snapshot_shadow_episode_stats():
    return snapshot_shadow_correlation_store.get_stats()


@router.get("/monitor/episodes")
def snapshot_shadow_episodes(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    status: Literal["all", "open", "acknowledged", "resolved"] = "all",
    severity: Literal["all", "critical", "warning", "info"] = "all",
):
    return snapshot_shadow_correlation_store.list_episodes(
        limit=limit, offset=offset, status=status, severity=severity
    )


@router.get("/monitor/episodes/{episode_id}")
def snapshot_shadow_episode_detail(episode_id: int):
    result = snapshot_shadow_correlation_store.get_episode(episode_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Shadow episode not found.")
    return result


@router.post("/monitor/episodes/{episode_id}/acknowledge")
def acknowledge_snapshot_shadow_episode(episode_id: int):
    try:
        result = snapshot_shadow_correlation_store.transition(episode_id, "acknowledged")
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if result is None:
        raise HTTPException(status_code=404, detail="Shadow episode not found.")
    return result


@router.post("/monitor/episodes/{episode_id}/resolve")
def resolve_snapshot_shadow_episode(episode_id: int):
    try:
        result = snapshot_shadow_correlation_store.transition(episode_id, "resolved")
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if result is None:
        raise HTTPException(status_code=404, detail="Shadow episode not found.")
    return result


@router.post("/monitor/alerts/{alert_id}/acknowledge")
def acknowledge_snapshot_shadow_alert(alert_id: int):
    try:
        result = snapshot_shadow_monitor_store.transition(alert_id, "acknowledged")
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if result is None:
        raise HTTPException(status_code=404, detail="Shadow monitor finding not found.")
    return result


@router.post("/monitor/alerts/{alert_id}/resolve")
def resolve_snapshot_shadow_alert(alert_id: int):
    try:
        result = snapshot_shadow_monitor_store.transition(alert_id, "resolved")
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Shadow monitor finding not found.") from exc
    if result is None:
        raise HTTPException(status_code=404, detail="Shadow monitor finding not found.")
    return result


@router.post("", status_code=200)
def submit_snapshot_shadow(payload: SnapshotShadowRequest):
    status = get_snapshot_shadow_status()
    if not status.get("enabled"):
        raise HTTPException(status_code=503, detail="Cross-service shadow inference is disabled.")
    if not status.get("ready"):
        raise HTTPException(status_code=503, detail={"message": "Task 69 candidate is not ready.", **status})
    events = [event.model_dump(mode="json") for event in payload.events]
    try:
        result = process_snapshot_shadow(payload.snapshot_id, events)
    except SnapshotIdConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if result.get("status") == "rejected":
        raise HTTPException(status_code=422, detail=result)
    if result.get("status") == "error":
        raise HTTPException(status_code=503, detail=result)
    return result
