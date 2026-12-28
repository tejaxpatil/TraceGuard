import os
from fastapi.middleware.cors import CORSMiddleware
from backend.app.demo_read_only import DemoReadOnlyMiddleware
from fastapi import FastAPI, Query, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
from typing import Literal

from backend.app.database import check_database, get_database_stats
from backend.app.ml_routes import router as intelligence_router
from backend.app.schemas import TelemetryEvent, TelemetryBatch
from backend.app.store import telemetry_store
from backend.app.intelligence_store import intelligence_store
from backend.app.alert_store import alert_store

from backend.app.ml_dependencies import get_intelligence_engine
from backend.app.shadow_service import run_shadow_safely, get_shadow_status
from backend.app.shadow_store import initialize_shadow_storage, shadow_store
from backend.app.snapshot_shadow_routes import router as snapshot_shadow_router
from prometheus_client import make_asgi_app
from backend.app.demo_seed import seed_demo_data


from backend.app.snapshot_shadow_security import SnapshotShadowSecurityMiddleware, validate_security_configuration
app = FastAPI(
    title="TraceGuard API",
    description="Telemetry ingestion API for the TraceGuard AIOps platform.",
    version="0.2.0",
)
validate_security_configuration()
app.add_middleware(SnapshotShadowSecurityMiddleware)
cors_origins = [
    origin.strip().rstrip("/")
    for origin in os.getenv(
        "TRACEGUARD_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "x-traceguard-shadow-key"],
)

app.include_router(intelligence_router)
app.include_router(snapshot_shadow_router)

# Task 62: separate persistent shadow inference storage and Prometheus metrics.
initialize_shadow_storage()
app.mount("/metrics", make_asgi_app())


class AlertRuleCreate(BaseModel):
    name: str = Field(min_length=3, max_length=80)
    metric: Literal[
        "cpu_percent",
        "memory_percent",
        "latency_ms",
        "error_rate_percent",
        "request_rate",
        "anomaly_score",
        "classification_confidence_percent",
    ]
    operator: Literal[">", ">=", "<", "<="]
    threshold: float = Field(allow_inf_nan=False)
    service_name: Literal[
        "auth-service",
        "payment-service",
        "database-service",
        "order-service",
    ] | None = None
    predicted_scenario: Literal[
        "normal",
        "database_saturation",
        "database_failure",
        "payment_latency",
        "auth_cpu_spike",
        "network_degradation",
    ] | None = None
    cooldown_seconds: int = Field(default=300, ge=0, le=86400)


class AlertRuleEnabled(BaseModel):
    enabled: bool


class AlertIncidentStatus(BaseModel):
    status: Literal["open", "acknowledged", "resolved"]


# Load both ML models once when the application starts.



def analyze_event(event: TelemetryEvent) -> dict:
    telemetry = {
        "cpu_percent": event.cpu_percent,
        "memory_percent": event.memory_percent,
        "latency_ms": event.latency_ms,
        "error_rate": event.error_rate,
        "request_rate": event.request_rate,
        "service_name": event.service_name,
    }


    result = get_intelligence_engine().analyze(telemetry)

    return {
        "timestamp": event.timestamp.isoformat(),
        "service_name": event.service_name,
        "host": event.host,
        **result,
    }


def evaluate_alerts(event: TelemetryEvent, analysis: dict) -> list[dict]:
    """Evaluate configured alert rules against one telemetry/ML assessment."""
    return alert_store.evaluate(
        event.model_dump(mode="json"),
        analysis,
    )

@app.on_event("startup")
def initialize_public_demo():
    try:
        result = seed_demo_data()
        print(f"TraceGuard demo initialization: {result}")
    except Exception:
        import logging
        logging.getLogger("traceguard.demo_seed").exception(
            "Demo data initialization failed"
        )


@app.get("/health", tags=["health"])
def health():
    try:
        check_database()

        stats = get_database_stats()

        return {
            "status": "ok",
            "service": "traceguard-api",
            "database": "connected",
            "storage": stats,
        }

    except Exception:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "unhealthy",
                "database": "unavailable",
            },
        )


@app.post("/api/v1/telemetry", tags=["telemetry"], status_code=202)
def ingest_telemetry(event: TelemetryEvent, background_tasks: BackgroundTasks):
    telemetry_store.add_many([event])

    analysis = analyze_event(event)
    intelligence_store.add_many([analysis])
    triggered_alerts = evaluate_alerts(event, analysis)
    # Shadow inference runs after production decisions and cannot change them.
    background_tasks.add_task(run_shadow_safely, event, analysis)

    return {
        "accepted": 1,
        "total_stored": telemetry_store.count(),
        "analyzed": 1,
        "intelligence": analysis,
        "alerts_triggered": len(triggered_alerts),
        "alerts": triggered_alerts,
    }


@app.post("/api/v1/telemetry/batch", tags=["telemetry"], status_code=202)
def ingest_telemetry_batch(batch: TelemetryBatch, background_tasks: BackgroundTasks):
    accepted = telemetry_store.add_many(batch.events)

    analyses = [
        analyze_event(event)
        for event in batch.events
    ]

    intelligence_store.add_many(analyses)

    triggered_alerts = []
    for event, analysis in zip(batch.events, analyses):
        triggered_alerts.extend(evaluate_alerts(event, analysis))
        background_tasks.add_task(run_shadow_safely, event, analysis)

    return {
        "accepted": accepted,
        "total_stored": telemetry_store.count(),
        "analyzed": len(analyses),
        "intelligence_results_stored": intelligence_store.count(),
        "alerts_triggered": len(triggered_alerts),
        "alerts": triggered_alerts,
    }


@app.get("/api/v1/telemetry", tags=["telemetry"])
def get_telemetry(
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    service_name: str | None = None,
    status: str | None = Query(
        default=None,
        pattern="^(healthy|degraded|down)$",
    ),
):
    events = telemetry_store.recent(10_000)

    if service_name:
        events = [
            event for event in events
            if event.service_name.lower() == service_name.lower()
        ]

    if status:
        events = [
            event for event in events
            if event.status.lower() == status.lower()
        ]

    total = len(events)
    events = events[offset:offset + limit]

    return {
        "count": len(events),
        "total": total,
        "limit": limit,
        "offset": offset,
        "events": events,
    }


@app.get("/api/v1/telemetry/stats", tags=["telemetry"])
def telemetry_stats():
    return {"total_stored": telemetry_store.count()}



# @app.get("/api/v1/intelligence/results", tags=["Intelligence"])
# def get_intelligence_results(
#     limit: int = Query(default=100, ge=1, le=1000),
#     service_name: str | None = None,
#     anomaly_only: bool = False,
#     predicted_scenario: str | None = Query(
#         default=None,
#         pattern="^(normal|database_saturation|database_failure|payment_latency|auth_cpu_spike|network_degradation)$",
#     ),
#     offset: int = Query(default=0, ge=0),
# ):
#     results = intelligence_store.recent(10_000)

#     if service_name:
#         results = [
#             result
#             for result in results
#             if result.get("service_name", "").lower() == service_name.lower()
#         ]

#     if anomaly_only:
#          results = [
#             result
#             for result in results
#             if result.get("is_anomaly") is True
#     ]

#     if predicted_scenario:
#         results = [
#             result
#             for result in results
#             if result.get("predicted_scenario", "").lower()
#             == predicted_scenario.lower()
#         ]

#     total = len(results)
#     results = results[offset:offset + limit]

#     return {
#         "count": len(results),
#         "total": total,
#         "limit": limit,
#         "offset": offset,
#         "results": results,
#     }
@app.get("/api/v1/intelligence/results", tags=["Intelligence"])
def get_intelligence_results(
    limit: int = Query(default=100, ge=1, le=1000),
    service_name: str | None = None,
    anomaly_only: bool = False,
    assessment: str = Query(
        default="all",
        pattern="^(all|anomaly|normal)$",
    ),
    predicted_scenario: str | None = Query(
        default=None,
        pattern="^(normal|database_saturation|database_failure|payment_latency|auth_cpu_spike|network_degradation)$",
    ),
    search: str | None = Query(default=None, max_length=100),
    offset: int = Query(default=0, ge=0),
):
    results = intelligence_store.recent(10_000)

    # Service filter
    if service_name:
        results = [
            result
            for result in results
            if result.get("service_name", "").lower()
            == service_name.lower()
        ]

    # Assessment filter. Keep anomaly_only for backward compatibility.
    if anomaly_only or assessment == "anomaly":
        results = [
            result for result in results
            if result.get("is_anomaly") is True
        ]
    elif assessment == "normal":
        results = [
            result for result in results
            if result.get("is_anomaly") is False
        ]

    # Predicted scenario filter
    if predicted_scenario:
        results = [
            result
            for result in results
            if result.get("predicted_scenario", "").lower()
            == predicted_scenario.lower()
        ]

    # Search service name and predicted scenario
    if search:
        term = search.strip().lower()
        results = [
            result
            for result in results
            if term in result.get("service_name", "").lower()
            or term in result.get("predicted_scenario", "").lower()
        ]

    total = len(results)
    results = results[offset:offset + limit]

    return {
        "count": len(results),
        "total": total,
        "limit": limit,
        "offset": offset,
        "results": results,
    }



@app.get("/api/v1/intelligence/stats", tags=["Intelligence"])
def intelligence_stats():
    return {
        "total_analyzed": intelligence_store.count(),
    }


@app.get("/api/v1/database/stats", tags=["Database"])
def database_stats():
    return {
        "database": "sqlite",
        "status": "connected",
        **get_database_stats(),
    }


# Persistent alert rule management and alert history

@app.get("/api/v1/notifications", tags=["Notifications"])
def list_notifications(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    unread_only: bool = False,
):
    return alert_store.list_notifications(
        limit=limit,
        offset=offset,
        unread_only=unread_only,
    )


@app.get("/api/v1/notifications/unread-count", tags=["Notifications"])
def get_notification_unread_count():
    return {"unread_count": alert_store.get_unread_notification_count()}


@app.patch("/api/v1/notifications/{notification_id}/read", tags=["Notifications"])
def mark_notification_read(notification_id: int):
    notification = alert_store.mark_notification_read(notification_id)
    if notification is None:
        raise HTTPException(status_code=404, detail="Notification not found")
    return {
        "updated": True,
        "notification": notification,
        "unread_count": alert_store.get_unread_notification_count(),
    }


@app.post("/api/v1/notifications/read-all", tags=["Notifications"])
def mark_all_notifications_read():
    updated_count = alert_store.mark_all_notifications_read()
    return {
        "updated": True,
        "updated_count": updated_count,
        "unread_count": alert_store.get_unread_notification_count(),
    }


@app.get("/api/v1/alerts/rules", tags=["Alerts"])
def list_alert_rules():
    rules = alert_store.list_rules()
    return {"count": len(rules), "rules": rules}


@app.post("/api/v1/alerts/rules", tags=["Alerts"], status_code=201)
def create_alert_rule(payload: AlertRuleCreate):
    try:
        rule = alert_store.create_rule(payload.model_dump())
        return {"created": True, "rule": rule}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.put("/api/v1/alerts/rules/{rule_id}", tags=["Alerts"])
def update_alert_rule(rule_id: int, payload: AlertRuleCreate):
    try:
        rule = alert_store.update_rule(rule_id, payload.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if rule is None:
        raise HTTPException(status_code=404, detail="Alert rule not found")
    return {"updated": True, "rule": rule}


@app.patch("/api/v1/alerts/rules/{rule_id}/enabled", tags=["Alerts"])
def set_alert_rule_enabled(rule_id: int, payload: AlertRuleEnabled):
    rule = alert_store.set_enabled(rule_id, payload.enabled)
    if rule is None:
        raise HTTPException(status_code=404, detail="Alert rule not found")
    return {"updated": True, "rule": rule}


@app.delete("/api/v1/alerts/rules/{rule_id}", tags=["Alerts"])
def delete_alert_rule(rule_id: int):
    deleted = alert_store.delete_rule(rule_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Alert rule not found")
    return {"deleted": True, "rule_id": rule_id}


@app.get("/api/v1/alerts/events", tags=["Alerts"])
def get_alert_events(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    service_name: str | None = None,
):
    return alert_store.list_events(
        limit=limit,
        offset=offset,
        service_name=service_name,
    )

@app.get("/api/v1/alerts/incidents", tags=["Alerts"])
def get_alert_incidents(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    status: Literal["all", "open", "acknowledged", "resolved"] = "all",
    service_name: str | None = None,
):
    return alert_store.list_incidents(
        limit=limit,
        offset=offset,
        status=status,
        service_name=service_name,
    )


@app.get("/api/v1/alerts/incidents/{incident_id}", tags=["Alerts"])
def get_alert_incident_detail(incident_id: int):
    detail = alert_store.get_incident_detail(incident_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Alert incident not found")
    return detail


@app.patch("/api/v1/alerts/incidents/{incident_id}/status", tags=["Alerts"])
def set_alert_incident_status(
    incident_id: int,
    payload: AlertIncidentStatus,
):
    try:
        incident = alert_store.set_incident_status(incident_id, payload.status)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if incident is None:
        raise HTTPException(status_code=404, detail="Alert incident not found")
    return {"updated": True, "incident": incident}



# Task 62 — continuous candidate shadow inference (never used for alert decisions).
@app.get("/api/v1/shadow/status", tags=["Shadow Evaluation"])
def shadow_status():
    return get_shadow_status()


@app.get("/api/v1/shadow/results", tags=["Shadow Evaluation"])
def list_shadow_results(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    service_name: str | None = None,
    status: Literal["all", "success", "error"] = "all",
    anomaly_only: bool = False,
):
    return shadow_store.list_results(
        limit=limit,
        offset=offset,
        service_name=service_name,
        status=status,
        anomaly_only=anomaly_only,
    )


@app.get("/api/v1/shadow/stats", tags=["Shadow Evaluation"])
def shadow_stats():
    return shadow_store.get_stats()
