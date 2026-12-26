"""Safe, non-blocking-to-production (failure-isolated) shadow inference service."""
from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any

from backend.app.shadow_engine import ShadowModelEngine
from backend.app.shadow_metrics import SHADOW_DURATION, SHADOW_INFERENCES, SHADOW_LAST_SUCCESS
from backend.app.shadow_store import shadow_store

logger = logging.getLogger("traceguard.shadow")


def shadow_enabled() -> bool:
    return os.getenv("TRACEGUARD_SHADOW_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}


@lru_cache(maxsize=1)
def get_shadow_engine() -> ShadowModelEngine:
    return ShadowModelEngine()


def get_shadow_status() -> dict[str, Any]:
    enabled = shadow_enabled()
    if not enabled:
        return {
            "enabled": False,
            "ready": False,
            "message": "Shadow inference is disabled. Set TRACEGUARD_SHADOW_ENABLED=true to enable it.",
        }
    try:
        engine = get_shadow_engine()
        return {
            "enabled": True,
            "ready": True,
            "classifier_artifact": engine.classifier_path.name,
            "anomaly_artifact": engine.anomaly_path.name,
            "anomaly_threshold": engine.anomaly_threshold,
            "production_decisions_modified": False,
        }
    except Exception as exc:
        return {
            "enabled": True,
            "ready": False,
            "error": str(exc),
            "production_decisions_modified": False,
        }


def run_shadow_safely(event: Any, production_analysis: dict[str, Any]) -> dict[str, Any] | None:
    """Run and persist candidate predictions. All exceptions are contained here."""
    if not shadow_enabled():
        return None

    telemetry = event.model_dump(mode="json") if hasattr(event, "model_dump") else dict(event)
    started = time.perf_counter()
    try:
        result = get_shadow_engine().analyze(telemetry)
        elapsed_seconds = time.perf_counter() - started
        result_timings = result.get("timings_ms") or {}
        result_timings["service_total"] = round(elapsed_seconds * 1000.0, 4)
        result["timings_ms"] = result_timings

        record = {
            "status": "success",
            "telemetry": {
                "timestamp": telemetry.get("timestamp"),
                "service_name": telemetry.get("service_name"),
                "host": telemetry.get("host"),
                "cpu_percent": telemetry.get("cpu_percent"),
                "memory_percent": telemetry.get("memory_percent"),
                "latency_ms": telemetry.get("latency_ms"),
                "error_rate": telemetry.get("error_rate"),
                "request_rate": telemetry.get("request_rate"),
                "status": telemetry.get("status"),
            },
            "production": {
                "predicted_scenario": production_analysis.get("predicted_scenario"),
                "is_anomaly": production_analysis.get("is_anomaly"),
                "anomaly_score": production_analysis.get("anomaly_score"),
            },
            "shadow": result,
            "timings_ms": result_timings,
            "error": None,
        }
        stored = shadow_store.add_result(record)
        SHADOW_INFERENCES.labels(status="success").inc()
        SHADOW_DURATION.labels(component="total").observe(elapsed_seconds)
        SHADOW_DURATION.labels(component="classifier").observe(float(result_timings.get("classifier", 0)) / 1000.0)
        SHADOW_DURATION.labels(component="anomaly").observe(float(result_timings.get("anomaly", 0)) / 1000.0)
        SHADOW_LAST_SUCCESS.set(time.time())
        return {"stored": True, **stored}
    except Exception as exc:
        elapsed_seconds = time.perf_counter() - started
        SHADOW_INFERENCES.labels(status="error").inc()
        SHADOW_DURATION.labels(component="total").observe(elapsed_seconds)
        logger.exception("Shadow inference failed; production analysis remains unchanged")
        failure_record = {
            "status": "error",
            "telemetry": {
                "timestamp": telemetry.get("timestamp"),
                "service_name": telemetry.get("service_name", "unknown"),
                "host": telemetry.get("host"),
            },
            "production": {
                "predicted_scenario": production_analysis.get("predicted_scenario"),
                "is_anomaly": production_analysis.get("is_anomaly"),
            },
            "shadow": {},
            "timings_ms": {"total": round(elapsed_seconds * 1000.0, 4)},
            "error": f"{type(exc).__name__}: {exc}",
        }
        try:
            stored = shadow_store.add_result(failure_record)
            return {"stored": True, **stored, "status": "error"}
        except Exception:
            logger.exception("Could not persist shadow inference failure")
            return None
