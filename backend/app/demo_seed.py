"""Seed a fresh TraceGuard recruiter demo with synthetic telemetry."""

from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone

from simulator.run import SERVICES, generate_event

from backend.app.schemas import TelemetryEvent
from backend.app.store import telemetry_store
from backend.app.intelligence_store import intelligence_store
from backend.app.alert_store import alert_store
from backend.app.ml_dependencies import get_intelligence_engine
from backend.app.shadow_service import run_shadow_safely
from backend.app.snapshot_shadow_service import (
    process_snapshot_shadow,
    snapshot_shadow_enabled,
)

logger = logging.getLogger("traceguard.demo_seed")

SCENARIOS = [
    ("normal", "none"),
    ("database_saturation", "database_saturation"),
    ("database_failure", "database_failure"),
    ("payment_latency", "payment_latency"),
    ("auth_cpu_spike", "auth_cpu_spike"),
    ("network_degradation", "network_degradation"),
]


def seed_demo_data() -> dict:
    enabled = os.getenv("TRACEGUARD_DEMO_SEED", "false").strip().lower()
    if enabled not in {"1", "true", "yes", "on"}:
        return {"seeded": False, "reason": "disabled"}

    # Avoid duplicating sample data when the database survives a restart.
    if telemetry_store.count() > 0 or intelligence_store.count() > 0:
        return {"seeded": False, "reason": "data already exists"}

    now = datetime.now(timezone.utc)
    event_batches: list[list[TelemetryEvent]] = []

    for scenario_index, (scenario_name, simulator_scenario) in enumerate(SCENARIOS):
        for cycle in range(2):
            batch_time = now - timedelta(
                minutes=scenario_index * 2 + cycle * 0.5
            )
            batch = []

            for service_index, service in enumerate(SERVICES):
                payload = generate_event(service, simulator_scenario)
                payload["timestamp"] = (
                    batch_time + timedelta(milliseconds=service_index * 120)
                ).isoformat()
                payload["host"] = f"{service}-demo"

                batch.append(TelemetryEvent.model_validate(payload))

            event_batches.append(batch)

    events = [event for batch in event_batches for event in batch]

    # Persist synthetic telemetry.
    telemetry_store.add_many(events)

    # Run the actual production inference pipeline.
    engine = get_intelligence_engine()
    analyses = []

    for event in events:
        telemetry = {
            "cpu_percent": event.cpu_percent,
            "memory_percent": event.memory_percent,
            "latency_ms": event.latency_ms,
            "error_rate": event.error_rate,
            "request_rate": event.request_rate,
            "service_name": event.service_name,
        }

        analysis = {
            "timestamp": event.timestamp.isoformat(),
            "service_name": event.service_name,
            "host": event.host,
            **engine.analyze(telemetry),
        }
        analyses.append(analysis)

        try:
            alert_store.evaluate(event.model_dump(mode="json"), analysis)
        except Exception:
            logger.exception("Demo alert evaluation failed")

        # Candidate inference remains isolated from production decisions.
        run_shadow_safely(event, analysis)

    intelligence_store.add_many(analyses)

    # Generate correlated Task 69 snapshots for Snapshot Monitor.
    snapshots_seeded = 0

    if snapshot_shadow_enabled():
        for scenario_index, (scenario_name, _) in enumerate(SCENARIOS):
            for cycle in range(2):
                batch = event_batches[scenario_index * 2 + cycle]
                snapshot_id = f"traceguard-demo-{scenario_name}-{cycle + 1}"

                try:
                    result = process_snapshot_shadow(
                        snapshot_id,
                        [event.model_dump(mode="json") for event in batch],
                    )
                    if result.get("status") == "success":
                        snapshots_seeded += 1
                except Exception:
                    logger.exception("Demo snapshot seeding failed: %s", snapshot_id)

    summary = {
        "seeded": True,
        "telemetry_events": len(events),
        "intelligence_results": len(analyses),
        "snapshots": snapshots_seeded,
    }

    logger.info("TraceGuard demo data seeded: %s", summary)
    return summary