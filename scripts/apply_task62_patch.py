r"""Safely patch the current TraceGuard source/configuration for Task 62.

Run from the project root after extracting this package:
    python .\scripts\apply_task62_patch.py
The patch is idempotent and refuses unexpected source layouts.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def replace_once(text: str, old: str, new: str, label: str) -> str:
    # Check the complete replacement first because some new blocks intentionally
    # contain the old anchor as their first line (e.g. batch shadow scheduling).
    if new in text:
        return text
    count = text.count(old)
    if count == 0:
        raise RuntimeError(f"Could not locate expected source anchor for {label}.")
    if count != 1:
        raise RuntimeError(f"Expected exactly one source anchor for {label}; found {count}.")
    return text.replace(old, new, 1)


def patch_main() -> None:
    path = ROOT / "backend" / "app" / "main.py"
    text = path.read_text(encoding="utf-8")

    if "from backend.app.shadow_service import" not in text:
        text = replace_once(
            text,
            "from backend.app.ml_dependencies import get_intelligence_engine\n",
            "from backend.app.ml_dependencies import get_intelligence_engine\n"
            "from backend.app.shadow_service import run_shadow_safely, get_shadow_status\n"
            "from backend.app.shadow_store import initialize_shadow_storage, shadow_store\n"
            "from prometheus_client import make_asgi_app\n",
            "shadow imports",
        )

    if "initialize_shadow_storage()" not in text:
        text = replace_once(
            text,
            "app.include_router(intelligence_router)\n",
            "app.include_router(intelligence_router)\n\n"
            "# Task 62: separate persistent shadow inference storage and Prometheus metrics.\n"
            "initialize_shadow_storage()\n"
            "app.mount(\"/metrics\", make_asgi_app())\n",
            "shadow storage initialization and metrics mount",
        )

    if "background_tasks: BackgroundTasks" not in text:
        text = replace_once(
            text,
            "from fastapi import FastAPI, Query, HTTPException\n",
            "from fastapi import FastAPI, Query, HTTPException, BackgroundTasks\n",
            "FastAPI BackgroundTasks import",
        )

    text = replace_once(
        text,
        "def ingest_telemetry(event: TelemetryEvent):\n",
        "def ingest_telemetry(event: TelemetryEvent, background_tasks: BackgroundTasks):\n",
        "single telemetry background task signature",
    )
    text = replace_once(
        text,
        "    triggered_alerts = evaluate_alerts(event, analysis)\n\n    return {\n",
        "    triggered_alerts = evaluate_alerts(event, analysis)\n"
        "    # Shadow inference runs after production decisions and cannot change them.\n"
        "    background_tasks.add_task(run_shadow_safely, event, analysis)\n\n"
        "    return {\n",
        "single telemetry shadow scheduling",
    )

    text = replace_once(
        text,
        "def ingest_telemetry_batch(batch: TelemetryBatch):\n",
        "def ingest_telemetry_batch(batch: TelemetryBatch, background_tasks: BackgroundTasks):\n",
        "batch telemetry background task signature",
    )
    batch_shadow_block = (
        "        triggered_alerts.extend(evaluate_alerts(event, analysis))\n"
        "        background_tasks.add_task(run_shadow_safely, event, analysis)\n"
    )
    text = replace_once(
        text,
        "        triggered_alerts.extend(evaluate_alerts(event, analysis))\n",
        batch_shadow_block,
        "batch telemetry shadow scheduling",
    )

    if "@app.get(\"/api/v1/shadow/status\"" not in text:
        text += "\n\n# Task 62 — continuous candidate shadow inference (never used for alert decisions).\n"
        text += '''@app.get("/api/v1/shadow/status", tags=["Shadow Evaluation"])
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
'''

    path.write_text(text, encoding="utf-8")


def patch_compose() -> None:
    path = ROOT / "docker-compose.yml"
    text = path.read_text(encoding="utf-8")

    env_anchor = "      TRACEGUARD_MAX_EVENTS: 10000\n"
    env_addition = (
        "      TRACEGUARD_SHADOW_ENABLED: \"true\"\n"
        "      TRACEGUARD_SHADOW_CLASSIFIER_PATH: /app/shadow_candidates/task60_event_classifier_candidate.joblib\n"
        "      TRACEGUARD_SHADOW_ANOMALY_PATH: /app/shadow_candidates/task60_anomaly_detector_candidate.joblib\n"
        "      TRACEGUARD_SHADOW_ANOMALY_THRESHOLD: \"0.04978680397650337\"\n"
    )
    if "TRACEGUARD_SHADOW_ENABLED:" not in text:
        text = replace_once(text, env_anchor, env_anchor + env_addition, "Docker Compose shadow environment")

    candidate_mount = "      - ./reports/task60/candidates:/app/shadow_candidates:ro\n"
    data_mount = "      - ./data:/app/data\n"
    if candidate_mount.strip() not in text:
        if data_mount in text:
            text = replace_once(text, data_mount, data_mount + candidate_mount, "candidate artifact bind mount")
        elif "    volumes:\n" in text:
            text = replace_once(text, "    volumes:\n", "    volumes:\n" + candidate_mount, "candidate artifact bind mount")
        else:
            raise RuntimeError("Could not locate the existing Docker Compose volumes section.")
    path.write_text(text, encoding="utf-8")


def patch_prometheus() -> None:
    path = ROOT / "infrastructure" / "observability" / "prometheus.yml"
    text = path.read_text(encoding="utf-8")
    if "job_name: traceguard-api-shadow" in text:
        return
    if "scrape_configs:" not in text:
        raise RuntimeError("Could not locate scrape_configs in Prometheus configuration.")
    text = text.rstrip() + (
        "\n\n  - job_name: traceguard-api-shadow\n"
        "    metrics_path: /metrics\n"
        "    static_configs:\n"
        "      - targets: [\"host.docker.internal:8000\"]\n"
    )
    path.write_text(text, encoding="utf-8")


def main() -> None:
    required = [
        ROOT / "reports/task60/candidates/task60_event_classifier_candidate.joblib",
        ROOT / "reports/task60/candidates/task60_anomaly_detector_candidate.joblib",
        ROOT / "backend/app/main.py",
        ROOT / "docker-compose.yml",
        ROOT / "infrastructure/observability/prometheus.yml",
    ]
    missing = [str(item.relative_to(ROOT)) for item in required if not item.is_file()]
    if missing:
        raise SystemExit("Task 62 patch not applied. Missing required files:\n- " + "\n- ".join(missing))

    patch_main()
    patch_compose()
    patch_prometheus()
    print("Task 62 integration patch applied successfully.")
    print("Updated: backend/app/main.py, docker-compose.yml, infrastructure/observability/prometheus.yml")
    print("Candidate models are mounted read-only; production models remain unchanged.")
    print("Run: python -m py_compile backend/app/main.py backend/app/shadow_*.py")


if __name__ == "__main__":
    main()
