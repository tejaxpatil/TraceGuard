# Task 62 — Continuous Shadow Model Integration

## Purpose

Run the Task 60 event-level classifier and calibrated Isolation Forest beside the existing production intelligence engine. Candidate outputs are persisted separately and exposed through API/Prometheus. They do not participate in production assessments, alert rules, incidents, or notifications.

## Candidate artifacts

The package expects the artifacts already generated locally by Task 60:

- `reports/task60/candidates/task60_event_classifier_candidate.joblib`
- `reports/task60/candidates/task60_anomaly_detector_candidate.joblib`

The anomaly score is `-decision_function(X)` and an event is marked anomalous when the score is greater than the validation-calibrated threshold `0.04978680397650337`.

## Install

1. Extract the package into the TraceGuard project root, merging new folders.
2. Confirm both candidate artifacts exist under `reports/task60/candidates/`.
3. Run `python .\scripts\apply_task62_patch.py` from the project root. The patcher safely updates `backend/app/main.py`, `docker-compose.yml`, and `infrastructure/observability/prometheus.yml`. It is idempotent and refuses unknown source layouts.
4. Run `python -m pytest tests/test_task62_shadow.py -q`.
5. Run `python -m py_compile backend/app/main.py backend/app/shadow_store.py backend/app/shadow_engine.py backend/app/shadow_service.py backend/app/shadow_metrics.py`.
6. Rebuild the API: `docker compose up -d --build traceguard-api`.
7. Restart Prometheus to load the new scrape job:
   `docker compose -p observability -f .\infrastructure\observability\docker-compose.yml restart prometheus`.

## Endpoints

- `GET /api/v1/shadow/status` — candidate readiness, paths and threshold.
- `GET /api/v1/shadow/results?limit=50&offset=0` — latest persisted candidate results.
- `GET /api/v1/shadow/stats` — success/failure counts and inference latency.
- `GET /metrics` — Prometheus metrics, including `traceguard_shadow_inferences_total`, `traceguard_shadow_inference_duration_seconds`, and `traceguard_shadow_last_success_timestamp_seconds`.

Prometheus gains a `traceguard-api-shadow` scrape target at `host.docker.internal:8000`.

## Operational behaviour

- Existing production ML inference runs first and remains authoritative.
- Single and batch ingestion schedule shadow evaluation as FastAPI background tasks. The candidate computation is therefore not included in the immediate production response path.
- Candidate exceptions are contained, logged, counted and (when SQLite is available) recorded as failed shadow attempts.
- Shadow results are stored in a dedicated `shadow_inference_results` table. Existing telemetry, intelligence, alert, incident and notification tables are not changed.
- Candidate artifacts are bind-mounted read-only from `reports/task60/candidates` into `/app/shadow_candidates`.
- Shadow inference is enabled explicitly through Docker Compose environment settings. If artifacts are missing, production ingestion remains available and `/api/v1/shadow/status` reports `ready: false`.
- Result retention is capped at the latest 50,000 shadow records.

## Important interpretation

The candidate classifier predicts per-service event labels, while the existing production classifier predicts legacy simulation-context labels. Their disagreement is descriptive only and is not an error rate. The candidate models are still experimental and do not affect alerts or incidents.

The shadow computation happens in FastAPI background tasks. It avoids adding model inference time to the production request response, but it still consumes CPU in the API process. Observe the new latency and failure metrics during controlled loads.
