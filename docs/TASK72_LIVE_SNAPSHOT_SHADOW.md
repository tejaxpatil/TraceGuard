# Task 72 — Bounded Live Cross-Service Shadow Inference

## Objective

Expose the Task 69 resilient cross-service classifier through a separate,
shadow-only API contract. The route accepts one explicitly correlated snapshot
per request and scores the observed services without changing normal telemetry
ingestion, production intelligence, alert evaluation, or Task 62 event-level
shadow inference.

## API

- `GET /api/v1/shadow/snapshots/status`
- `GET /api/v1/shadow/snapshots/stats`
- `GET /api/v1/shadow/snapshots/results?limit=50&offset=0&status=all`
- `POST /api/v1/shadow/snapshots`

Example request:

```json
{
  "snapshot_id": "order-flow-00042",
  "events": [
    {
      "timestamp": "2026-12-26T10:00:00.000Z",
      "service_name": "auth-service",
      "host": "auth-01",
      "cpu_percent": 32,
      "memory_percent": 48,
      "latency_ms": 65,
      "error_rate": 0.005,
      "request_rate": 45,
      "status": "healthy"
    },
    {
      "timestamp": "2026-12-26T10:00:00.100Z",
      "service_name": "order-service",
      "host": "order-01",
      "cpu_percent": 35,
      "memory_percent": 52,
      "latency_ms": 80,
      "error_rate": 0.006,
      "request_rate": 40,
      "status": "healthy"
    },
    {
      "timestamp": "2026-12-26T10:00:00.200Z",
      "service_name": "payment-service",
      "host": "payment-01",
      "cpu_percent": 38,
      "memory_percent": 55,
      "latency_ms": 95,
      "error_rate": 0.007,
      "request_rate": 35,
      "status": "healthy"
    }
  ]
}
```

The top-level `snapshot_id` is attached to all submitted events before calling
the Task 71 correlator. The request is limited to four events; the correlator
requires at least three distinct expected services and a timestamp span no
greater than 1.25 seconds. Duplicate services, invalid timestamps and other
correlation violations are rejected. No missing telemetry is fabricated.

## Boundedness and isolation

This implementation deliberately uses a **single-request snapshot envelope**
rather than a cross-request in-memory buffer. There is no pending-event queue,
background timer, timeout heap, or unbounded aggregation state. Each request
contains at most four service events and is assembled atomically. The caller is
responsible for assigning the shared snapshot identity.

The new endpoint does not call `telemetry_store`, `analyze_event`,
`intelligence_store`, `evaluate_alerts`, or the Task 62 per-event shadow service.
It writes only to a separate `cross_service_shadow_results` SQLite table with a
5,000-record retention limit. Snapshot metrics use the `traceguard_cross_service_shadow_*`
namespace. The Task 69 candidate is loaded read-only.

## Runtime configuration

The feature is disabled unless `TRACEGUARD_CROSS_SERVICE_SHADOW_ENABLED=true`.
The model path defaults to:

`reports/task69/candidates/task69_resilient_cross_service_classifier_candidate.joblib`

The candidate was serialized with scikit-learn 1.9.1; the engine fails closed
when the runtime version differs.

A Compose override is provided. Apply the Python route patch, then start only
the API with:

```powershell
docker compose -f docker-compose.yml -f docker-compose.task72.override.yml up -d --build traceguard-api
```

This mounts the Task 69 artifact read-only and enables the experimental route.
It does not restart the observability Compose project.

## Result interpretation

Predictions are per observed service event. With three services, three
predictions are returned and the missing service is named; no fourth prediction
is invented. The output is experimental and is not routed into production
intelligence, incidents, or alert rules.

## Safety boundary

- No change to the production model or Task 60/67/69 artifacts.
- No change to the existing single-event or telemetry batch routes.
- No Task 62 inference changes.
- New SQLite table only; existing telemetry and intelligence rows are untouched.
- API remains disabled until the explicit Compose override is used.
