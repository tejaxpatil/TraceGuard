# Phase 1C — Centralized observability

Adds OTLP trace export, OpenTelemetry Collector, Jaeger trace UI, Prometheus service
metrics, and JSON structured logs correlated with trace and span IDs.

## 1. Install dependencies

From the repository root with the Python 3.12 virtual environment activated:

```powershell
pip install -r requirements-phase1c.txt
```

## 2. Start the observability stack

```powershell
docker compose -f infrastructure/observability/docker-compose.yml up -d
docker compose -f infrastructure/observability/docker-compose.yml ps
```

Jaeger UI: http://localhost:16686
Prometheus UI: http://localhost:9090
OTLP gRPC receiver: localhost:4317

## 3. Restart the four microservices

Stop the current four service processes with Ctrl+C and restart:

```powershell
uvicorn services.auth_service.main:app --reload --port 8001
uvicorn services.payment_service.main:app --reload --port 8002
uvicorn services.database_service.main:app --reload --port 8003
uvicorn services.order_service.main:app --reload --port 8004
```

Run each command in its own terminal. The existing ingestion API on port 8000 may remain running.

## 4. Generate traffic

Use the successful order request from PHASE_1B.md several times.

## 5. Verify traces

Open http://localhost:16686, select `order-service`, find traces, and inspect a trace.
Look for the `orders.create` business span and downstream HTTP spans. Trace context should
propagate through auth, payment and database service calls.

## 6. Verify Prometheus

Open http://localhost:9090/targets. All four `traceguard-*` targets should become UP.

Try:

```promql
traceguard_http_requests_total
```

```promql
rate(traceguard_http_requests_total[1m])
```

```promql
histogram_quantile(
  0.95,
  sum by (le, service) (
    rate(traceguard_http_request_duration_seconds_bucket[5m])
  )
)
```

## 7. Verify structured logs

Inspect service terminals. Log records should be JSON with `service`, `trace_id`, and
`span_id` fields. Logs outside an active trace may have null trace and span IDs.

## Scope boundaries

- Services run locally in separate terminals.
- Prometheus scrapes each service's `/metrics` endpoint directly.
- Traces are centralized in Jaeger through the Collector.
- JSON logs are emitted to service stdout/terminals; centralized log storage/search is
  deliberately deferred.
- Metrics and traces are not yet consumed by the TraceGuard ML pipeline.
- The database service remains in-memory for this local prototype.
