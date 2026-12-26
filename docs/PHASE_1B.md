# Phase 1B — Instrumented microservices

## What this adds

Four independently running FastAPI services:
- Auth service: validates a demo bearer token.
- Order service: orchestrates requests to auth, payment and database services.
- Payment service: returns a demo approval or an injected failure.
- Database service: stores demo orders in process memory or injects a failure.

OpenTelemetry instruments inbound FastAPI requests and outbound HTTPX calls.
Spans are exported to each service's terminal using the ConsoleSpanExporter.
The order service also creates a business span named `orders.create`.

## Install

From the repository root, with `.venv` activated:

```powershell
pip install -r requirements-phase1b.txt
```

## Start each service in a separate VS Code terminal

Terminal 1 — auth (port 8001):

```powershell
uvicorn services.auth_service.main:app --reload --port 8001
```

Terminal 2 — payment (port 8002):

```powershell
uvicorn services.payment_service.main:app --reload --port 8002
```

Terminal 3 — database (port 8003):

```powershell
uvicorn services.database_service.main:app --reload --port 8003
```

Terminal 4 — order (port 8004):

```powershell
uvicorn services.order_service.main:app --reload --port 8004
```

The existing TraceGuard ingestion API can remain running on port 8000.

## Verify service health

Open:
- http://127.0.0.1:8001/health
- http://127.0.0.1:8002/health
- http://127.0.0.1:8003/health
- http://127.0.0.1:8004/health

## Create a successful order

In PowerShell:

```powershell
$body = @{
  user_id = "demo-user-01"
  item = "TraceGuard test item"
  amount = 1499.00
} | ConvertTo-Json

Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8004/orders `
  -Headers @{ Authorization = "Bearer traceguard-demo-token" } `
  -ContentType "application/json" `
  -Body $body
```

Expected: order_status is `created`, payment is `approved`, persistence is `saved`.

## Inject a database failure

In another PowerShell terminal:

```powershell
Invoke-RestMethod `
  -Method Post `
  -Uri "http://127.0.0.1:8003/admin/failure?enabled=true"
```

Repeat the create-order request. It should fail with HTTP 502 and identify the database service as the failed downstream dependency.

Disable the failure afterward:

```powershell
Invoke-RestMethod `
  -Method Post `
  -Uri "http://127.0.0.1:8003/admin/failure?enabled=false"
```

## What to inspect

Look at the terminals for order, payment, auth and database services.
OpenTelemetry spans are printed to the terminal. Compare trace IDs and parent/child relationships
for the same order request. The order service's outgoing HTTPX calls should carry trace context
to downstream FastAPI services.

## Scope and limitations

This is a local learning/demo environment:
- The database service uses in-memory Python storage, not a durable database.
- Payment is simulated; no real payment is processed.
- The demo token is hard-coded and is not production authentication.
- Console span export is for local inspection; centralized OTLP collection comes later.
- This milestone establishes distributed traces; it does not yet send traces to the Phase 1
  telemetry ingestion API or train an ML model on them.
