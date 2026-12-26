# TraceGuard Demonstration Runbook

## 1. Start Docker Desktop

Wait until the Docker Engine is running.

## 2. Start observability and backend

From the TraceGuard project root:

```powershell
docker compose -p observability -f .\infrastructure\observability\docker-compose.yml up -d

docker compose -f .\docker-compose.yml -f .\docker-compose.task72.override.yml -f .\docker-compose.task82.override.yml up -d traceguard-api
```

Verify:

```powershell
docker compose ps
Invoke-RestMethod http://localhost:8000/health | ConvertTo-Json -Depth 5
Invoke-RestMethod http://localhost:8000/api/v1/shadow/snapshots/status | ConvertTo-Json -Depth 6
```

## 3. Start the frontend

In a separate terminal:

```powershell
cd .\frontend
npm run dev
```

Open http://localhost:5173/.

## 4. Open observability UIs

- Prometheus: http://localhost:9090/
- Jaeger: http://localhost:16686/
- API documentation: http://localhost:8000/docs

## 5. Optional: start the four local microservices for trace demonstration

Run each command in a separate terminal from the project root:

```powershell
uvicorn services.auth_service.main:app --reload --port 8001
uvicorn services.payment_service.main:app --reload --port 8002
uvicorn services.database_service.main:app --reload --port 8003
uvicorn services.order_service.main:app --reload --port 8004
```

Create demo order traffic via the documented `/orders` endpoint and inspect the trace in Jaeger. The service-level demo is synthetic and should be presented as a local demonstration.

## 6. Useful dashboard sections

- Overview: API and service health, telemetry and intelligence summaries.
- AI Intelligence / Shadow Models: legacy shadow candidate readiness and inference history.
- Snapshot Monitor: Task 69 cross-service snapshot history, service predictions, monitoring findings and correlated episodes.
- Telemetry / Alerts / Incidents: production event telemetry and alert workflow.

## 7. Live snapshot endpoint

`POST http://localhost:8000/api/v1/shadow/snapshots`

Requests contain an explicit `snapshot_id` and 3–4 service events. Use timezone-aware timestamps and keep the overall timestamp span at or below 1.25 seconds. An identical retry should return the same record ID; changing the payload while reusing the same snapshot ID should return HTTP 409.

## 8. Security notes for the demonstration

The provided dashboard is configured for local development. Do not expose it to an untrusted network. Do not add an API key to frontend source. Production/staging mode requires a 32+ character key and a server-side authentication bridge or trusted gateway. The current in-memory per-client limiter is process-local.
