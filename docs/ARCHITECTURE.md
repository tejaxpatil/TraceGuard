# TraceGuard Architecture and Data Flow

## Logical architecture

```mermaid
flowchart TB
  subgraph Services[Instrumented Microservices]
    A[Auth Service :8001]
    O[Order Service :8004]
    P[Payment Service :8002]
    D[Database Service :8003]
  end
  subgraph Obs[Observability Stack]
    C[OpenTelemetry Collector :4317 / :4318]
    J[Jaeger :16686]
    PR[Prometheus :9090]
  end
  subgraph API[TraceGuard Backend :8000]
    IN[Telemetry Ingestion API]
    PI[Production Intelligence]
    SS[Cross-Service Snapshot API]
    CORR[Snapshot Correlator]
    M[Task 69 Shadow Candidate]
    MON[Shadow Findings and Episodes]
    DB[(SQLite)]
  end
  UI[React / Vite Dashboard :5173]
  A --> O
  O --> P
  O --> D
  A -. OTLP traces .-> C
  O -. OTLP traces .-> C
  P -. OTLP traces .-> C
  D -. OTLP traces .-> C
  C --> J
  A -. /metrics .-> PR
  O -. /metrics .-> PR
  P -. /metrics .-> PR
  D -. /metrics .-> PR
  A --> IN
  O --> IN
  P --> IN
  D --> IN
  IN --> PI --> DB
  IN --> DB
  UI <--> IN
  UI <--> SS
  SS --> CORR --> M --> DB
  M --> MON --> DB
```

## Runtime ports

| Component | Port | Role |
|---|---:|---|
| TraceGuard FastAPI | 8000 | Ingestion, intelligence, snapshot and monitor APIs |
| Auth service | 8001 | Demo authentication service |
| Payment service | 8002 | Demo payment service |
| Database service | 8003 | Demo database dependency |
| Order service | 8004 | Orchestrates downstream requests |
| Prometheus | 9090 | Metrics collection/query UI |
| Jaeger | 16686 | Trace query and visualisation UI |
| OTel Collector | 4317/4318 | OTLP gRPC/HTTP receivers |
| React/Vite | 5173 | Dashboard UI |

## Production and shadow separation

The deployed production event classifier, anomaly detector and production alert workflow remain separate from the Task 69 resilient cross-service candidate. Snapshot inference is explicitly marked `production_decisions_modified=false`. Shadow findings and correlated episodes use separate shadow storage; they are not confirmed production incidents.

## Snapshot request lifecycle

1. Validate request shape and service names.
2. Validate 3–4 distinct services and timezone-aware timestamps.
3. Enforce a maximum 1.25-second timestamp span.
4. Compute a payload SHA-256 fingerprint and enforce idempotency by snapshot ID.
5. Build peer-service and snapshot-level features, including missing-service indicators.
6. Run Task 69 candidate inference for observed services only.
7. Persist result and emit Prometheus counters/histograms.
8. Evaluate shadow findings and group related findings into episodes.
9. Return results to the dashboard.

## Persistence boundaries

SQLite stores production telemetry/intelligence and existing alert workflows separately from cross-service snapshot results, shadow findings and episodes. Historical records are retained during additive migrations. The project uses persistent volume mapping for `data/` in Docker Compose.
