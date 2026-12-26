# TraceGuard Phase 2A — Telemetry collection

These collectors are designed against the actual Phase 1 project schema.

## Important: why the telemetry API returned count 0

`backend/app/store.py` uses `InMemoryTelemetryStore`. The data is held only in the API process and disappears when that process restarts. The simulator is a separate process and must be running to post events.

## 1. Start the telemetry simulator

Keep the API on port 8000 running. Open a separate PowerShell terminal at the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
python -m simulator.run --scenario none
```

Leave it running. In another terminal, verify:

```powershell
Invoke-RestMethod "http://127.0.0.1:8000/api/v1/telemetry?limit=4" |
    ConvertTo-Json -Depth 5
```

Expected: four service events per simulator cycle (auth, order, payment, database).

## 2. Start the API telemetry collector

Open another terminal:

```powershell
.\.venv\Scripts\Activate.ps1
python -m ml_engine.collectors.telemetry_api_collector --interval 5
```

It writes:
- `data/raw/telemetry_events.jsonl` — raw event records
- `data/raw/telemetry_events.csv` — tabular raw event records

The collector deduplicates using timestamp, service name, and host.

## 3. Start the Prometheus collector

Open another terminal:

```powershell
.\.venv\Scripts\telemetry_api_collector.exe
```

The command above is NOT used for Prometheus. Run the actual module:

```powershell
python -m ml_engine.collectors.prometheus_collector --interval 15
```

It writes `data/raw/prometheus_snapshots.jsonl`, retaining query results for request rate, histogram observation count, and p95 latency.

## 4. Failure experiments

Do not mix normal and failure runs into one unlabeled dataset. Stop the simulator with Ctrl+C between scenarios. Start one scenario at a time and record its scenario name and time window.

Normal:
```powershell
python -m simulator.run --scenario none --duration 120
```

Database saturation:
```powershell
python -m simulator.run --scenario database_saturation --duration 90
```

Payment latency:
```powershell
python -m simulator.run --scenario payment_latency --duration 90
```

Auth CPU spike:
```powershell
python -m simulator.run --scenario auth_cpu_spike --duration 90
```

Network degradation:
```powershell
python -m simulator.run --scenario network_degradation --duration 90
```

The simulator's `scenario` is known ground-truth metadata. Keep separate collection windows or annotate each experiment; do not infer labels solely from the metrics.

## Notes

- Python 3.12 is supported by the existing project environment.
- The API telemetry source is synthetic simulator data, not host-level instrumentation.
- Prometheus metrics represent observed HTTP traffic in the instrumented microservices.
- Jaeger trace collection will be added after these two collectors are verified.
- The API's in-memory store is capped at 10,000 events and resets when the API restarts.
