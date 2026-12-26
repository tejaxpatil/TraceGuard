# Task 75 — Cross-Service Shadow Multi-Wave Soak

## Goal

Measure whether the Task 72 cross-service shadow endpoint remains healthy across several bounded request waves, while tracking per-wave latency and the persisted snapshot count.

## Run

From the TraceGuard project root, with the existing API container running:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_task75_snapshot_soak.py -q
.\.venv\Scripts\python.exe .\scripts\run_task75_snapshot_soak.py --requests 60 --batch-size 20 --concurrency 4 --pause-seconds 2
```

The runner defaults to 60 snapshots in three waves of 20, at most four concurrent requests, with a two-second pause between waves. The hard caps are 120 total snapshots, 40 per wave, four concurrent requests, and ten seconds between waves. The report is written to `reports/task75/`.

## Measurements

- API health and snapshot-shadow readiness before the run.
- Successful, rejected and failed requests per wave.
- Service predictions returned.
- Mean, p50, p95 and maximum latency per wave.
- Aggregate throughput and p95 drift from the first to last wave.
- Snapshot stats before and after; persisted successful-count delta.
- Prometheus success-counter before and after, when available.
- API health after the run.

## Safety

- Sends synthetic four-service snapshots only to `POST /api/v1/shadow/snapshots`.
- Does not call the production telemetry ingestion endpoint.
- Does not directly read or write SQLite.
- Does not change model artifacts or production decisions.
- Adds records to the existing cross-service shadow history, subject to its configured retention policy.

## Interpretation

This is a bounded local soak test, not a production capacity benchmark. Results depend on the machine, Docker resource allocation and API runtime. Compare wave latency and health status; do not infer general service-level objectives from one run.
