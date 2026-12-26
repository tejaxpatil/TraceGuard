# Task 74 — Snapshot Shadow Throughput and Retention Validation

## Goal

Measure the live Task 72 snapshot-shadow endpoint under a modest bounded concurrent workload, and validate SQLite snapshot-result retention in an isolated test database.

## Live command

Run from the TraceGuard project root after Docker API readiness is confirmed:

```powershell
.\.venv\Scripts\python.exe .\scripts\run_task74_snapshot_load.py --requests 40 --concurrency 4
```

The runner is capped at 200 requests and concurrency 8. It sends only complete, healthy four-service snapshots to `POST /api/v1/shadow/snapshots`; it never calls the production telemetry endpoint. It captures HTTP outcomes, predictions returned, wall time, throughput, mean/p50/p95/max request latency, and before/after snapshot-store statistics. The JSON report is written to `reports/task74/`.

To start more conservatively, use `--requests 20 --concurrency 2`. Avoid running multiple load-test processes simultaneously.

## Offline tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_task74_snapshot_load.py tests/test_task74_snapshot_store_retention.py -q
```

These tests validate payload construction and timestamp alignment, percentile calculation, bounded test-runner settings, readiness gating, concurrent SQLite writes, and pruning to the configured retention limit. Storage tests use a temporary SQLite database and do not alter `data/traceguard.db`.

## Interpretation

This is an operational smoke/load test, not a model-accuracy benchmark. A successful response means the snapshot was accepted and shadow inference returned; the classification labels are not independently adjudicated. The API currently prunes snapshot history at each 100th insert checkpoint, retaining the newest `MAX_RECORDS` rows at that checkpoint. This is bounded periodic retention, not a strict per-insert cap.

## Safety

- No model training or artifact replacement.
- No production telemetry endpoint calls.
- No production inference or alert decisions modified.
- No Docker configuration changes.
- The offline storage tests use only a temporary database.
- The live runner persists the requested synthetic snapshots in the existing shadow-results table; use a small request count if you want to minimize test records.
