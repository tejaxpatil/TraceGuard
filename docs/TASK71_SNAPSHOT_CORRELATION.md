# Task 71 — Explicit Snapshot Correlation Contract

## Objective

Define and test the input contract required before Task 69's cross-service
candidate can be evaluated against live telemetry. Task 69's offline feature
builder used `run_id` and `step_index`; the live `TelemetryEvent` schema has
`timestamp` and `service_name`, but no shared snapshot identity. Timestamp
proximity alone cannot prove that two events belong to the same logical sample.

## What this task adds

`ml_engine/inference/snapshot_correlator.py` provides a pure, dependency-light
validator. It accepts a group only when:

- Every record carries the same non-empty `snapshot_id`.
- Every `service_name` is one of the four expected services.
- Each service occurs at most once in the snapshot.
- At least three distinct services are present.
- All timestamps are timezone-aware and span no more than 1.25 seconds.

Three-of-four snapshots are accepted with the missing service listed. The
correlator never fabricates a row. Two-of-four, duplicate, mixed-ID, unknown
service, missing-ID and excessive-skew groups are explicitly rejected.

## Important boundary

This is a contract prototype only. It does **not** modify `TelemetryEvent`,
FastAPI routes, SQLite, Prometheus, the existing Task 62 per-event shadow
inference path, or either production/candidate model. It is deliberately not
connected to the running API.

## Why explicit identity is required

The current API receives one event at a time. The offline replay can group by
`run_id` and `step_index`; live telemetry currently cannot. A later integration
task should add an optional/required correlation field to the ingestion
contract, decide who assigns it, and implement bounded buffering, timeout,
late-event, duplicate and backpressure policies before invoking Task 69.

## Run tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_task71_snapshot_correlator.py -q
```

## Safety

Pure validation only. No model loading/training, API calls, database access,
network access, alert evaluation, or production/shadow decision changes.
