# Task 83 — Final Integrated System Validation

## Purpose

Validate the locally running TraceGuard development stack across API health, SQLite connectivity, legacy shadow readiness, Task 69 cross-service snapshot readiness, snapshot history, shadow monitoring, correlated episodes, Prometheus metrics, security headers, idempotent replay, and unchanged production telemetry counts.

## Prerequisites

- Docker Desktop running.
- `traceguard-api` running with the Task 72 snapshot override and Task 82 hardening override already applied.
- Development environment (the current dashboard development setup does not require an API key).
- Existing Task 69 candidate artifact mounted read-only.

## Run offline tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_task83_final_validation.py -q
```

## Run live final validation

From the project root:

```powershell
.\.venv\Scripts\python.exe .\scripts\run_task83_final_validation.py
```

The default run submits one uniquely named synthetic three-service snapshot to the cross-service **shadow-only** endpoint. It then retries the exact payload, verifies that the retry returns the same persisted ID with `idempotent_replay=true`, and verifies that a changed payload with the same ID returns HTTP 409. The identical retry and conflict must not create extra records.

To run without writing a test snapshot:

```powershell
.\.venv\Scripts\python.exe .\scripts\run_task83_final_validation.py --read-only
```

## Report

JSON evidence is written to `reports/task83/`.

## Scope and safety

- Calls read-only health, shadow, snapshot, monitoring, episode, and metrics endpoints.
- The default idempotency probe writes exactly one new shadow snapshot record; retries and conflict probes must not write another record.
- Does not call `POST /api/v1/telemetry` or the production batch telemetry endpoint.
- Does not modify production models, Task 60/67/69 candidate artifacts, production alert rules, or production decisions.
- Does not change Docker Compose, environment configuration, or the frontend.
- Validates a single local development deployment; it is not a penetration test or a multi-host load test.

## Interpreting results

Every check is recorded with a pass/fail state and details. A non-zero exit code means at least one required check failed. Do not move to final submission sign-off until failures have been investigated and the complete existing pytest suite and frontend production build have also passed.
