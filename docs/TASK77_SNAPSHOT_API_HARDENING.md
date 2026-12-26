# Task 77 — Cross-Service Snapshot API Input Hardening

## Scope

Task 77 hardens only the bounded cross-service shadow endpoint. It does not alter
normal telemetry ingestion, production inference, alert evaluation, or models.

## Request constraints

- `snapshot_id`: 1–120 characters, normalized for surrounding whitespace, limited
to ASCII letters/digits plus `.`, `_`, `:`, and `-`.
- `events`: 3–4 events, one per known service (`auth-service`, `order-service`,
  `payment-service`, `database-service`).
- Each event must contain an explicit timezone-aware timestamp.
- Metric values must be finite and within documented bounds: CPU/memory 0–100,
  latency 0–600,000 ms, error rate 0–1, and request rate 0–10,000,000.
- Unknown request/event fields and duplicate services are rejected.
- Existing correlation checks still enforce at most 1.25 seconds timestamp span.

Invalid Pydantic requests return HTTP 422 before inference or persistence.
Snapshot ID reuse with a different payload remains HTTP 409.

## Idempotent response consistency

The first successful or rejected persistence response now includes the store's
`id` and `created_at`, with `idempotent_replay: false`. A matching retry returns
the same persisted ID and creation time, with `idempotent_replay: true`. This
fixes the response-shape discrepancy observed during the Task 76 live check.

## Validation

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_task77_snapshot_validation.py -q
```

After passing, rebuild the API using the existing Task 72 override and rerun the
live idempotency check. No API key authentication is introduced by this task;
this is strict input validation and request-shape hardening, not an authentication
boundary. Keep the endpoint on the trusted development network.
