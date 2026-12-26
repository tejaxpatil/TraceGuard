# Task 79 — Shadow Anomaly and Failure Monitoring

## Scope

Task 79 adds a monitoring subsystem isolated from production alert rules and incidents. It evaluates each newly persisted cross-service shadow snapshot once and writes deduplicated findings to `cross_service_shadow_monitor_events`.

## Automated rules

| Finding | Trigger | Severity |
|---|---|---|
| `snapshot_inference_failed` | Shadow inference result status is `error` | critical |
| `snapshot_rejected` | Correlation/validation rejected the snapshot | warning |
| `peer_service_missing` | Successful snapshot contains fewer than four services | warning |
| `slow_snapshot_inference` | Total inference duration meets/exceeds configured threshold (default 1,000 ms) | warning |
| `non_normal_shadow_prediction` | Candidate predicts a scenario other than `normal` | warning at confidence >= 0.80; otherwise info |
| `low_confidence_prediction` | Confidence is absent/invalid or below 0.60 by default | info |
| `snapshot_without_predictions` | Successful snapshot has no prediction rows | warning |

Non-normal scenario predictions are **candidate-model findings**, not confirmed production incidents. All findings are stored separately from production alert and incident tables.

## API

- `GET /api/v1/shadow/snapshots/monitor/status`
- `GET /api/v1/shadow/snapshots/monitor/stats`
- `GET /api/v1/shadow/snapshots/monitor/alerts?status=all&severity=all&limit=50&offset=0`
- `POST /api/v1/shadow/snapshots/monitor/alerts/{id}/acknowledge`
- `POST /api/v1/shadow/snapshots/monitor/alerts/{id}/resolve`

Status transitions are `open -> acknowledged -> resolved`, or `open -> resolved`. Resolved findings cannot be re-acknowledged. Identical snapshot retries do not generate duplicate findings because the monitoring hook only runs on first processing and a unique finding fingerprint is enforced in SQLite.

## Configuration

- `TRACEGUARD_SHADOW_MONITOR_SLOW_MS` (default `1000`, bounded to 100–60,000 ms)
- `TRACEGUARD_SHADOW_MONITOR_LOW_CONFIDENCE` (default `0.60`, bounded to 0.05–0.95)

## Safety

- Read-only with respect to production decisions, production alert rules, incidents and telemetry ingestion.
- New events are written only to the isolated shadow-monitor table.
- The monitor is best-effort: a monitoring persistence failure is logged and cannot fail an otherwise successful shadow inference.
- Idempotent retries do not re-run monitoring.
- Retention is bounded to 10,000 findings, pruned at the 100-row checkpoint.

## Validation

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_task79_shadow_monitoring.py -q
```

This patch adds the backend monitoring subsystem and endpoints. The existing Snapshot Monitor UI can consume the new endpoints in the next frontend integration milestone.
