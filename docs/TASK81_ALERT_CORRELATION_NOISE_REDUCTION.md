# Task 81 — Shadow Alert Correlation & Noise Reduction

## Purpose

Task 81 groups repeated Task 79 shadow-monitor findings into time-bounded episodes. It reduces repeated rows in the operational review while retaining every original finding for audit and detail inspection.

This aggregation is strictly **shadow-only**. It does not create, acknowledge, resolve, suppress, or modify production alert rules, production alert events, or production incidents.

## Correlation policy

- Default correlation window: **300 seconds** (5 minutes), configurable with `TRACEGUARD_SHADOW_CORRELATION_WINDOW_SECONDS`.
- The configured value is bounded to 60–3,600 seconds.
- Prediction findings (`non_normal_shadow_prediction` and `low_confidence_prediction`) share a family and are grouped by service plus predicted scenario.
- Missing-peer findings are grouped by the sorted set of missing services.
- Slow inference findings share a pipeline-latency scope.
- Snapshot rejection/failure findings are grouped by their failure type.
- Events in different fixed UTC time buckets form separate episodes.
- Severity escalates to the highest severity observed in an active episode.
- Acknowledged episodes remain acknowledged while new related findings join them.
- Resolved episodes are never reopened. A later finding starts a new episode.
- Original Task 79 findings are never deleted or changed by correlation. The episode tracks their IDs through a membership table.

The `suppressed_findings` / `suppressed_count` values mean repeated finding rows grouped after the first finding in each episode. They do not mean that the underlying monitor findings were discarded.

## API endpoints

All endpoints are under `/api/v1/shadow/snapshots`:

- `GET /monitor/episodes/stats` — episode counts and noise-reduction summary.
- `GET /monitor/episodes?limit=50&offset=0&status=all&severity=all` — paginated episode list.
- `GET /monitor/episodes/{episode_id}` — episode detail with up to 100 linked original findings.
- `POST /monitor/episodes/{episode_id}/acknowledge` — acknowledge a shadow episode.
- `POST /monitor/episodes/{episode_id}/resolve` — resolve a shadow episode.

Existing `/monitor/alerts` endpoints are unchanged and continue to expose individual findings.

## Storage

Two additive SQLite tables are created automatically when the router initializes:

- `cross_service_shadow_monitor_episodes`
- `cross_service_shadow_monitor_episode_findings`

No existing production or telemetry tables are modified. There is no destructive migration.

Episode correlation uses `BEGIN IMMEDIATE` to serialize aggregation updates in SQLite. If aggregation fails after an original finding was stored, the monitor logs the correlation error and retains the raw finding; it does not interrupt shadow inference.

## Dashboard

The Snapshot Monitor view gains a Correlated Shadow Episodes section with:

- open episode count;
- number of grouped findings;
- number and percentage of repeated findings grouped;
- episode severity, type, service/scenario scope, count and last-seen time;
- acknowledge and resolve controls.

The existing individual finding history remains below it.

## Apply and verify

Extract the patch at the TraceGuard project root, merging folders and replacing the three backend/frontend files when prompted.

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_task81_shadow_correlation.py tests/test_task79_shadow_monitoring.py -q
```

Rebuild the API using the existing Task 72 Compose override:

```powershell
docker compose -f .\docker-compose.yml -f .\docker-compose.task72.override.yml config --quiet
docker compose -f .\docker-compose.yml -f .\docker-compose.task72.override.yml up -d --build traceguard-api
```

Build the frontend:

```powershell
cd .\frontend
npm run build
```

Verify:

```powershell
Invoke-RestMethod http://localhost:8000/api/v1/shadow/snapshots/monitor/episodes/stats | ConvertTo-Json -Depth 5
Invoke-RestMethod "http://localhost:8000/api/v1/shadow/snapshots/monitor/episodes?limit=20" | ConvertTo-Json -Depth 8
```

New episodes are created from findings generated after Task 81 is deployed. Existing findings are not retroactively backfilled.
