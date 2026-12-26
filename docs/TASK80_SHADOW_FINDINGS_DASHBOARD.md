# Task 80 — Shadow Findings Dashboard

## Scope
Adds a read-only operational view and lifecycle controls for Task 79 shadow-only findings inside the existing Snapshot Monitor section.

## API integration
- `GET /api/v1/shadow/snapshots/monitor/status`
- `GET /api/v1/shadow/snapshots/monitor/stats`
- `GET /api/v1/shadow/snapshots/monitor/alerts`
- `POST /api/v1/shadow/snapshots/monitor/alerts/{id}/acknowledge`
- `POST /api/v1/shadow/snapshots/monitor/alerts/{id}/resolve`

The UI refreshes these resources every 10 seconds and supports status/severity filtering. Acknowledge and resolve affect only the separate shadow-monitor findings table. They do not alter production alerts or incidents.

## Empty-state behaviour
Existing snapshot history is not backfilled by Task 79. When no findings exist, the page explains that new snapshots processed after monitoring was enabled will generate findings.

## Apply
Extract the patch ZIP directly into the existing TraceGuard project root and merge/replace `frontend/src/App.tsx`. No backend, database, model, Docker, or dependency changes are required.

## Verify
Run from `frontend`: `npm run build`. Then open the Snapshot Monitor section and verify the status, counters, filters, findings list, and acknowledge/resolve actions.
