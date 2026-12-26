# TraceGuard Task 78 — Snapshot Shadow Operations Dashboard

## Scope
Frontend-only addition to the existing Shadow Models dashboard. Adds a `Snapshot Monitor` navigation section consuming the existing Task 72–77 APIs:

- `GET /api/v1/shadow/snapshots/status`
- `GET /api/v1/shadow/snapshots/stats`
- `GET /api/v1/shadow/snapshots/results?limit=50&offset=0&status=...`

The page refreshes every 10 seconds and supports outcome filtering and per-snapshot expansion to view service predictions. It does not submit snapshots or modify backend/model/production state.

## Apply
Extract this patch directly into the existing TraceGuard project root, merging `frontend/` and `docs/`. Replace `frontend/src/App.tsx` when prompted. No extra wrapper folder is present in the ZIP.

## Validate
From `frontend/`:

```powershell
npm run build
```

Start or refresh the Vite dev server and open `http://localhost:5173/#snapshot-monitor` (or choose Snapshot Monitor in the left navigation).

## Notes
- Dashboard summary cards use persisted aggregate stats from the API.
- Scenario and service distributions are calculated from the latest 50 fetched snapshot records only.
- Confidence is shown as a raw model score, not a calibrated probability.
- The dashboard is read-only and keeps cross-service shadow inference separate from production decisions.
