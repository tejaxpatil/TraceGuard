# TraceGuard Task 63 — Shadow Model Monitoring Dashboard

## Purpose

Task 63 adds a Shadow Models view to the existing TraceGuard React dashboard. It uses the Task 62 FastAPI endpoints and keeps candidate-model inference separate from the deployed production intelligence and alerting path.

## Dashboard capabilities

- Shows shadow-engine readiness, candidate artifact names, and the calibrated anomaly threshold.
- Displays persisted inference totals, successful and failed runs, overall success rate, and average inference duration.
- Compares production and shadow scenario predictions and anomaly flags for the currently loaded records.
- Shows the distribution of shadow scenario predictions in the loaded successful records.
- Lists the latest shadow inference records, including service, production prediction, candidate prediction, alignment, anomaly result, classifier score, runtime, and timestamp.
- Supports service, inference status, and anomaly-only filters.
- Refreshes automatically every 10 seconds and includes a manual refresh control.

## API dependencies

The dashboard reads the existing Task 62 endpoints:

- `GET /api/v1/shadow/status`
- `GET /api/v1/shadow/stats`
- `GET /api/v1/shadow/results?limit=50&offset=0`

The results endpoint supports `service_name`, `status` (`all`, `success`, or `error`), and `anomaly_only` query parameters. No additional backend routes or database migrations are introduced by Task 63.

## Interpretation and safety

- Shadow predictions are observational only. They do not replace production predictions, evaluate production alert rules, or change incident decisions.
- A production-versus-shadow disagreement means either the predicted scenario or anomaly flag differs. It is not a correctness score.
- Classifier confidence is a model score and should not be treated as a calibrated probability.
- Anomaly scores are model outputs, not probabilities.
- The Task 60 candidate models remain candidate artifacts; Task 63 does not promote or overwrite deployed files under `models/`.
- Synthetic replay observations are useful for integration and behavioural checks, not evidence of production accuracy.

## Run and verify

Start the existing TraceGuard API and frontend using the project's normal development workflow. The Vite proxy forwards `/api` requests to `http://127.0.0.1:8000`.

From `frontend/`:

```powershell
npm install
npm run build
npm run dev
```

The Tailwind Vite plugin and Tailwind CSS are declared as development dependencies because the existing Vite configuration and stylesheet import them.

Open the **Shadow Models** item in the dashboard navigation. A ready state should report both candidate artifact names. After telemetry ingestion, the history and metrics should update on the next refresh cycle.

## Files changed

- `frontend/src/App.tsx` — shadow API types, polling state, navigation item, comparison summaries, filters, and inference history view.
- `frontend/package.json` and `frontend/package-lock.json` — declare the Tailwind v4 Vite plugin and Tailwind CSS used by the existing configuration.
- `README.md` — update the project status and document the shadow API endpoints.
