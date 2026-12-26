# TraceGuard Task 61 — Robustness, Generalization and Live Observability

## Purpose

Task 61 tests whether the Task 60 candidate models remain useful across new simulator seeds, changes in fault severity, measurement noise, and benign normal-baseline drift. It does not change the deployed inference engine or deployed model artifacts.

All ML performance labels in this task are derived from the synthetic simulator's service-event `status`. Treat results as synthetic robustness evidence, not production ground truth.

## Prerequisites

- Complete Task 60 and retain its candidate files under `reports/task60/candidates/`.
- Retain `reports/task60/task60_summary.json` (the calibrated candidate threshold is read from it).
- Keep the deployed anomaly model at `models/anomaly_detector.joblib`.
- Use the project's activated `.venv` and scikit-learn version 1.9.1.

## Install

Extract the package into the project root and merge the folders. All files are additions; no existing source files are replaced.

## 1. Unit tests

```powershell
python -m pytest tests/test_task61_robustness.py -q
```

These tests exercise the perturbation helpers and metrics without making network calls or touching the application database.

## 2. Read-only live observability check

Keep Docker, FastAPI, and the four service processes running. Run:

```powershell
python .\scripts\check_task61_live_observability.py
```

It checks FastAPI `/health`, all four configured Prometheus scrape jobs, and Jaeger's `/api/services` endpoint. It does not submit telemetry or alter SQLite.

## 3. Generate visible service traffic (optional, recommended)

To create a small amount of real service-to-service traffic and populate Prometheus counters/Jaeger traces:

```powershell
python .\scripts\run_task61_order_smoke.py --count 5
```

This sends five demo orders to `order-service` on port 8004. Each successful order calls auth, payment, and database services. These requests produce application metrics and distributed traces. The downstream database microservice keeps demo order records in its in-memory list; this script does not call TraceGuard's telemetry API or write the project's SQLite database. The script uses the demo bearer token already expected by the Auth Service.

After the requests, check Prometheus targets, query `traceguard_http_requests_total`, and search Jaeger for `order-service` traces. The `GET /metrics` scrapes themselves are excluded from application request counters.

## 4. Offline robustness experiment

```powershell
python -m ml_engine.evaluation.run_task61_robustness
```

Default new seeds: `101, 2025, 4096, 8191, 16384`. Seed 42 is reserved for Task 60 candidate training and is deliberately excluded. Each seed is independently generated and split by complete run. The Task 60 candidate models remain fixed.

Experiments:

- Multi-seed repeatability on unseen run IDs.
- Fault severity: 0.35, 0.65, and 1.00 strength relative to service-specific normal training centres.
- Gaussian measurement noise at 0.05, 0.10, and 0.20 of the training-normal standard deviation.
- Benign normal drift applied only to healthy rows (CPU +6, memory +4, latency ×1.25, error rate +0.005, request rate ×1.10).
- Anomaly threshold sensitivity, calibrated on each seed's validation-normal data and evaluated on that seed's holdout.
- Per-scenario anomaly recall.

The deployed Isolation Forest is evaluated alongside the Task 60 calibrated candidate. The Task 60 event classifier is evaluated against per-service event labels; the older deployed classifier has different scenario-context label semantics and is not treated as a directly comparable classifier.

## Outputs

Created under `reports/task61/`:

- `multi_seed_metrics.csv`
- `threshold_sensitivity.csv`
- `severity_robustness.csv`
- `noise_robustness.csv`
- `normal_drift_robustness.csv`
- `per_scenario_recall.csv`
- `task61_summary.json`

## Safety and interpretation

- The offline experiment makes no FastAPI requests and writes no SQLite data.
- It does not replace files under `models/` and does not change production inference or alert decisions.
- The optional order smoke test creates only a small number of in-memory demo orders in the database microservice; it does not call `/api/v1/telemetry`.
- Model candidates are not promoted by this task. A separate review is required before any integration or deployment decision.
- Metrics describe the simulator and controlled shifts. They are not claims about real production workloads.
