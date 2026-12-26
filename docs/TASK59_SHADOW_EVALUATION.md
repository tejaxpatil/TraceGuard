# Task 59 — Candidate Shadow Evaluation

## Purpose

Validate that the Task 58 candidate artifacts load and accept the same raw per-service telemetry shape used by TraceGuard. Run the candidates beside the deployed inference engine over recent stored telemetry without changing production decisions.

## Required candidate artifacts

- `reports/task58/candidates/event_scenario_classifier_candidate.joblib`
- `reports/task58/candidates/event_anomaly_detector_candidate.joblib`

## Run

From the TraceGuard project root with the project virtual environment activated:

```powershell
python -m pytest tests/test_task59_shadow_evaluation.py -q
python -m ml_engine.evaluation.run_shadow_evaluation
```

Optional environment variables:

```powershell
$env:TRACEGUARD_API_URL = "http://localhost:8000"
$env:TRACEGUARD_SHADOW_LIMIT = "1000"
```

The API must be running and contain telemetry. The script reads `GET /api/v1/telemetry` and writes only these reports:

- `reports/task59/shadow_predictions.csv`
- `reports/task59/shadow_summary.json`

## What is compared

- The deployed intelligence engine and Task 58 candidate models are run against the same stored events.
- Anomaly predictions from both paths are compared. Where `status` is one of `healthy`, `degraded`, or `down`, `status != healthy` is used as a reference label for descriptive metrics. `status` is not passed to either model.
- Candidate classifier predictions are compared with the deployed classifier for disagreement analysis only. The legacy classifier was trained against scenario-context labels, while the candidate classifier predicts per-service event labels. Therefore, classifier disagreement is not an accuracy measure and must not be interpreted as candidate failure or success.

## Safety guarantees

This is a one-time offline replay/shadow report, not continuous serving. It does not:

- replace or modify files under `models/`;
- modify `TraceGuardIntelligenceEngine` or API routes;
- change alert decisions or incidents;
- write to SQLite;
- promote a candidate model.

Candidate deployment requires a separate decision after reviewing these reports and completing compatibility tests.

## Interpretation cautions

Current stored telemetry may be synthetic or simulator-generated. `status` is a project reference label, not independently verified production ground truth. Use these metrics as a shadow compatibility and reference-label comparison, not a production performance claim.
