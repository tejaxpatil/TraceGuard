# Task 68 — Cross-Service Candidate Robustness and Readiness

## Objective

Check whether the Task 67 cross-service classifier's unusually strong simulator result persists across additional random seeds and controlled telemetry perturbations. Also quantify the operational limitation of requiring a complete, timestamp-aligned four-service snapshot.

## What this task does

- Loads the frozen Task 60 classifier and Task 67 cross-service candidate.
- Generates five additional controlled replay datasets using distinct seeds.
- Uses run-disjoint holdouts for each seed and compares both frozen models on the same holdout.
- Tests the Task 67 candidate with 5%, 10%, and 20% multiplicative telemetry noise.
- Applies the existing Task 61 normal-profile drift definition to normal-labelled records only.
- Tests missing-peer and one-second peer timestamp-skew cases. The current feature builder is expected to reject incomplete/misaligned snapshots; these are counted as abstentions rather than silently imputed.
- Writes CSV and JSON reports under `reports/task68/`.

## Important boundaries

This is an offline evaluation only. It does not train, tune, overwrite, or promote any model. It does not call FastAPI, access SQLite, or modify production inference. All labels remain simulator-generated and the five seeds remain within the same simulator family; this does not establish real-world production accuracy.

The strict four-service requirement is a known deployment limitation. A future integration must implement an explicit time-window join, freshness policy, and missing-peer behavior before this candidate can be used against live telemetry.

## Apply and run

Extract the patch into the existing TraceGuard project root, preserving folders. Then run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_task68_cross_service_robustness.py -q
.\.venv\Scripts\python.exe -m ml_engine.evaluation.evaluate_task68_cross_service_robustness
```

Expected outputs: `reports/task68/task68_summary.json`, `multi_seed_metrics.csv`, and `stress_metrics.csv`.
