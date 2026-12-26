# Task 67 — Cross-Service Context Feature Experiment

## Objective

Test whether same-snapshot telemetry from peer services helps distinguish network-wide degradation from localized database saturation and payment latency.

## Why this task follows Task 66

Task 66 found 80 Task 60 holdout records labelled `network_degradation` that were predicted as `database_saturation`, and 30 predicted as `payment_latency`. The errors were concentrated in payment-service and order-service records. Task 67 tests the hypothesis that peer-service telemetry can add useful context.

## Method

- Generate a fresh controlled replay dataset using generator seed `20261267`.
- Use run-isolated 60/20/20 train, validation and holdout splits.
- Compare the frozen Task 60 classifier to a new contextual classifier on the same independent-seed holdout.
- Fit the Task 67 classifier only on the new seed's train and validation runs.
- Create features from aligned `(run_id, step_index)` snapshots containing exactly one record for each of the four services.
- Peer statistics exclude the current service. Snapshot statistics summarize all four services.
- Features use raw numeric telemetry and alignment metadata only. They do not use `status`, `event_scenario`, `scenario_context`, `simulator_scenario`, labels, or future rows.

## Outputs

`reports/task67/` contains the fresh dataset, split manifest, model comparison, holdout predictions, per-service accuracy, contextual feature importances, summary JSON, and a separate Task 67 candidate artifact.

## Important operational boundary

This is an offline experiment. It does not contact FastAPI, read or write SQLite, change the Task 60 candidate, update production model files, or alter deployed inference. The Task 67 model is not automatically promoted.

## Interpretation limits

The labels are simulator-generated, not independently adjudicated production ground truth. The new-seed holdout is independent of the Task 60 replay seed, but comes from the same simulator family. Feature importances are descriptive model diagnostics, not causal attribution. The feature builder currently requires all four services to be present and timestamp-aligned in every snapshot; missing-service fallback is not implemented.

## Run

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_task67_cross_service_context.py -q
.\.venv\Scripts\python.exe -m ml_engine.evaluation.evaluate_task67_cross_service_context
```
