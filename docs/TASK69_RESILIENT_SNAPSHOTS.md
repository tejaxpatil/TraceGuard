# Task 69 — Missing-aware cross-service snapshots

## Objective

Improve Task 67's strict cross-service feature path so that a snapshot with one
missing peer or bounded timestamp skew can still be evaluated. This is an
experimental offline candidate; it does not change production or Task 67.

## Design

- Snapshot identity remains `(run_id, step_index)`.
- Three of four expected services are required at minimum.
- A maximum timestamp span of 1.25 seconds is accepted and emitted as a feature.
- Peer aggregates use only observed peers.
- Missing-service flags, service coverage and peer count are explicit model inputs.
- No synthetic service rows or telemetry values are created.
- Training augmentation is applied only to the train+validation runs. The holdout
  runs remain untouched.

## Run

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_task69_resilient_snapshots.py -q
.\.venv\Scripts\python.exe -m ml_engine.evaluation.evaluate_task69_resilient_snapshots
```

## Outputs

`reports/task69/` contains the summary, full-holdout predictions, robustness
condition metrics, rejection-policy checks and the experimental candidate.

## Safety and interpretation

The script requires scikit-learn 1.9.1, compares Task 67 on complete snapshots,
trains a separate Task 69 candidate using only train+validation runs, and tests
it on run-disjoint holdout conditions. The candidate is not loaded by FastAPI,
not promoted, and not substituted for Task 60 or Task 67. Labels remain
simulator-generated. For missing services, the absent service itself has no
prediction because no telemetry record exists. Snapshots with fewer than three
services or timestamp span above 1.25 seconds are rejected explicitly.
