# Task 58 — Event-level label audit and feature engineering

## Why this task exists

The processed CSV's `scenario` field is a **scenario-run/context label** copied to every service row generated during that simulation. It is not necessarily the condition of the individual service represented by a row. For example, during an auth CPU spike, the auth-service row is degraded while the other three services remain healthy. Treating all four rows as `auth_cpu_spike` creates incorrect per-service training labels.

The historical dataset audit found 789 healthy service rows inside fault-scenario runs. They were previously assigned the run's fault label. The corrected label rule is:

- `status == healthy` -> `event_scenario = normal`
- `status in {degraded, down}` -> `event_scenario = scenario_context`
- `is_anomaly = 0` for healthy; `1` otherwise

The source `scenario` column is preserved as `scenario_context`. The original processed CSV and deployed model artifacts are not overwritten.

## Simulator correction

The old simulator had payment-latency, auth-CPU-spike, and network-degradation branches nested inside the database-saturation branch. Those branches were unreachable for their own scenario values. The replacement `simulator/run.py` restores the intended top-level scenario branches and adds downstream degradation for database saturation.

## New workflow

From the project root, with the virtual environment active:

```powershell
python -m pytest tests/test_simulator_scenarios.py -q
python -m ml_engine.preprocessing.prepare_event_level_dataset
python -m ml_engine.evaluation.run_task58_feature_experiments
```

Generated data and reports:

- `data/processed/traceguard_event_level_dataset.csv`
- `reports/task58/label_audit.json`
- `reports/task58/label_context_vs_event_scenario.csv`
- classifier and anomaly holdout reports
- non-deployed candidates in `reports/task58/candidates/`

## Evaluation design

Rows are split 60/20/20 chronologically within each `scenario_context`. Rows with the same timestamp are kept in the same partition. Classifier selection uses validation macro-F1. Isolation Forest contamination is selected using validation balanced accuracy. The final holdout is only used after selection.

The classifier compares the existing raw numeric/service feature set against six causal derived features:

- log1p latency
- log1p request rate
- estimated error requests per second (`error_rate * request_rate`)
- mean CPU/memory pressure
- CPU-memory gap
- latency-error interaction

`status`, `scenario_context`, `host`, `event_scenario`, and `is_anomaly` are never model input features. `status` is used only to derive ground-truth labels.

The Isolation Forest is fitted on healthy training-fold service observations, including healthy peers from fault runs. Its contamination values are compared on validation; the selected detector is then tested on the held-out fold. The candidate artifacts are research outputs, not deployment replacements.

## Important comparability note

Task 56/57 used the old run-context target for per-row prediction. Task 58 corrects the target to per-service event diagnosis. Therefore, Task 58 metrics answer a more appropriate question but are **not directly comparable** with Task 56/57 headline scores.

All current labels remain synthetic simulator-derived labels. These results must not be described as production-validated performance.
