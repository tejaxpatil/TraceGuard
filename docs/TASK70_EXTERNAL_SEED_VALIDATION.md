# Task 70 — Independent-Seed Validation of Frozen Cross-Service Candidates

## Objective
Evaluate the frozen Task 67 strict cross-service candidate and Task 69 resilient cross-service candidate on five simulator seeds that were not used to train either candidate. The purpose is to assess whether the Task 69 resilience results repeat across independent generator seeds.

## Evaluation design
- Seeds: 20261701–20261705.
- 30 independent runs per scenario, 20 snapshots per run, four services.
- Each seed produces 14,400 service-event rows across six simulator scenarios.
- The Task 67 candidate is evaluated on complete aligned snapshots only.
- The Task 69 candidate is evaluated on complete snapshots, one missing peer, one peer skewed by one second, and one missing peer plus one-second skew.
- Task 69's existing minimum coverage (three services) and maximum timestamp span (1.25 seconds) are retained.
- Candidate files are loaded read-only. SHA-256 hashes are checked before and after evaluation.

## Run

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_task70_external_seed_validation.py -q
.\.venv\Scripts\python.exe -m ml_engine.evaluation.evaluate_task70_external_seed_validation
```

## Outputs

- `reports/task70/task70_summary.json`
- `reports/task70/task70_external_seed_metrics.csv`
- `reports/task70/task70_aggregate_metrics.csv`

## Guardrails and interpretation
This task performs no model fitting, promotion, API calls, or SQLite access. It does not modify production, Task 60, Task 67, or Task 69 artifacts. A missing service has no fabricated telemetry row: metrics are calculated only on observed service-event rows. Task 67 is not scored on missing or skewed snapshots because its contract requires exactly four aligned services.

Even with seeds unseen by the candidates, the experiments use the same simulator family and synthetic labels. Results are a stronger simulator-generalization check, not measured production accuracy or a substitute for independently adjudicated incidents. Promotion remains a human decision.
