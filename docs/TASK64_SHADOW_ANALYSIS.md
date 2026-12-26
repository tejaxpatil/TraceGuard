# TraceGuard Task 64 — Shadow Evidence Analysis

## Goal

Produce a reproducible, read-only review of the production-versus-shadow inference records accumulated by Task 62. This task helps quantify model divergence, operational latency, inference success, and per-service behaviour before anyone considers a candidate promotion.

## Files

- `ml_engine/evaluation/evaluate_task64_shadow.py` — read-only SQLite analysis and report generator.
- `tests/test_task64_shadow_analysis.py` — test coverage for filtering, agreement calculations, promotion hold, and report outputs.

## Run

From the TraceGuard project root, with the existing virtual environment active:

```powershell
python -m pytest tests/test_task64_shadow_analysis.py -q
python -m ml_engine.evaluation.evaluate_task64_shadow
```

To analyse only the Task 62 controlled replay:

```powershell
python -m ml_engine.evaluation.evaluate_task64_shadow --host task62-controlled-replay
```

Optional arguments:

- `--db-path` selects a SQLite database; default is `data/traceguard.db`.
- `--host` filters by the exact telemetry host saved in the shadow payload.
- `--output-dir` changes the report destination; default is `reports/task64`.
- `--min-observations` changes the operational sample-volume trigger before a larger review is considered; default is 100. This is a workflow threshold, not a statistical sufficiency guarantee.

## Outputs

The command writes three files under `reports/task64/`:

- `task64_shadow_summary.json` — aggregate evidence and promotion-review status.
- `task64_shadow_records.csv` — row-level production/shadow comparisons.
- `TASK64_SHADOW_ANALYSIS.md` — human-readable summary.

## Safety and interpretation

- The SQLite connection is explicitly opened in read-only mode.
- The script does not call FastAPI, insert telemetry, alter alert rules, or change production/shadow model artifacts.
- Scenario and anomaly agreement measure model alignment only; neither is an accuracy metric without independent labels.
- The deployed classifier and Task 60 candidate use different label semantics, so scenario disagreements must be interpreted descriptively.
- Shadow confidence is a model score, not a calibrated probability.
- Automatic model promotion is always disabled. A larger sample is necessary but not sufficient; independent adjudicated labels and a separate human review are still required. The default 100-record trigger is an operational review threshold, not a statistical validity claim.
- Synthetic replay evidence must not be presented as real production accuracy.
