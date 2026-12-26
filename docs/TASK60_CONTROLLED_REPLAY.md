# TraceGuard Task 60 — Controlled Scenario Replay and Threshold Calibration

## Purpose

Generate deterministic multi-run synthetic telemetry from the existing simulator,
keep complete replay runs together across train/validation/holdout, compare raw
and engineered classifiers, and calibrate an Isolation Forest score threshold
using validation-normal records only.

## Files

- `ml_engine/evaluation/run_task60_controlled_replay.py`
- `tests/test_task60_controlled_replay.py`

## Install

Merge the package folders into the TraceGuard project root. These are new files;
no existing source, deployed model, database, simulator, or frontend file is replaced.

## Run tests

```powershell
python -m pytest tests/test_task60_controlled_replay.py -q
```

## Run controlled replay and evaluation

```powershell
python -m ml_engine.evaluation.run_task60_controlled_replay
```

Defaults: 30 independent runs per scenario, 20 four-service steps per run, seed 42.
This produces 14,400 event rows. Run counts and step counts can be changed for a
smaller smoke test:

```powershell
python -m ml_engine.evaluation.run_task60_controlled_replay --runs-per-scenario 10 --steps-per-run 5
```

## Output

`reports/task60/` contains:

- `controlled_replay_dataset.csv`
- `split_manifest.json`
- classifier validation comparison, holdout report, confusion matrix and predictions
- anomaly threshold calibration grid, holdout comparison, per-scenario recall and predictions
- `task60_summary.json`
- `candidates/task60_event_classifier_candidate.joblib`
- `candidates/task60_anomaly_detector_candidate.joblib`

## Method

The generator calls the existing `simulator.run.generate_event` function offline.
It does not submit data to FastAPI. Every run gets a reproducible seed and a unique
`run_id`; all four service records in a step share one timestamp. Service-event
labels follow the Task 58 policy: healthy records are `normal`; degraded records
inherit their run's scenario context. `status` is never included as a model input.

Train/validation/holdout are split 60/20/20 by complete run within each scenario
context. The classifier compares raw and engineered feature pipelines and selects
on validation macro-F1. The Isolation Forest is fitted on training-normal records.
Candidate score cut-offs are calibrated using validation-normal scores across a
predeclared false-positive-rate grid, then selected by validation balanced accuracy.
The untouched holdout is used only for final reporting. A contamination-0.25
reference detector is fitted on the same training-normal records for comparison.

## Safety

The script is offline. It does not call the API, write to SQLite, modify production
inference, alter alerts, or overwrite `models/*.joblib`. Candidate artifacts are
stored only under `reports/task60/candidates/`.

## Limitations

These are synthetic replay metrics. They measure the simulator's generated
feature ranges and labels, not real production incidents or independently
adjudicated ground truth. More independent simulator runs improve reproducibility
but do not replace validation against real operational telemetry.
