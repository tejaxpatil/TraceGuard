# Task 66 — Candidate Classifier Error Analysis

## Objective

Explain the Task 65 classifier results before attempting another model change. Task 66 analyzes the existing Task 60 candidate's predictions on the exact same run-isolated holdout. It emphasizes the `network_degradation` class because Task 65 showed this class had the candidate's weakest recall.

## Inputs

- `reports/task60/controlled_replay_dataset.csv`
- `reports/task60/split_manifest.json`
- `reports/task60/task60_summary.json`
- `reports/task60/candidates/task60_event_classifier_candidate.joblib`
- Task 65 evaluator module: `ml_engine/evaluation/evaluate_task65_matched_benchmark.py`

## Apply

Extract this patch into the existing TraceGuard project root, preserving the folder structure. It adds only the Task 66 evaluator, tests and this documentation.

## Run

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_task66_classifier_error_analysis.py -q
.\.venv\Scripts\python.exe -m ml_engine.evaluation.analyze_task66_classifier_errors
```

## Outputs

Generated under `reports/task66/`:

- `task66_summary.json`
- `TASK66_CLASSIFIER_ERROR_ANALYSIS.md`
- `candidate_holdout_predictions.csv`
- `candidate_error_pairs.csv`
- `candidate_per_class_metrics.csv`
- `candidate_confidence_summary.csv`
- `network_errors_by_service.csv`
- `network_error_feature_profiles.csv`
- `candidate_feature_importance.csv`

## Safety and interpretation

- Offline, read-only analysis. No model training or promotion.
- No API calls or SQLite access.
- No candidate or production model artifacts are changed.
- Feature importances are global tree impurity importance, not causal explanations.
- Random Forest class probabilities are descriptive and are not claimed to be calibrated.
- Holdout labels are simulator-generated, not independently adjudicated production ground truth.
