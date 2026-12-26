# TraceGuard — Task 57: ML Model Optimization

## Purpose

Run controlled optimization experiments for the scenario classifier and anomaly detector. The deployed artifacts in `models/` are never overwritten. All candidate artifacts and reports are written to `reports/task57/`.

## Run

From the TraceGuard project root, using the project virtual environment:

```powershell
python -m ml_engine.evaluation.run_model_optimization
```

Use the same scikit-learn version used to serialize the deployed classifier. The script deliberately stops if loading the deployed classifier raises a scikit-learn `InconsistentVersionWarning`.

## Evaluation design

Each scenario is independently sorted by timestamp and split chronologically into 60% training, 20% validation, and 20% final holdout.

### Scenario classifier

- Uses the exact inference feature schema: `cpu_percent`, `memory_percent`, `latency_ms`, `error_rate`, `request_rate`, and `service_name`.
- Keeps the existing `ColumnTransformer` preprocessing strategy: one-hot encode `service_name` and pass numeric features through.
- Compares Random Forest configurations and Extra Trees candidates.
- Selects hyperparameters using macro-F1 on the middle validation fold.
- Refits the selected configuration on the first 80% and compares it with the deployed classifier on the final 20% holdout.

### Isolation Forest

- Fits only on `scenario == normal` and `status == healthy` records.
- Compares contamination values 0.05, 0.10, 0.15, 0.20, and 0.25 on the middle validation fold.
- Selects contamination using validation balanced accuracy, with F1 and normal specificity as tie-breakers.
- Refits the selected candidate and a 0.25 evaluation baseline on the same first-80%-normal fold, then compares them on the final 20% of every scenario.
- Reports per-scenario anomaly recall and normal specificity. Precision and accuracy must be interpreted in the context of the holdout's anomaly prevalence.

## Outputs

`reports/task57/` contains:

- `classifier_validation_search.csv`
- `classifier_optimization_comparison.json`
- `classifier_candidate_classification_report.csv`
- `classifier_candidate_confusion_matrix.csv`
- `classifier_holdout_predictions.csv`
- `anomaly_validation_search.csv`
- `anomaly_optimization_comparison.json`
- `anomaly_candidate_recall_by_scenario.csv`
- `anomaly_holdout_predictions.csv`
- `task57_summary.json`
- `candidates/scenario_classifier_candidate.joblib`
- `candidates/anomaly_detector_candidate.joblib`

## Promotion policy

Candidate files are research artifacts only. They are not automatically copied to `models/`. Promote a candidate only after reviewing the final holdout against the baseline, checking per-class/per-scenario regressions, and recording the decision. The dataset contains synthetic scenario labels; results are not production performance claims.

## Limitations

- The dataset is small and synthetic.
- The per-scenario temporal split reduces random mixing but observations from the same generated scenario period may remain correlated.
- Hyperparameter selection uses a single chronological validation fold; follow-on studies should use repeated or rolling-origin validation if more independently generated runs become available.
- `predict_proba` outputs are not calibrated confidence estimates unless separately calibrated.
