# TraceGuard Task 56 — ML Model Evaluation

## Run

From the TraceGuard project root, with the project's `.venv` activated:

```powershell
python -m ml_engine.evaluation.run_comprehensive_evaluation
```

No new dependency is introduced. The script uses the project's existing NumPy, pandas, joblib and scikit-learn environment.

## What it evaluates

### Scenario classifier

- Loads `models/scenario_classifier.joblib`.
- Recreates the same per-scenario chronological 80/20 split used by `ml_engine/models/train_classifier.py`.
- Evaluates the later 20% of each scenario using accuracy, macro/weighted precision, recall and F1, per-class precision/recall/F1, and a confusion matrix.
- Compares the saved model against a most-frequent-class baseline fitted on the training labels only.
- Computes permutation importance on the held-out test fold.
- Does not retrain or overwrite the scenario classifier.

### Anomaly detector

- Uses only records labelled `normal` and `healthy` for the training fold.
- Sorts the normal observations chronologically and trains on the first 80%; the later 20% is held out.
- Tests on the held-out normal records plus the labelled synthetic fault records.
- Trains independent evaluation-only Isolation Forest pipelines at contamination values 0.05, 0.10, 0.15, 0.20 and 0.25.
- Reports precision, recall, F1, specificity (normal recall), balanced accuracy, false-positive rate, ROC AUC and average precision.
- Does not modify `models/anomaly_detector.joblib`.

## Output files

The script writes to `reports/task56/`:

- `evaluation_summary.json`
- `classifier_metrics.json`
- `classifier_classification_report.csv`
- `classifier_confusion_matrix.csv`
- `classifier_predictions.csv`
- `classifier_permutation_importance.csv`
- `anomaly_metrics.json`
- `anomaly_classification_report.csv`
- `anomaly_confusion_matrix.csv`
- `anomaly_contamination_comparison.csv`
- `anomaly_predictions.csv`
- `anomaly_recall_by_scenario.csv`

Existing model artifacts and prior reports are not overwritten.

## Interpretation and limitations

The dataset contains synthetic scenarios. These results are reproducible offline holdout metrics, not proof of production performance.

The anomaly test set contains all labelled synthetic fault rows and only the held-out normal fold. Its anomaly prevalence is therefore determined by the dataset composition; precision and accuracy must be interpreted with that prevalence in mind. Specificity, balanced accuracy, ROC AUC and per-scenario recall are included to provide additional context.

The Isolation Forest evaluation fits a fresh model using the same model family and hyperparameters, rather than testing the already-fitted deployed artifact on normal samples it may have seen during training. This avoids reporting an in-sample normal evaluation as a holdout result. The deployed detector remains unchanged.

The scenario classifier's `predict_proba` maximum is reported as a top-class score, not a calibrated confidence probability. Calibration is not tested by this script.
