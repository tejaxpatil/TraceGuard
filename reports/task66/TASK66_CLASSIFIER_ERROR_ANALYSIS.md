# Task 66 — Candidate Classifier Error Analysis

## Scope

- Holdout records: 2880
- Independent holdout runs: 36
- Candidate correct: 2703
- Candidate errors: 177
- Candidate accuracy: 93.85%
- Errors with top Random Forest probability >= 0.80: 15

## Focus: network_degradation

- Support: 480
- Correct: 370
- Errors: 110
- Recall: 77.0833%

### Error destinations

| Predicted class | Count | Share of focus class |
|---|---:|---:|
| database_saturation | 80 | 16.67% |
| payment_latency | 30 | 6.25% |

### Interpretation cautions

- This is descriptive error analysis of the fixed Task 60 holdout; no model is retrained.
- Feature importance is global tree impurity importance, not causal attribution.
- Classifier probability values are raw Random Forest probabilities and are not asserted to be calibrated.
- Holdout labels are simulator-generated and are not independently adjudicated production ground truth.
- The Task 60 candidate artifact is not promoted or modified.

## Generated files

- `task66_summary.json`
- `candidate_holdout_predictions.csv`
- `candidate_error_pairs.csv`
- `candidate_per_class_metrics.csv`
- `candidate_confidence_summary.csv`
- `network_errors_by_service.csv`
- `network_error_feature_profiles.csv`
- `candidate_feature_importance.csv`

No model, production inference, API, or SQLite state was changed.
