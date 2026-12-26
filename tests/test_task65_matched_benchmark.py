from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml_engine.evaluation.evaluate_task65_matched_benchmark import (
    _anomaly_metrics,
    _classification_metrics,
    _delta,
)


def test_classification_metrics_perfect_predictions():
    y_true = pd.Series(["normal", "normal", "database_failure", "database_failure"])
    y_pred = np.array(["normal", "normal", "database_failure", "database_failure"])
    overall, per_class = _classification_metrics(y_true, y_pred)
    assert overall["records"] == 4
    assert overall["accuracy"] == 1.0
    assert overall["macro_f1"] == 1.0
    assert len(per_class) == 2


def test_classification_metrics_report_misclassification():
    y_true = pd.Series(["normal", "normal", "database_failure", "database_failure"])
    y_pred = np.array(["normal", "database_failure", "database_failure", "normal"])
    overall, per_class = _classification_metrics(y_true, y_pred)
    assert overall["accuracy"] == 0.5
    assert overall["records"] == 4
    assert {row["class"] for row in per_class} == {"normal", "database_failure"}


def test_anomaly_metrics_confusion_counts_and_specificity():
    actual = np.array([0, 0, 1, 1])
    predicted = np.array([0, 1, 1, 1])
    scores = np.array([0.1, 0.8, 0.7, 0.9])
    metrics = _anomaly_metrics(actual, predicted, scores)
    assert metrics["tn"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 0
    assert metrics["tp"] == 2
    assert metrics["specificity"] == 0.5
    assert metrics["recall"] == 1.0
    assert metrics["roc_auc"] == pytest.approx(0.75)


def test_delta_is_candidate_minus_production():
    result = _delta(
        {"accuracy": 0.9, "roc_auc": None},
        {"accuracy": 0.8, "roc_auc": 0.7},
        ["accuracy", "roc_auc"],
    )
    assert result["accuracy"] == pytest.approx(0.1)
    assert result["roc_auc"] is None


def test_anomaly_metrics_rejects_length_mismatch():
    with pytest.raises(ValueError):
        _anomaly_metrics(np.array([0, 1]), np.array([0]), np.array([0.1, 0.9]))
