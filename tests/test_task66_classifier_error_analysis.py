from __future__ import annotations

import numpy as np
import pandas as pd

from ml_engine.evaluation.analyze_task66_classifier_errors import (
    _confidence_summary,
    _error_pairs,
    _network_error_profiles,
    _prediction_frame,
)


class DummyClassifier:
    classes_ = np.array(["database_saturation", "network_degradation", "normal"])

    def predict(self, frame):
        return np.array(["normal", "database_saturation", "network_degradation"])

    def predict_proba(self, frame):
        return np.array([
            [0.05, 0.05, 0.90],
            [0.80, 0.15, 0.05],
            [0.10, 0.80, 0.10],
        ])


def _sample_holdout():
    return pd.DataFrame({
        "timestamp": ["t1", "t2", "t3"],
        "run_id": ["r1", "r2", "r3"],
        "scenario_context": ["normal", "network_degradation", "network_degradation"],
        "simulator_scenario": ["none", "network_degradation", "network_degradation"],
        "service_name": ["auth-service", "database-service", "order-service"],
        "event_scenario": ["normal", "network_degradation", "network_degradation"],
        "cpu_percent": [20.0, 40.0, 45.0],
        "memory_percent": [35.0, 60.0, 62.0],
        "latency_ms": [40.0, 900.0, 750.0],
        "error_rate": [0.001, 0.10, 0.08],
        "request_rate": [50.0, 20.0, 25.0],
    })


def test_prediction_frame_adds_top_two_probabilities_and_correctness():
    result = _prediction_frame(_sample_holdout(), DummyClassifier())
    assert len(result) == 3
    assert result["is_correct"].tolist() == [True, False, True]
    assert result["top_prediction"].tolist() == ["normal", "database_saturation", "network_degradation"]
    assert result.loc[1, "top_probability"] == 0.80
    assert result.loc[1, "second_prediction"] == "network_degradation"
    assert result.loc[1, "probability_margin"] == 0.65


def test_error_pairs_counts_and_actual_class_percent():
    result = _prediction_frame(_sample_holdout(), DummyClassifier())
    pairs = _error_pairs(result)
    assert len(pairs) == 1
    row = pairs.iloc[0]
    assert row["actual_scenario"] == "network_degradation"
    assert row["predicted_scenario"] == "database_saturation"
    assert row["count"] == 1
    assert row["actual_class_error_percent"] == 50.0


def test_network_profiles_split_by_predicted_class_and_service():
    result = _prediction_frame(_sample_holdout(), DummyClassifier())
    by_service, profiles = _network_error_profiles(result)
    assert len(by_service) == 2
    assert len(profiles) == 2
    assert set(profiles["service_name"]) == {"database-service", "order-service"}
    assert profiles["records"].sum() == 2


def test_confidence_summary_separates_correct_and_incorrect_predictions():
    result = _prediction_frame(_sample_holdout(), DummyClassifier())
    summary = _confidence_summary(result)
    assert set(summary["prediction_correct"]) == {True, False}
    assert summary["records"].sum() == 3


def test_feature_importance_reads_pipeline_feature_names_and_scores():
    from ml_engine.evaluation.analyze_task66_classifier_errors import _feature_importance

    class FakePreprocessor:
        def get_feature_names_out(self):
            return np.array(["numeric__latency_ms", "numeric__error_rate"])

    class FakeForest:
        feature_importances_ = np.array([0.7, 0.3])

    class FakeSteps(dict):
        pass

    class FakePipeline:
        named_steps = FakeSteps({
            "preprocessing": FakePreprocessor(),
            "classifier": FakeForest(),
        })

    result = _feature_importance(FakePipeline())
    assert result.iloc[0]["feature"] == "numeric__latency_ms"
    assert result.iloc[0]["importance"] == 0.7
