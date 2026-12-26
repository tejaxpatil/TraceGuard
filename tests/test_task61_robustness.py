import numpy as np
import pandas as pd
import pytest

from ml_engine.evaluation.run_task61_robustness import (
    DEFAULT_SEEDS,
    RAW_NUMERIC_FEATURES,
    anomaly_metrics,
    apply_noise,
    apply_normal_drift,
    apply_severity,
)


def sample_frame():
    return pd.DataFrame([
        {
            "service_name": "auth-service",
            "cpu_percent": 90.0,
            "memory_percent": 60.0,
            "latency_ms": 500.0,
            "error_rate": 0.10,
            "request_rate": 50.0,
            "is_anomaly": 1,
            "event_scenario": "auth_cpu_spike",
        },
        {
            "service_name": "auth-service",
            "cpu_percent": 30.0,
            "memory_percent": 40.0,
            "latency_ms": 50.0,
            "error_rate": 0.01,
            "request_rate": 60.0,
            "is_anomaly": 0,
            "event_scenario": "normal",
        },
    ])


def test_default_seeds_are_new_and_exclude_task60_seed():
    assert len(DEFAULT_SEEDS) >= 3
    assert 42 not in DEFAULT_SEEDS
    assert len(set(DEFAULT_SEEDS)) == len(DEFAULT_SEEDS)


def test_apply_severity_only_changes_fault_rows_and_moves_toward_normal():
    frame = sample_frame()
    centre = pd.DataFrame(
        [[20.0, 35.0, 40.0, 0.005, 55.0]],
        index=["auth-service"],
        columns=RAW_NUMERIC_FEATURES,
    )
    result = apply_severity(frame, centre, 0.5)
    assert result.loc[0, "cpu_percent"] == pytest.approx(55.0)
    assert result.loc[0, "latency_ms"] == pytest.approx(270.0)
    assert result.loc[1, RAW_NUMERIC_FEATURES].equals(frame.loc[1, RAW_NUMERIC_FEATURES])
    assert result["is_anomaly"].tolist() == frame["is_anomaly"].tolist()


def test_apply_severity_rejects_invalid_strength():
    frame = sample_frame()
    centre = pd.DataFrame(
        [[20, 35, 40, 0.005, 55]], index=["auth-service"], columns=RAW_NUMERIC_FEATURES
    )
    with pytest.raises(ValueError):
        apply_severity(frame, centre, 0)


def test_noise_is_reproducible_and_respects_feature_bounds():
    frame = sample_frame()
    std = pd.Series({feature: 100.0 for feature in RAW_NUMERIC_FEATURES})
    first = apply_noise(frame, std, 0.20, seed=123)
    second = apply_noise(frame, std, 0.20, seed=123)
    pd.testing.assert_frame_equal(first, second)
    assert first["cpu_percent"].between(0, 100).all()
    assert first["memory_percent"].between(0, 100).all()
    assert first["error_rate"].between(0, 1).all()
    assert (first["latency_ms"] >= 0).all()
    assert (first["request_rate"] >= 0).all()


def test_normal_drift_changes_only_healthy_rows():
    frame = sample_frame()
    result = apply_normal_drift(frame)
    assert result.loc[1, "cpu_percent"] == pytest.approx(frame.loc[1, "cpu_percent"] + 6)
    assert result.loc[1, "latency_ms"] == pytest.approx(frame.loc[1, "latency_ms"] * 1.25)
    pd.testing.assert_series_equal(
        result.loc[0, RAW_NUMERIC_FEATURES], frame.loc[0, RAW_NUMERIC_FEATURES]
    )


def test_anomaly_metrics_confusion_counts():
    metrics = anomaly_metrics(
        np.array([0, 0, 1, 1]),
        np.array([0, 1, 1, 1]),
        np.array([0.1, 0.8, 0.7, 0.9]),
    )
    assert metrics["tn"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 0
    assert metrics["tp"] == 2
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["specificity"] == pytest.approx(0.5)
