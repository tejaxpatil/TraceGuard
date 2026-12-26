from ml_engine.evaluation.run_shadow_evaluation import binary_metrics, finite_event_frame


def test_binary_metrics_returns_expected_confusion_counts():
    result = binary_metrics([0, 0, 1, 1], [0, 1, 1, 1], [0.1, 0.8, 0.7, 0.9])
    assert result["tn"] == 1
    assert result["fp"] == 1
    assert result["fn"] == 0
    assert result["tp"] == 2
    assert result["balanced_accuracy"] == 0.75
    assert result["roc_auc"] is not None


def test_finite_event_frame_preserves_inference_feature_schema():
    event = {
        "service_name": "auth-service",
        "cpu_percent": 80,
        "memory_percent": 60,
        "latency_ms": 200,
        "error_rate": 0.1,
        "request_rate": 30,
    }
    classifier_frame, anomaly_frame = finite_event_frame(event)
    assert list(classifier_frame.columns) == [
        "cpu_percent", "memory_percent", "latency_ms", "error_rate", "request_rate", "service_name"
    ]
    assert list(anomaly_frame.columns) == [
        "cpu_percent", "memory_percent", "latency_ms", "error_rate", "request_rate"
    ]


def test_finite_event_frame_rejects_non_finite_values():
    event = {
        "service_name": "auth-service",
        "cpu_percent": float("nan"),
        "memory_percent": 60,
        "latency_ms": 200,
        "error_rate": 0.1,
        "request_rate": 30,
    }
    try:
        finite_event_frame(event)
    except ValueError as exc:
        assert "not finite" in str(exc)
    else:
        raise AssertionError("Expected non-finite telemetry to be rejected")
