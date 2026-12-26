from __future__ import annotations

import numpy as np
import pandas as pd

from ml_engine.evaluation import evaluate_task69_resilient_snapshots as task69


class RecordingModel:
    def __init__(self):
        self.received = None

    def predict(self, frame):
        self.received = frame
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("predict must receive a pandas DataFrame")
        return np.array(["normal"] * len(frame), dtype=object)


def test_task69_prediction_unpacks_feature_builder_tuple(monkeypatch):
    features = pd.DataFrame({"service_name": ["auth-service", "order-service"], "feature": [1.0, 2.0]})
    monkeypatch.setattr(task69, "_build_task69_model_frame", lambda _frame: (features, ["feature"]))
    model = RecordingModel()

    predictions = task69._predict_task69(model, pd.DataFrame({"unused": [1, 2]}))

    assert isinstance(model.received, pd.DataFrame)
    pd.testing.assert_frame_equal(model.received, features)
    assert predictions.tolist() == ["normal", "normal"]


def test_task69_prediction_preserves_row_count(monkeypatch):
    features = pd.DataFrame({"feature": [1.0, 2.0, 3.0]})
    monkeypatch.setattr(task69, "_build_task69_model_frame", lambda _frame: (features, ["feature"]))
    model = RecordingModel()

    predictions = task69._predict_task69(model, pd.DataFrame(index=range(3)))

    assert len(predictions) == 3
