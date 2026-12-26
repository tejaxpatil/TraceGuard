
from ml_engine.inference.predictor import TraceGuardPredictor
from ml_engine.inference.anomaly_predictor import (
    TraceGuardAnomalyDetector,
)


class TraceGuardIntelligenceEngine:

    def __init__(self):
        self.scenario_classifier = TraceGuardPredictor()
        self.anomaly_detector = TraceGuardAnomalyDetector()

    def analyze(self, telemetry: dict) -> dict:

        anomaly_result = self.anomaly_detector.predict(telemetry)
        scenario_result = self.scenario_classifier.predict(telemetry)

        is_anomaly = anomaly_result["is_anomaly"]
        confidence = scenario_result["confidence"]

        if confidence >= 0.80:
            confidence_level = "high"
        elif confidence >= 0.60:
            confidence_level = "moderate"
        else:
            confidence_level = "low"

        assessment = (
            "Potential anomaly detected"
            if is_anomaly
            else "No anomaly detected"
        )

        return {
            "assessment": assessment,
            "is_anomaly": is_anomaly,
            "anomaly_status": anomaly_result["status"],
            "anomaly_score": anomaly_result["anomaly_score"],
            "predicted_scenario": scenario_result["predicted_scenario"],
            "classification_confidence": confidence,
            "confidence_level": confidence_level,
            "top_predictions": scenario_result["top_predictions"],
            "interpretation": (
                "The predicted scenario is a model estimate, "
                "not a confirmed root cause."
            ),
        }
