
import pandas as pd

from ml_engine.inference.intelligence_engine import (
    TraceGuardIntelligenceEngine,
)


def main():
    dataset_path = "data/processed/traceguard_dataset.csv"
    df = pd.read_csv(dataset_path)

    engine = TraceGuardIntelligenceEngine()

    scenarios = [
        "normal",
        "payment_latency",
        "auth_cpu_spike",
        "network_degradation",
        "database_failure",
        "database_saturation",
    ]

    for scenario in scenarios:
        sample = df[df["scenario"] == scenario].iloc[0]

        telemetry = {
            "cpu_percent": float(sample["cpu_percent"]),
            "memory_percent": float(sample["memory_percent"]),
            "latency_ms": float(sample["latency_ms"]),
            "error_rate": float(sample["error_rate"]),
            "request_rate": float(sample["request_rate"]),
            "service_name": sample["service_name"],
        }

        result = engine.analyze(telemetry)

        print("\n" + "=" * 55)
        print(f"ACTUAL SCENARIO: {scenario}")
        print("=" * 55)

        print(f"Assessment: {result['assessment']}")
        print(f"Anomaly: {result['anomaly_status']}")
        print(f"Anomaly score: {result['anomaly_score']}")
        print(f"Predicted scenario: {result['predicted_scenario']}")
        print(
            "Classification confidence: "
            f"{result['classification_confidence']:.2%}"
        )

        print("\nTop predictions:")

        for prediction in result["top_predictions"]:
            print(
                f"  {prediction['scenario']}: "
                f"{prediction['probability']:.2%}"
            )


if __name__ == "__main__":
    main()
