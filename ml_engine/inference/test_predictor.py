
import pandas as pd

from ml_engine.inference.predictor import TraceGuardPredictor


def main():
    dataset_path = "data/processed/traceguard_dataset.csv"

    df = pd.read_csv(dataset_path)

    predictor = TraceGuardPredictor()

    # Test one actual telemetry record from each scenario
    for scenario in sorted(df["scenario"].unique()):
        sample = df[df["scenario"] == scenario].iloc[0]

        telemetry = {
            "cpu_percent": float(sample["cpu_percent"]),
            "memory_percent": float(sample["memory_percent"]),
            "latency_ms": float(sample["latency_ms"]),
            "error_rate": float(sample["error_rate"]),
            "request_rate": float(sample["request_rate"]),
            "service_name": sample["service_name"],
        }

        result = predictor.predict(telemetry)

        print(f"\nActual scenario: {scenario}")
        print(f"Predicted: {result['predicted_scenario']}")
        print(f"Confidence: {result['confidence']}")
        print("Top predictions:")

        for item in result["top_predictions"]:
            print(
                f"  {item['scenario']}: "
                f"{item['probability']:.2%}"
            )


if __name__ == "__main__":
    main()
