
import pandas as pd

from ml_engine.inference.anomaly_predictor import (
    TraceGuardAnomalyDetector,
)


def main():
    df = pd.read_csv(
        "data/processed/traceguard_dataset.csv"
    )

    detector = TraceGuardAnomalyDetector()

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
            feature: float(sample[feature])
            for feature in [
                "cpu_percent",
                "memory_percent",
                "latency_ms",
                "error_rate",
                "request_rate",
            ]
        }

        result = detector.predict(telemetry)

        print(f"\nScenario: {scenario}")
        print(f"Anomaly status: {result['status']}")
        print(f"Anomaly score: {result['anomaly_score']}")


if __name__ == "__main__":
    main()
