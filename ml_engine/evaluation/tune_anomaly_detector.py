
from pathlib import Path

import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score


ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = ROOT / "data" / "processed" / "traceguard_dataset.csv"
REPORT_DIR = ROOT / "reports"

FEATURES = [
    "cpu_percent",
    "memory_percent",
    "latency_ms",
    "error_rate",
    "request_rate",
]


def main():
    df = pd.read_csv(DATASET_PATH)

    normal_df = df[df["scenario"] == "normal"].copy()
    fault_df = df[df["scenario"] != "normal"].copy()

    # Keep a portion of normal records for evaluation.
    normal_df = normal_df.sample(frac=1, random_state=42)

    split = int(len(normal_df) * 0.8)

    normal_train = normal_df.iloc[:split]
    normal_test = normal_df.iloc[split:]

    test_df = pd.concat(
        [normal_test, fault_df],
        ignore_index=True,
    )

    X_train = normal_train[FEATURES]
    X_test = test_df[FEATURES]

    y_true = (test_df["scenario"] != "normal").astype(int)

    contamination_values = [0.05, 0.10, 0.15, 0.20, 0.25]

    results = []

    for contamination in contamination_values:

        detector = Pipeline([
            ("scaler", StandardScaler()),
            (
                "isolation_forest",
                IsolationForest(
                    n_estimators=200,
                    contamination=contamination,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ])

        detector.fit(X_train)

        predictions = detector.predict(X_test)
        y_pred = (predictions == -1).astype(int)

        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        results.append({
            "contamination": contamination,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
        })

    results_df = pd.DataFrame(results)

    print("\n===== ISOLATION FOREST TUNING =====")
    print(results_df.to_string(index=False))

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = REPORT_DIR / "anomaly_tuning_results.csv"
    results_df.to_csv(output_path, index=False)

    print(f"\nSaved results to: {output_path}")


if __name__ == "__main__":
    main()
