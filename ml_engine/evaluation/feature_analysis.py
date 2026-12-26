
from pathlib import Path

import joblib
import pandas as pd

from sklearn.inspection import permutation_importance


ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = ROOT / "data" / "processed" / "traceguard_dataset.csv"
MODEL_PATH = ROOT / "models" / "scenario_classifier.joblib"
REPORT_DIR = ROOT / "reports"

FEATURES = [
    "cpu_percent",
    "memory_percent",
    "latency_ms",
    "error_rate",
    "request_rate",
    "service_name",
]

TARGET = "scenario"


def chronological_split(df):
    train_parts = []
    test_parts = []

    for _, group in df.groupby(TARGET):
        group = group.sort_values("timestamp").reset_index(drop=True)
        split_index = int(len(group) * 0.8)

        train_parts.append(group.iloc[:split_index])
        test_parts.append(group.iloc[split_index:])

    return (
        pd.concat(train_parts).reset_index(drop=True),
        pd.concat(test_parts).reset_index(drop=True),
    )


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATASET_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    _, test_df = chronological_split(df)

    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    model = joblib.load(MODEL_PATH)

    print("Calculating permutation importance...")

    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="f1_macro",
        n_repeats=20,
        random_state=42,
        n_jobs=-1,
    )

    importance_df = pd.DataFrame({
        "feature": FEATURES,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    })

    importance_df = importance_df.sort_values(
        "importance_mean",
        ascending=False,
    ).reset_index(drop=True)

    output_path = REPORT_DIR / "feature_importance.csv"
    importance_df.to_csv(output_path, index=False)

    print("\n===== PERMUTATION FEATURE IMPORTANCE =====")
    print(importance_df.to_string(index=False))

    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()
