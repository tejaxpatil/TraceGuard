
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "phase2a"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

SCENARIOS = [
    "normal",
    "payment_latency",
    "auth_cpu_spike",
    "network_degradation",
    "database_failure",
    "database_saturation",
]

REQUIRED_COLUMNS = [
    "timestamp",
    "service_name",
    "host",
    "cpu_percent",
    "memory_percent",
    "latency_ms",
    "error_rate",
    "request_rate",
    "status",
]


def load_scenario(scenario: str) -> pd.DataFrame:
    file_path = RAW_DATA_DIR / scenario / "telemetry_events.csv"

    if not file_path.exists():
        raise FileNotFoundError(f"Missing dataset: {file_path}")

    df = pd.read_csv(file_path)

    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(
            f"{scenario}: Missing columns: {sorted(missing)}"
        )

    df["scenario"] = scenario

    return df


def prepare_dataset() -> pd.DataFrame:
    frames = [load_scenario(s) for s in SCENARIOS]

    dataset = pd.concat(frames, ignore_index=True)

    numeric_columns = [
        "cpu_percent",
        "memory_percent",
        "latency_ms",
        "error_rate",
        "request_rate",
    ]

    for column in numeric_columns:
        dataset[column] = pd.to_numeric(
            dataset[column], errors="coerce"
        )

    dataset["timestamp"] = pd.to_datetime(
        dataset["timestamp"], errors="coerce", utc=True
    )

    dataset = dataset.dropna(
        subset=REQUIRED_COLUMNS
    ).copy()

    dataset = dataset.drop_duplicates(
        subset=["timestamp", "service_name", "host"]
    )

    dataset = dataset.sort_values(
        ["timestamp", "service_name"]
    ).reset_index(drop=True)

    return dataset


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = prepare_dataset()

    output_file = OUTPUT_DIR / "traceguard_dataset.csv"
    dataset.to_csv(output_file, index=False)

    print("\n===== DATASET PREPARATION COMPLETE =====")
    print(f"Total records: {len(dataset)}")
    print(f"Total columns: {len(dataset.columns)}")

    print("\nScenario distribution:")
    print(dataset["scenario"].value_counts())

    print("\nService distribution:")
    print(dataset["service_name"].value_counts())

    print("\nStatus distribution:")
    print(dataset["status"].value_counts())

    print(f"\nSaved to: {output_file}")


if __name__ == "__main__":
    main()
