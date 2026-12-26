"""Create non-destructive service-event labels from scenario-context telemetry."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = ROOT / "data" / "processed" / "traceguard_dataset.csv"
OUTPUT_PATH = ROOT / "data" / "processed" / "traceguard_event_level_dataset.csv"
REPORT_DIR = ROOT / "reports" / "task58"

SCENARIOS = {
    "normal",
    "payment_latency",
    "auth_cpu_spike",
    "network_degradation",
    "database_failure",
    "database_saturation",
}
SERVICES = {"auth-service", "payment-service", "database-service", "order-service"}
ALLOWED_AFFECTED_SERVICES = {
    "normal": set(),
    "auth_cpu_spike": {"auth-service"},
    "payment_latency": {"payment-service"},
    "database_saturation": {"database-service", "order-service", "payment-service"},
    "database_failure": {"database-service", "order-service", "payment-service"},
    "network_degradation": SERVICES,
}
REQUIRED_COLUMNS = {
    "timestamp", "service_name", "host", "cpu_percent", "memory_percent",
    "latency_ms", "error_rate", "request_rate", "status", "scenario",
}
NUMERIC_COLUMNS = ["cpu_percent", "memory_percent", "latency_ms", "error_rate", "request_rate"]


def prepare_event_level_dataset(source_path: Path = SOURCE_PATH, output_path: Path = OUTPUT_PATH) -> pd.DataFrame:
    if not source_path.exists():
        raise FileNotFoundError(f"Processed dataset not found: {source_path}")

    df = pd.read_csv(source_path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    if df["timestamp"].isna().any():
        raise ValueError("Dataset contains invalid timestamps.")

    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    if df[NUMERIC_COLUMNS].isna().any().any():
        raise ValueError("Dataset contains missing or non-numeric telemetry feature values.")

    df["service_name"] = df["service_name"].astype(str)
    df["status"] = df["status"].astype(str).str.lower()
    df["scenario"] = df["scenario"].astype(str)

    unknown_services = set(df["service_name"]) - SERVICES
    unknown_scenarios = set(df["scenario"]) - SCENARIOS
    unknown_statuses = set(df["status"]) - {"healthy", "degraded", "down"}
    if unknown_services:
        raise ValueError(f"Unknown services: {sorted(unknown_services)}")
    if unknown_scenarios:
        raise ValueError(f"Unknown scenario contexts: {sorted(unknown_scenarios)}")
    if unknown_statuses:
        raise ValueError(f"Unknown statuses: {sorted(unknown_statuses)}")

    # Keep the run-level label for traceability; derive a separate per-service target.
    df = df.rename(columns={"scenario": "scenario_context"})
    impossible_normal = df[(df["scenario_context"] == "normal") & (df["status"] != "healthy")]
    if not impossible_normal.empty:
        raise ValueError("Normal scenario context contains non-healthy service records; review source labels.")

    for context, group in df.groupby("scenario_context"):
        degraded_services = set(group.loc[group["status"] != "healthy", "service_name"])
        unexpected = degraded_services - ALLOWED_AFFECTED_SERVICES[context]
        if unexpected:
            raise ValueError(
                f"Scenario context '{context}' marks unexpected services as degraded: {sorted(unexpected)}"
            )
        if context != "normal" and not degraded_services:
            raise ValueError(f"Fault scenario context '{context}' has no degraded telemetry records.")

    df["event_scenario"] = df["scenario_context"]
    df.loc[df["status"] == "healthy", "event_scenario"] = "normal"
    df["is_anomaly"] = (df["status"] != "healthy").astype("int8")

    df = df.sort_values(["timestamp", "service_name"]).reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    cross_tab = pd.crosstab(df["scenario_context"], df["event_scenario"])
    cross_tab.to_csv(REPORT_DIR / "label_context_vs_event_scenario.csv")

    summary = {
        "source_dataset": str(source_path),
        "output_dataset": str(output_path),
        "records": int(len(df)),
        "scenario_context_counts": {str(k): int(v) for k, v in df["scenario_context"].value_counts().items()},
        "event_scenario_counts": {str(k): int(v) for k, v in df["event_scenario"].value_counts().items()},
        "status_counts": {str(k): int(v) for k, v in df["status"].value_counts().items()},
        "anomaly_records": int(df["is_anomaly"].sum()),
        "normal_records": int((df["is_anomaly"] == 0).sum()),
        "anomaly_prevalence": float(df["is_anomaly"].mean()),
        "degraded_services_by_context": {
            str(context): sorted(set(group.loc[group["status"] != "healthy", "service_name"]))
            for context, group in df.groupby("scenario_context")
        },
        "label_definition": "healthy service event -> normal; degraded/down service event -> its scenario_context",
        "leakage_control": "status, scenario_context, host and is_anomaly are not model input features",
        "original_dataset_modified": False,
    }
    (REPORT_DIR / "label_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("TRACEGUARD — EVENT-LEVEL LABEL AUDIT")
    print(f"Source: {source_path}")
    print(f"Output: {output_path}")
    print(f"Records: {len(df)}")
    print("\nEvent-level scenario counts:")
    print(df["event_scenario"].value_counts().sort_index().to_string())
    print("\nStatus counts:")
    print(df["status"].value_counts().sort_index().to_string())
    print(f"\nAnomaly prevalence: {summary['anomaly_prevalence']:.4f}")
    print("Original processed dataset was not modified.")
    return df


def main() -> None:
    prepare_event_level_dataset()


if __name__ == "__main__":
    main()
