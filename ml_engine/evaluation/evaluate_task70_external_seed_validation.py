"""Task 70: independent-seed validation of frozen Task 67/69 classifiers.

The two existing candidates are loaded read-only. Five simulator seeds that are
independent of the Task 67 and Task 69 training seeds are generated for evaluation.
Task 67 is scored on complete aligned snapshots only; Task 69 is scored on complete,
missing-peer, bounded-skew, and combined conditions. No fitting, API, or SQLite.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score

from ml_engine.evaluation.run_task60_controlled_replay import build_replay_dataset
from ml_engine.preprocessing.cross_service_features import (
    CROSS_SERVICE_FEATURES,
    add_cross_service_context_features,
)
from ml_engine.preprocessing.event_features import ENGINEERED_NUMERIC_FEATURES, EventFeatureEngineer
from ml_engine.preprocessing.resilient_cross_service_features import (
    RESILIENT_CROSS_SERVICE_FEATURES,
    add_resilient_cross_service_features,
)

ROOT = Path(__file__).resolve().parents[2]
TASK67_MODEL_PATH = ROOT / "reports" / "task67" / "candidates" / "task67_cross_service_classifier_candidate.joblib"
TASK69_MODEL_PATH = ROOT / "reports" / "task69" / "candidates" / "task69_resilient_cross_service_classifier_candidate.joblib"
OUTPUT_DIR = ROOT / "reports" / "task70"
SEEDS = (20261701, 20261702, 20261703, 20261704, 20261705)
PREVIOUS_MODEL_SEEDS = {20261267, 20261269}
RUNS_PER_SCENARIO = 30
STEPS_PER_RUN = 20
MIN_SERVICES = 3
MAX_TIMESTAMP_SKEW_SECONDS = 1.25
RAW_NUMERIC = ["cpu_percent", "memory_percent", "latency_ms", "error_rate", "request_rate"]
BASE_INPUTS = RAW_NUMERIC + ["service_name"]
TARGET = "event_scenario"
LABELS = [
    "auth_cpu_spike", "database_failure", "database_saturation",
    "network_degradation", "normal", "payment_latency",
]
EXPECTED_SKLEARN = "1.9.1"


def require_sklearn_version(installed: str = sklearn.__version__) -> None:
    if installed != EXPECTED_SKLEARN:
        raise RuntimeError(
            f"Task 70 requires scikit-learn {EXPECTED_SKLEARN}; found {installed}. "
            "Activate the TraceGuard .venv before loading candidate artifacts."
        )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_task67_frame(frame: pd.DataFrame) -> pd.DataFrame:
    contextual = add_cross_service_context_features(frame)
    engineered = EventFeatureEngineer().transform(contextual[BASE_INPUTS])
    for feature in CROSS_SERVICE_FEATURES:
        engineered[feature] = contextual[feature].to_numpy(dtype=float)
    numeric = list(ENGINEERED_NUMERIC_FEATURES) + list(CROSS_SERVICE_FEATURES)
    result = engineered[["service_name", *numeric]].copy()
    if not np.isfinite(result[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Task 70 Task 67 input contains non-finite values.")
    return result


def build_task69_frame(frame: pd.DataFrame) -> pd.DataFrame:
    contextual = add_resilient_cross_service_features(
        frame,
        min_services=MIN_SERVICES,
        max_timestamp_skew_seconds=MAX_TIMESTAMP_SKEW_SECONDS,
    )
    engineered = EventFeatureEngineer().transform(contextual[BASE_INPUTS])
    for feature in RESILIENT_CROSS_SERVICE_FEATURES:
        engineered[feature] = contextual[feature].to_numpy(dtype=float)
    numeric = list(ENGINEERED_NUMERIC_FEATURES) + list(RESILIENT_CROSS_SERVICE_FEATURES)
    result = engineered[["service_name", *numeric]].copy()
    if not np.isfinite(result[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Task 70 Task 69 input contains non-finite values.")
    return result


def drop_one_peer_per_snapshot(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts: list[pd.DataFrame] = []
    for _key, group in frame.groupby(["run_id", "step_index"], sort=True):
        services = group["service_name"].astype(str).unique().tolist()
        if len(services) < MIN_SERVICES + 1:
            raise ValueError("One-peer-removal stress requires complete four-service snapshots.")
        removed = str(rng.choice(services))
        parts.append(group[group["service_name"].astype(str) != removed].copy())
    return pd.concat(parts, ignore_index=True)


def skew_one_peer_per_snapshot(frame: pd.DataFrame, offset_seconds: float = 1.0) -> pd.DataFrame:
    if not 0 <= offset_seconds <= MAX_TIMESTAMP_SKEW_SECONDS:
        raise ValueError("Requested timestamp skew exceeds the configured Task 69 tolerance.")
    result = frame.copy().reset_index(drop=True)
    result["timestamp"] = pd.to_datetime(result["timestamp"], utc=True, format="mixed").dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    for _key, labels in result.groupby(["run_id", "step_index"], sort=True).groups.items():
        index = int(list(labels)[0])
        timestamp = pd.to_datetime(result.at[index, "timestamp"], utc=True, format="mixed")
        result.at[index, "timestamp"] = (timestamp + pd.to_timedelta(offset_seconds, unit="s")).isoformat()
    return result


def classification_metrics(actual: pd.Series, predicted: np.ndarray) -> dict[str, Any]:
    y_true = actual.astype(str).to_numpy()
    y_pred = np.asarray(predicted).astype(str)
    report = classification_report(y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0)
    return {
        "records_scored": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)),
        "per_class_recall": {label: float(report[label]["recall"]) for label in LABELS},
        "per_class_support": {label: int(report[label]["support"]) for label in LABELS},
    }


def _score(model: Any, frame: pd.DataFrame, builder, model_name: str, seed: int, condition: str) -> dict[str, Any]:
    x = builder(frame)
    prediction = model.predict(x)
    return {
        "seed": int(seed),
        "model": model_name,
        "condition": condition,
        **classification_metrics(frame[TARGET].reset_index(drop=True), prediction),
        "snapshots": int(frame[["run_id", "step_index"]].drop_duplicates().shape[0]),
        "observed_services_per_snapshot": round(
            len(frame) / max(frame[["run_id", "step_index"]].drop_duplicates().shape[0], 1), 4
        ),
    }


def evaluate() -> dict[str, Any]:
    require_sklearn_version()
    for seed in SEEDS:
        if seed in PREVIOUS_MODEL_SEEDS:
            raise RuntimeError(f"Task 70 seed {seed} overlaps a prior candidate training seed.")
    for path in (TASK67_MODEL_PATH, TASK69_MODEL_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required frozen candidate is missing: {path}")

    hashes_before = {path.name: sha256_file(path) for path in (TASK67_MODEL_PATH, TASK69_MODEL_PATH)}
    task67_model = joblib.load(TASK67_MODEL_PATH)
    task69_model = joblib.load(TASK69_MODEL_PATH)
    rows: list[dict[str, Any]] = []

    for seed in SEEDS:
        frame = build_replay_dataset(
            runs_per_scenario=RUNS_PER_SCENARIO,
            steps_per_run=STEPS_PER_RUN,
            seed=seed,
        ).reset_index(drop=True)
        # Give seed-specific runs globally unique identities in every output/audit trail.
        frame["run_id"] = frame["run_id"].astype(str) + f"__seed_{seed}"

        rows.append(_score(task67_model, frame, build_task67_frame, "task67_strict_candidate", seed, "complete_aligned"))
        rows.append(_score(task69_model, frame, build_task69_frame, "task69_resilient_candidate", seed, "complete_aligned"))

        missing = drop_one_peer_per_snapshot(frame, seed=seed + 70)
        rows.append(_score(task69_model, missing, build_task69_frame, "task69_resilient_candidate", seed, "one_peer_missing"))

        skewed = skew_one_peer_per_snapshot(frame, offset_seconds=1.0)
        rows.append(_score(task69_model, skewed, build_task69_frame, "task69_resilient_candidate", seed, "one_peer_skew_1s"))

        missing_skew = skew_one_peer_per_snapshot(missing, offset_seconds=1.0)
        rows.append(_score(task69_model, missing_skew, build_task69_frame, "task69_resilient_candidate", seed, "one_peer_missing_plus_skew_1s"))

    hashes_after = {path.name: sha256_file(path) for path in (TASK67_MODEL_PATH, TASK69_MODEL_PATH)}
    if hashes_before != hashes_after:
        raise RuntimeError("A frozen candidate artifact changed during the read-only evaluation.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result_frame = pd.DataFrame(rows)
    result_frame.to_csv(OUTPUT_DIR / "task70_external_seed_metrics.csv", index=False)

    aggregate_rows = []
    for (model, condition), group in result_frame.groupby(["model", "condition"], sort=True):
        aggregate_rows.append({
            "model": model,
            "condition": condition,
            "seed_count": int(group["seed"].nunique()),
            "records_scored_total": int(group["records_scored"].sum()),
            "accuracy_mean": float(group["accuracy"].mean()),
            "accuracy_std": float(group["accuracy"].std(ddof=0)),
            "balanced_accuracy_mean": float(group["balanced_accuracy"].mean()),
            "macro_f1_mean": float(group["macro_f1"].mean()),
            "weighted_f1_mean": float(group["weighted_f1"].mean()),
        })
    aggregate_frame = pd.DataFrame(aggregate_rows)
    aggregate_frame.to_csv(OUTPUT_DIR / "task70_aggregate_metrics.csv", index=False)

    summary = {
        "task": 70,
        "title": "Independent-seed validation of frozen cross-service candidates",
        "mode": "offline_read_only_except_reports",
        "runtime": {"scikit_learn": sklearn.__version__},
        "evaluation_design": {
            "independent_seeds": list(SEEDS),
            "excluded_candidate_training_seeds": sorted(PREVIOUS_MODEL_SEEDS),
            "runs_per_scenario_per_seed": RUNS_PER_SCENARIO,
            "steps_per_run": STEPS_PER_RUN,
            "complete_records_per_seed": int(RUNS_PER_SCENARIO * STEPS_PER_RUN * 4 * 6),
            "run_ids_seed_tagged": True,
            "no_training_or_validation_on_evaluation_seeds": True,
        },
        "aggregate_metrics": aggregate_rows,
        "per_seed_metrics": rows,
        "candidate_artifacts": {
            "task67": {"path": str(TASK67_MODEL_PATH), "sha256_before": hashes_before[TASK67_MODEL_PATH.name], "sha256_after": hashes_after[TASK67_MODEL_PATH.name]},
            "task69": {"path": str(TASK69_MODEL_PATH), "sha256_before": hashes_before[TASK69_MODEL_PATH.name], "sha256_after": hashes_after[TASK69_MODEL_PATH.name]},
        },
        "review_status": "HUMAN_REVIEW_REQUIRED_NO_AUTOMATIC_PROMOTION",
        "limitations": [
            "All evaluation labels are simulator-generated and use the existing simulator family.",
            "The five evaluation seeds are distinct from Task 67 and Task 69 candidate training seeds.",
            "No independent field telemetry or adjudicated production incidents are included.",
            "Task 67 is evaluated only on complete aligned snapshots because its feature contract is strict.",
            "Task 69 missing-peer metrics score only telemetry rows that actually exist; absent services receive no fabricated event or prediction.",
            "Timestamp alignment remains based on run_id and step_index; this is not a general asynchronous stream-join system.",
        ],
        "safety": {
            "production_models_modified": False,
            "task60_candidate_modified": False,
            "task67_candidate_modified": False,
            "task69_candidate_modified": False,
            "api_called": False,
            "sqlite_accessed": False,
            "training_performed": False,
            "promotion_performed": False,
            "candidate_hashes_unchanged": hashes_before == hashes_after,
        },
        "output_dir": str(OUTPUT_DIR),
    }
    (OUTPUT_DIR / "task70_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "task": 70,
        "seeds": list(SEEDS),
        "aggregate_metrics": aggregate_rows,
        "review_status": summary["review_status"],
        "output_dir": str(OUTPUT_DIR),
    }, indent=2))
    print("Frozen candidates unchanged; no training, API calls, SQLite access, or promotion performed.")
    return summary


def main() -> None:
    evaluate()


if __name__ == "__main__":
    main()
