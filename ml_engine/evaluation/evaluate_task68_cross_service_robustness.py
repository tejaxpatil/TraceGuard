"""Task 68: robustness and operational-readiness evaluation for Task 67.

Offline only. Evaluates frozen Task 60 and Task 67 classifiers across five new
simulator seeds, then stresses the Task 67 candidate with telemetry noise,
normal-profile drift, missing peer services, and timestamp misalignment.
No model is fitted, modified, promoted, or wired into production.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score

from ml_engine.evaluation.run_task60_controlled_replay import build_replay_dataset, split_by_run
from ml_engine.preprocessing.cross_service_features import (
    CROSS_SERVICE_FEATURES,
    add_cross_service_context_features,
    assert_disjoint_run_splits,
)
from ml_engine.preprocessing.event_features import ENGINEERED_NUMERIC_FEATURES, EventFeatureEngineer

ROOT = Path(__file__).resolve().parents[2]
TASK60_MODEL_PATH = ROOT / "reports" / "task60" / "candidates" / "task60_event_classifier_candidate.joblib"
TASK67_MODEL_PATH = ROOT / "reports" / "task67" / "candidates" / "task67_cross_service_classifier_candidate.joblib"
OUTPUT_DIR = ROOT / "reports" / "task68"
SEEDS = (20261268, 20261269, 20261270, 20261271, 20261272)
SPLIT_SEED_OFFSET = 68000
RUNS_PER_SCENARIO = 30
STEPS_PER_RUN = 20
RAW_NUMERIC = ["cpu_percent", "memory_percent", "latency_ms", "error_rate", "request_rate"]
BASE_INPUTS = RAW_NUMERIC + ["service_name"]
TARGET = "event_scenario"
EXPECTED_SKLEARN_VERSION = "1.9.1"


def require_sklearn_compatibility(installed_version: str, expected_version: str = EXPECTED_SKLEARN_VERSION) -> None:
    """Fail fast rather than evaluate joblib estimators across sklearn versions."""
    if installed_version != expected_version:
        raise RuntimeError(
            f"Task 67 candidate artifacts were created with scikit-learn {expected_version}; "
            f"this environment has {installed_version}. Activate the project .venv before running Task 68."
        )


def build_contextual_model_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Re-create the exact Task 67 input contract for a telemetry frame."""
    contextual = add_cross_service_context_features(frame)
    event_features = EventFeatureEngineer().transform(contextual[BASE_INPUTS])
    for feature in CROSS_SERVICE_FEATURES:
        event_features[feature] = contextual[feature].to_numpy(dtype=float)
    numeric = list(ENGINEERED_NUMERIC_FEATURES) + list(CROSS_SERVICE_FEATURES)
    result = event_features[["service_name", *numeric]].copy()
    if not np.isfinite(result[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Task 68 generated non-finite contextual features.")
    return result


def apply_relative_noise(frame: pd.DataFrame, noise_level: float, seed: int) -> pd.DataFrame:
    """Apply reproducible multiplicative sensor noise to numeric telemetry only."""
    if not 0 <= noise_level <= 1:
        raise ValueError("noise_level must be between 0 and 1.")
    result = frame.copy()
    rng = np.random.default_rng(seed)
    for column in RAW_NUMERIC:
        factors = 1.0 + rng.normal(0.0, noise_level, size=len(result))
        result[column] = (pd.to_numeric(result[column], errors="raise").to_numpy() * factors).clip(min=0)
    result["cpu_percent"] = result["cpu_percent"].clip(upper=100)
    result["memory_percent"] = result["memory_percent"].clip(upper=100)
    result["error_rate"] = result["error_rate"].clip(upper=1)
    return result


def apply_normal_profile_drift(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply the previously defined Task 61 drift profile to normal rows only."""
    result = frame.copy()
    mask = result[TARGET].astype(str).eq("normal")
    result.loc[mask, "cpu_percent"] = (result.loc[mask, "cpu_percent"] + 6.0).clip(upper=100)
    result.loc[mask, "memory_percent"] = (result.loc[mask, "memory_percent"] + 4.0).clip(upper=100)
    result.loc[mask, "latency_ms"] = result.loc[mask, "latency_ms"] * 1.25
    result.loc[mask, "error_rate"] = (result.loc[mask, "error_rate"] + 0.005).clip(upper=1)
    result.loc[mask, "request_rate"] = result.loc[mask, "request_rate"] * 1.10
    return result


def classification_metrics(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    actual_array = actual.astype(str).to_numpy()
    predicted_array = np.asarray(predicted).astype(str)
    network_mask = actual_array == "network_degradation"
    normal_mask = actual_array == "normal"
    return {
        "records": int(len(actual_array)),
        "accuracy": float(accuracy_score(actual_array, predicted_array)),
        "balanced_accuracy": float(balanced_accuracy_score(actual_array, predicted_array)),
        "macro_f1": float(f1_score(actual_array, predicted_array, average="macro", zero_division=0)),
        "network_degradation_recall": float(recall_score(network_mask.astype(int), (predicted_array == "network_degradation").astype(int), zero_division=0)),
        "normal_recall": float(recall_score(normal_mask.astype(int), (predicted_array == "normal").astype(int), zero_division=0)),
    }


def snapshot_count(frame: pd.DataFrame) -> int:
    return int(frame[["run_id", "step_index"]].drop_duplicates().shape[0])


def assess_snapshot_failure(frame: pd.DataFrame) -> dict[str, Any]:
    """Report strict feature-builder response to incomplete or skewed snapshots."""
    total = snapshot_count(frame)
    missing_peer = frame[frame["service_name"] != "order-service"].copy()
    timestamp_skew = frame.copy()
    skew_mask = timestamp_skew["service_name"].eq("order-service")
    timestamp_skew.loc[skew_mask, "timestamp"] = (
        pd.to_datetime(timestamp_skew.loc[skew_mask, "timestamp"], utc=True)
        + pd.Timedelta(seconds=1)
    ).astype(str)

    outcomes: dict[str, Any] = {"complete_snapshots": total}
    for name, candidate in (("one_peer_missing", missing_peer), ("one_peer_timestamp_skewed_1s", timestamp_skew)):
        try:
            add_cross_service_context_features(candidate)
            rejected = False
            reason = None
        except ValueError as exc:
            rejected = True
            reason = str(exc)
        outcomes[name] = {
            "rejected_by_feature_builder": rejected,
            "would_abstain_snapshots": total if rejected else 0,
            "reason": reason,
        }
    return outcomes


def evaluate() -> dict[str, Any]:
    require_sklearn_compatibility(sklearn.__version__)
    for path in (TASK60_MODEL_PATH, TASK67_MODEL_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required frozen candidate is missing: {path}")

    task60_model = joblib.load(TASK60_MODEL_PATH)
    task67_model = joblib.load(TASK67_MODEL_PATH)

    seed_rows: list[dict[str, Any]] = []
    first_seed_holdout: pd.DataFrame | None = None

    for seed_index, seed in enumerate(SEEDS):
        frame = build_replay_dataset(
            runs_per_scenario=RUNS_PER_SCENARIO,
            steps_per_run=STEPS_PER_RUN,
            seed=seed,
        )
        train, validation, holdout = split_by_run(frame, seed=SPLIT_SEED_OFFSET + seed_index)
        assert_disjoint_run_splits(train, validation, holdout)
        if first_seed_holdout is None:
            first_seed_holdout = holdout.copy().reset_index(drop=True)

        y = holdout[TARGET].astype(str).reset_index(drop=True)
        baseline_pred = task60_model.predict(holdout[BASE_INPUTS])
        contextual_frame = build_contextual_model_frame(holdout)
        contextual_pred = task67_model.predict(contextual_frame)

        for name, predictions in (("task60_frozen_candidate", baseline_pred), ("task67_cross_service_candidate", contextual_pred)):
            seed_rows.append({"seed": seed, "model": name, **classification_metrics(y, predictions)})

    assert first_seed_holdout is not None

    # Stress tests use only the first untouched seed's holdout; all perturbations
    # are applied after the clean baseline and do not affect model fitting.
    stress_rows: list[dict[str, Any]] = []
    y_stress = first_seed_holdout[TARGET].astype(str).reset_index(drop=True)
    for noise_level in (0.05, 0.10, 0.20):
        noisy = apply_relative_noise(first_seed_holdout, noise_level, seed=68000 + int(noise_level * 1000))
        prediction = task67_model.predict(build_contextual_model_frame(noisy))
        stress_rows.append({"condition": f"relative_noise_{int(noise_level * 100)}pct", **classification_metrics(y_stress, prediction)})

    drifted = apply_normal_profile_drift(first_seed_holdout)
    drift_prediction = task67_model.predict(build_contextual_model_frame(drifted))
    stress_rows.append({"condition": "normal_profile_drift_on_normal_records", **classification_metrics(y_stress, drift_prediction)})

    availability = assess_snapshot_failure(first_seed_holdout)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    seed_df = pd.DataFrame(seed_rows)
    stress_df = pd.DataFrame(stress_rows)
    seed_df.to_csv(OUTPUT_DIR / "multi_seed_metrics.csv", index=False)
    stress_df.to_csv(OUTPUT_DIR / "stress_metrics.csv", index=False)

    candidate_rows = seed_df[seed_df["model"] == "task67_cross_service_candidate"]
    summary = {
        "task": 68,
        "title": "Task 67 cross-service candidate robustness and readiness evaluation",
        "mode": "offline_read_only",
        "runtime": {"scikit_learn": sklearn.__version__},
        "multi_seed": {
            "seeds": list(SEEDS),
            "holdout_records_per_seed": int(seed_rows[0]["records"]),
            "holdout_runs_per_seed": 36,
            "task67_accuracy_mean": float(candidate_rows["accuracy"].mean()),
            "task67_accuracy_std": float(candidate_rows["accuracy"].std(ddof=0)),
            "task67_balanced_accuracy_mean": float(candidate_rows["balanced_accuracy"].mean()),
            "task67_macro_f1_mean": float(candidate_rows["macro_f1"].mean()),
            "task67_network_recall_mean": float(candidate_rows["network_degradation_recall"].mean()),
        },
        "stress_tests": stress_rows,
        "snapshot_availability": availability,
        "limitations": [
            "All labels are simulator-generated and all seeds use the same simulator family.",
            "Noise and drift stresses are synthetic perturbations, not measured field-noise distributions.",
            "Missing-peer and timestamp-skew cases are currently rejected; the feature builder does not provide imputation or asynchronous window alignment.",
            "A 100% Task 67 result on the original simulator holdout is not evidence of production accuracy.",
            "No model was retrained or modified in Task 68; production and candidate artifacts were loaded read-only.",
        ],
        "safety": {
            "production_models_modified": False,
            "task60_candidate_modified": False,
            "task67_candidate_modified": False,
            "api_called": False,
            "sqlite_accessed": False,
            "training_performed": False,
            "promotion_performed": False,
        },
        "output_dir": str(OUTPUT_DIR),
    }
    (OUTPUT_DIR / "task68_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print("No model artifacts, API state, SQLite records, or production decisions were modified.")
    return summary


def main() -> None:
    evaluate()


if __name__ == "__main__":
    main()
