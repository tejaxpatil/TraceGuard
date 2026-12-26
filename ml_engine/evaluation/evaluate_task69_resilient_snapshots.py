"""Task 69: train/evaluate a missing-aware cross-service classifier.

Offline only. Run-level split isolation is preserved. Augmentation is applied
only to train+validation runs. Holdout conditions measure partial peer coverage
and bounded timestamp skew. Missing telemetry rows are never fabricated.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ml_engine.evaluation.run_task60_controlled_replay import build_replay_dataset, split_by_run
from ml_engine.preprocessing.cross_service_features import (
    CROSS_SERVICE_FEATURES,
    EXPECTED_SERVICES,
    assert_disjoint_run_splits,
    add_cross_service_context_features,
)
from ml_engine.preprocessing.event_features import ENGINEERED_NUMERIC_FEATURES, EventFeatureEngineer
from ml_engine.preprocessing.resilient_cross_service_features import (
    RESILIENT_CROSS_SERVICE_FEATURES,
    add_resilient_cross_service_features,
)

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "reports" / "task69"
CANDIDATE_DIR = OUTPUT_DIR / "candidates"
TASK67_CANDIDATE_PATH = ROOT / "reports" / "task67" / "candidates" / "task67_cross_service_classifier_candidate.joblib"
GENERATOR_SEED = 20261269
SPLIT_SEED = 69025
RUNS_PER_SCENARIO = 30
STEPS_PER_RUN = 20
MAX_TIMESTAMP_SKEW_SECONDS = 1.25
MIN_SERVICES = 3
RAW_NUMERIC = ["cpu_percent", "memory_percent", "latency_ms", "error_rate", "request_rate"]
CATEGORICAL = ["service_name"]
BASE_INPUTS = RAW_NUMERIC + CATEGORICAL
TARGET = "event_scenario"
LABELS = ["auth_cpu_spike", "database_failure", "database_saturation", "network_degradation", "normal", "payment_latency"]
EXPECTED_SKLEARN = "1.9.1"


def require_sklearn_version(installed: str = sklearn.__version__) -> None:
    if installed != EXPECTED_SKLEARN:
        raise RuntimeError(
            f"Task 69 requires scikit-learn {EXPECTED_SKLEARN}, matching the project model runtime; "
            f"found {installed}. Activate the TraceGuard .venv."
        )


def _build_task69_model_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    contextual = add_resilient_cross_service_features(
        frame,
        min_services=MIN_SERVICES,
        max_timestamp_skew_seconds=MAX_TIMESTAMP_SKEW_SECONDS,
    )
    engineered = EventFeatureEngineer().transform(contextual[BASE_INPUTS])
    for feature in RESILIENT_CROSS_SERVICE_FEATURES:
        engineered[feature] = contextual[feature].to_numpy(dtype=float)
    numeric = list(ENGINEERED_NUMERIC_FEATURES) + list(RESILIENT_CROSS_SERVICE_FEATURES)
    model_frame = engineered[[*CATEGORICAL, *numeric]].copy()
    if not np.isfinite(model_frame[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Task 69 model features contain non-finite values.")
    return model_frame, numeric


def _build_task67_model_frame(frame: pd.DataFrame) -> pd.DataFrame:
    contextual = add_cross_service_context_features(frame)
    engineered = EventFeatureEngineer().transform(contextual[BASE_INPUTS])
    for feature in CROSS_SERVICE_FEATURES:
        engineered[feature] = contextual[feature].to_numpy(dtype=float)
    numeric = list(ENGINEERED_NUMERIC_FEATURES) + list(CROSS_SERVICE_FEATURES)
    return engineered[[*CATEGORICAL, *numeric]].copy()


def _predict_task69(model: Pipeline, frame: pd.DataFrame) -> np.ndarray:
    """Build Task 69 features and pass the DataFrame (not the helper tuple) to sklearn."""
    model_frame, _numeric_features = _build_task69_model_frame(frame)
    return np.asarray(model.predict(model_frame)).astype(str)


def _make_pipeline(numeric_features: list[str]) -> Pipeline:
    preprocess = ColumnTransformer([
        ("service", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("numeric", "passthrough", numeric_features),
    ])
    return Pipeline([
        ("preprocessing", preprocess),
        ("classifier", RandomForestClassifier(
            n_estimators=400,
            max_depth=14,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=69,
            n_jobs=-1,
        )),
    ])


def _metrics(actual: pd.Series, predicted: np.ndarray) -> dict[str, Any]:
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


def _augment_training_snapshots(frame: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, dict[str, int]]:
    """Create missing-peer/skew variants from training runs only."""
    rng = np.random.default_rng(seed)
    frame = frame.copy().reset_index(drop=True)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, format="mixed").dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    groups = list(frame.groupby(["run_id", "step_index"], sort=True).groups.items())
    selected_count = max(1, int(round(len(groups) * 0.35)))
    selected_indices = rng.choice(len(groups), size=selected_count, replace=False)
    augmented_parts: list[pd.DataFrame] = []
    skewed_snapshots = 0
    dropped_rows = 0
    for group_index in selected_indices:
        _key, index_labels = groups[int(group_index)]
        group = frame.loc[list(index_labels)].copy()
        if len(group) != len(EXPECTED_SERVICES):
            continue
        # Give every augmented variant a unique snapshot identity. Otherwise the
        # feature builder would merge the original 4-row snapshot with its 3-row
        # augmented copy and correctly reject duplicate service rows.
        original_run_id = str(group["run_id"].iloc[0])
        step_value = int(group["step_index"].iloc[0])
        group["run_id"] = f"{original_run_id}__task69_aug_step_{step_value:04d}"
        drop_service = str(rng.choice(EXPECTED_SERVICES))
        group = group[group["service_name"] != drop_service].copy()
        dropped_rows += 1
        if rng.random() < 0.60:
            skew_row = int(rng.integers(0, len(group)))
            parsed = pd.to_datetime(group.iloc[skew_row]["timestamp"], utc=True)
            offset = float(rng.uniform(-0.90, 0.90))
            group.iloc[skew_row, group.columns.get_loc("timestamp")] = (parsed + pd.to_timedelta(offset, unit="s")).isoformat()
            skewed_snapshots += 1
        augmented_parts.append(group)
    augmented = pd.concat([frame.copy(), *augmented_parts], ignore_index=True)
    return augmented, {
        "original_training_records": int(len(frame)),
        "augmented_snapshot_variants": int(len(augmented_parts)),
        "dropped_peer_rows": int(dropped_rows),
        "timestamp_skewed_augmented_snapshots": int(skewed_snapshots),
        "augmented_training_records": int(len(augmented)),
    }


def _drop_one_peer_per_snapshot(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts: list[pd.DataFrame] = []
    for _key, group in frame.groupby(["run_id", "step_index"], sort=True):
        # Drop only a service that is currently present so repeated application
        # really reduces coverage from three peers to two.
        available_services = group["service_name"].astype(str).unique().tolist()
        service_to_drop = str(rng.choice(available_services))
        parts.append(group[group["service_name"] != service_to_drop].copy())
    return pd.concat(parts, ignore_index=True)


def _skew_one_peer_per_snapshot(frame: pd.DataFrame, offset_seconds: float = 1.0) -> pd.DataFrame:
    result = frame.copy().reset_index(drop=True)
    result["timestamp"] = pd.to_datetime(result["timestamp"], utc=True, format="mixed").dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    for _key, labels in result.groupby(["run_id", "step_index"], sort=True).groups.items():
        group_indices = list(labels)
        # Rotate the affected service by snapshot; all timestamps remain bounded.
        selected = group_indices[0]
        parsed = pd.to_datetime(result.at[selected, "timestamp"], utc=True)
        result.at[selected, "timestamp"] = (parsed + pd.to_timedelta(offset_seconds, unit="s")).isoformat()
    return result


def _evaluate_condition(model: Pipeline, frame: pd.DataFrame, condition: str) -> dict[str, Any]:
    predictions = _predict_task69(model, frame)
    result = _metrics(frame[TARGET].reset_index(drop=True), predictions)
    snapshot_count = int(frame[["run_id", "step_index"]].drop_duplicates().shape[0])
    result.update({
        "condition": condition,
        "snapshots_scored": snapshot_count,
        "observed_services_per_snapshot": round(len(frame) / max(snapshot_count, 1), 4),
        "minimum_services_required": MIN_SERVICES,
        "max_timestamp_skew_seconds": MAX_TIMESTAMP_SKEW_SECONDS,
    })
    return result


def _rejection_summary(frame: pd.DataFrame, condition: str) -> dict[str, Any]:
    snapshots = int(frame[["run_id", "step_index"]].drop_duplicates().shape[0])
    rejected = 0
    reasons: dict[str, int] = {}
    for _key, group in frame.groupby(["run_id", "step_index"], sort=False):
        services = set(group["service_name"].astype(str))
        if len(services) < MIN_SERVICES:
            rejected += 1
            reason = "insufficient_services"
        else:
            timestamps = pd.to_datetime(group["timestamp"], utc=True, format="mixed")
            skew = float((timestamps.max() - timestamps.min()).total_seconds())
            if skew > MAX_TIMESTAMP_SKEW_SECONDS:
                rejected += 1
                reason = "timestamp_skew_exceeded"
            else:
                reason = "accepted"
        reasons[reason] = reasons.get(reason, 0) + 1
    return {
        "condition": condition,
        "snapshots_total": snapshots,
        "snapshots_rejected": rejected,
        "snapshots_accepted": snapshots - rejected,
        "rejection_reasons": reasons,
        "policy": f"require >= {MIN_SERVICES} services and timestamp span <= {MAX_TIMESTAMP_SKEW_SECONDS}s",
    }


def evaluate() -> dict[str, Any]:
    require_sklearn_version()
    if not TASK67_CANDIDATE_PATH.is_file():
        raise FileNotFoundError(
            f"Task 67 candidate not found: {TASK67_CANDIDATE_PATH}. Run Task 67 first."
        )

    frame = build_replay_dataset(runs_per_scenario=RUNS_PER_SCENARIO, steps_per_run=STEPS_PER_RUN, seed=GENERATOR_SEED)
    train, validation, holdout = split_by_run(frame, seed=SPLIT_SEED)
    assert_disjoint_run_splits(train, validation, holdout)
    train_ids = set(train["run_id"]) | set(validation["run_id"])
    fit_frame = frame[frame["run_id"].isin(train_ids)].copy().reset_index(drop=True)
    holdout = holdout.reset_index(drop=True)

    augmented_train, augmentation = _augment_training_snapshots(fit_frame, seed=69069)
    x_train, numeric_features = _build_task69_model_frame(augmented_train)
    y_train = augmented_train[TARGET].astype(str).reset_index(drop=True)
    model = _make_pipeline(numeric_features)
    model.fit(x_train, y_train)

    full_metrics = _evaluate_condition(model, holdout, "complete_aligned")
    one_missing = _drop_one_peer_per_snapshot(holdout, seed=69070)
    missing_metrics = _evaluate_condition(model, one_missing, "one_peer_missing")
    one_skew = _skew_one_peer_per_snapshot(holdout, offset_seconds=1.0)
    skew_metrics = _evaluate_condition(model, one_skew, "one_peer_timestamp_skew_1s")
    partial_skew = _skew_one_peer_per_snapshot(one_missing, offset_seconds=1.0)
    partial_skew_metrics = _evaluate_condition(model, partial_skew, "one_peer_missing_plus_1s_skew")

    two_missing = _drop_one_peer_per_snapshot(one_missing, seed=69071)
    too_skewed = _skew_one_peer_per_snapshot(holdout, offset_seconds=3.0)
    rejection_metrics = [
        _rejection_summary(two_missing, "two_peers_missing"),
        _rejection_summary(too_skewed, "timestamp_skew_3s"),
    ]

    # Compare Task 67 baseline only where its strict all-service contract is met.
    task67_model = joblib.load(TASK67_CANDIDATE_PATH)
    task67_x = _build_task67_model_frame(holdout)
    task67_predictions = task67_model.predict(task67_x)
    task67_full_metrics = _metrics(holdout[TARGET].reset_index(drop=True), task67_predictions)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    candidate_path = CANDIDATE_DIR / "task69_resilient_cross_service_classifier_candidate.joblib"
    joblib.dump(model, candidate_path)

    holdout_output = holdout[["timestamp", "run_id", "step_index", "service_name", TARGET]].copy()
    holdout_output["task67_prediction"] = np.asarray(task67_predictions).astype(str)
    holdout_output["task69_prediction"] = _predict_task69(model, holdout)
    holdout_output.to_csv(OUTPUT_DIR / "complete_holdout_predictions.csv", index=False)

    conditions = [full_metrics, missing_metrics, skew_metrics, partial_skew_metrics]
    pd.DataFrame([
        {k: v for k, v in row.items() if k not in ("per_class_recall", "per_class_support")}
        for row in conditions
    ]).to_csv(OUTPUT_DIR / "robustness_conditions.csv", index=False)
    (OUTPUT_DIR / "snapshot_rejection_policy.json").write_text(json.dumps(rejection_metrics, indent=2), encoding="utf-8")

    summary = {
        "task": 69,
        "title": "Missing-aware cross-service context candidate evaluation",
        "mode": "offline_read_only_except_new_experimental_candidate_and_reports",
        "runtime": {"scikit_learn": sklearn.__version__},
        "dataset": {
            "generator_seed": GENERATOR_SEED,
            "split_seed": SPLIT_SEED,
            "holdout_records": int(len(holdout)),
            "holdout_runs": int(holdout["run_id"].nunique()),
            "run_level_split_disjoint": True,
        },
        "training_augmentation": augmentation,
        "full_snapshot_comparison": {
            "task67_strict_candidate": task67_full_metrics,
            "task69_resilient_candidate": full_metrics,
        },
        "robustness_conditions": [missing_metrics, skew_metrics, partial_skew_metrics],
        "rejection_policy_tests": rejection_metrics,
        "candidate_artifact": str(candidate_path),
        "limitations": [
            "All labels are simulator-generated and all runs use the same simulator family.",
            "For a missing service, no prediction is emitted for the absent service because no telemetry event exists.",
            "A snapshot is rejected when fewer than three distinct services are observed or timestamp span exceeds 1.25 seconds.",
            "Timestamp tolerance uses run_id and step_index snapshot identity; it is not a general event-time stream join.",
            "The candidate is experimental and is not wired into production or shadow inference.",
        ],
        "safety": {
            "production_models_modified": False,
            "task60_candidate_modified": False,
            "task67_candidate_modified": False,
            "api_called": False,
            "sqlite_accessed": False,
            "production_inference_changed": False,
            "promotion_performed": False,
        },
        "output_dir": str(OUTPUT_DIR),
    }
    (OUTPUT_DIR / "task69_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("No production models, API state, SQLite records, or production decisions were modified.")
    return summary


def main() -> None:
    random.seed(GENERATOR_SEED)
    np.random.seed(GENERATOR_SEED)
    evaluate()


if __name__ == "__main__":
    main()
