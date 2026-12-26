"""Task 67: independent-seed benchmark of cross-service contextual features.

Offline only. The existing Task 60 candidate is evaluated unchanged against a
newly generated, run-disjoint holdout. A separate contextual candidate is trained
on the new seed's train+validation runs and evaluated on the exact same holdout.
No production model, API, or SQLite state is touched.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ml_engine.evaluation.run_task60_controlled_replay import (
    build_replay_dataset,
    split_by_run,
)
from ml_engine.preprocessing.cross_service_features import (
    CROSS_SERVICE_FEATURES,
    add_cross_service_context_features,
    assert_disjoint_run_splits,
)
from ml_engine.preprocessing.event_features import (
    ENGINEERED_NUMERIC_FEATURES,
    EventFeatureEngineer,
)

ROOT = Path(__file__).resolve().parents[2]
TASK60_CANDIDATE = ROOT / "reports" / "task60" / "candidates" / "task60_event_classifier_candidate.joblib"
OUTPUT_DIR = ROOT / "reports" / "task67"
CANDIDATE_DIR = OUTPUT_DIR / "candidates"
GENERATOR_SEED = 20261267
SPLIT_SEED = 67025
RUNS_PER_SCENARIO = 30
STEPS_PER_RUN = 20
RAW_NUMERIC_FEATURES = ["cpu_percent", "memory_percent", "latency_ms", "error_rate", "request_rate"]
CATEGORICAL_FEATURES = ["service_name"]
BASE_INPUT_FEATURES = RAW_NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "event_scenario"
LABELS = [
    "auth_cpu_spike",
    "database_failure",
    "database_saturation",
    "network_degradation",
    "normal",
    "payment_latency",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    contextual = add_cross_service_context_features(frame)
    event_engineered = EventFeatureEngineer().transform(contextual[BASE_INPUT_FEATURES])
    for feature in CROSS_SERVICE_FEATURES:
        event_engineered[feature] = contextual[feature].to_numpy(dtype=float)
    numeric_features = list(ENGINEERED_NUMERIC_FEATURES) + list(CROSS_SERVICE_FEATURES)
    model_frame = event_engineered[[*CATEGORICAL_FEATURES, *numeric_features]].copy()
    if not np.isfinite(model_frame[numeric_features].to_numpy(dtype=float)).all():
        raise ValueError("Model features contain non-finite values.")
    return model_frame, numeric_features


def _make_contextual_pipeline(numeric_features: list[str]) -> Pipeline:
    preprocess = ColumnTransformer(
        transformers=[
            ("service", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numeric", "passthrough", numeric_features),
        ]
    )
    return Pipeline([
        ("preprocessing", preprocess),
        ("classifier", RandomForestClassifier(
            n_estimators=400,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=67,
            n_jobs=-1,
        )),
    ])


def _metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, Any]:
    report = classification_report(
        y_true.astype(str), y_pred.astype(str), labels=LABELS,
        output_dict=True, zero_division=0,
    )
    matrix = confusion_matrix(y_true.astype(str), y_pred.astype(str), labels=LABELS)
    return {
        "records": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)),
        "per_class": {
            label: {
                "precision": float(report[label]["precision"]),
                "recall": float(report[label]["recall"]),
                "f1": float(report[label]["f1-score"]),
                "support": int(report[label]["support"]),
            }
            for label in LABELS
        },
        "confusion_matrix": matrix.astype(int).tolist(),
        "confusion_matrix_labels": LABELS,
    }


def _network_error_pairs(y_true: pd.Series, y_pred: np.ndarray) -> list[dict[str, Any]]:
    focus = pd.DataFrame({"actual": y_true.astype(str).to_numpy(), "predicted": y_pred.astype(str)})
    focus = focus[focus["actual"] == "network_degradation"]
    errors = focus[focus["actual"] != focus["predicted"]]
    if errors.empty:
        return []
    counts = errors.groupby("predicted").size().sort_values(ascending=False)
    denominator = max(1, int((focus["actual"] == "network_degradation").sum()))
    return [
        {"predicted_as": str(label), "count": int(count), "percent_of_network_class": float(count / denominator * 100.0)}
        for label, count in counts.items()
    ]


def _feature_importance(model: Pipeline) -> pd.DataFrame:
    try:
        names = model.named_steps["preprocessing"].get_feature_names_out()
        values = model.named_steps["classifier"].feature_importances_
    except Exception:
        return pd.DataFrame(columns=["feature", "importance"])
    result = pd.DataFrame({"feature": names, "importance": values})
    return result.sort_values("importance", ascending=False).reset_index(drop=True)


def evaluate() -> dict[str, Any]:
    if not TASK60_CANDIDATE.is_file():
        raise FileNotFoundError(f"Task 60 candidate classifier not found: {TASK60_CANDIDATE}")

    # New seed creates different event values and a new set of run-level samples.
    frame = build_replay_dataset(
        runs_per_scenario=RUNS_PER_SCENARIO,
        steps_per_run=STEPS_PER_RUN,
        seed=GENERATOR_SEED,
    )
    train, validation, holdout = split_by_run(frame, seed=SPLIT_SEED)
    assert_disjoint_run_splits(train, validation, holdout)
    train_validation = pd.concat([train, validation], ignore_index=True)

    # Create same-snapshot features before selecting rows. Features are local to
    # each run/step group, so no records from other splits can contribute.
    all_features, numeric_features = _build_features(frame)
    train_validation_mask = frame["run_id"].isin(set(train_validation["run_id"]))
    holdout_mask = frame["run_id"].isin(set(holdout["run_id"]))
    x_train = all_features.loc[train_validation_mask].reset_index(drop=True)
    x_holdout_context = all_features.loc[holdout_mask].reset_index(drop=True)
    y_train = frame.loc[train_validation_mask, TARGET].astype(str).reset_index(drop=True)
    y_holdout = frame.loc[holdout_mask, TARGET].astype(str).reset_index(drop=True)
    holdout_rows = frame.loc[holdout_mask].reset_index(drop=True)

    # Baseline is the frozen Task 60 candidate from the original seed, tested
    # without fitting or modifying it on the independent-seed holdout.
    baseline_model = joblib.load(TASK60_CANDIDATE)
    x_holdout_baseline = holdout_rows[BASE_INPUT_FEATURES]
    baseline_predictions = np.asarray(baseline_model.predict(x_holdout_baseline)).astype(str)
    baseline_metrics = _metrics(y_holdout, baseline_predictions)

    # Train contextual candidate only on the new seed's train + validation runs.
    contextual_model = _make_contextual_pipeline(numeric_features)
    contextual_model.fit(x_train, y_train)
    contextual_predictions = np.asarray(contextual_model.predict(x_holdout_context)).astype(str)
    contextual_metrics = _metrics(y_holdout, contextual_predictions)

    # The comparison is on one shared, independently generated holdout.
    comparison = pd.DataFrame([
        {"model": "task60_frozen_candidate", **{k: baseline_metrics[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1")}},
        {"model": "task67_cross_service_candidate", **{k: contextual_metrics[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1")}},
    ])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    dataset_path = OUTPUT_DIR / "independent_seed_dataset.csv"
    frame.to_csv(dataset_path, index=False)
    split_manifest = {
        "generator_seed": GENERATOR_SEED,
        "split_seed": SPLIT_SEED,
        "runs_per_scenario": RUNS_PER_SCENARIO,
        "steps_per_run": STEPS_PER_RUN,
        "train_run_ids": sorted(train["run_id"].unique().tolist()),
        "validation_run_ids": sorted(validation["run_id"].unique().tolist()),
        "holdout_run_ids": sorted(holdout["run_id"].unique().tolist()),
        "split_records": {"train": int(len(train)), "validation": int(len(validation)), "holdout": int(len(holdout))},
        "run_overlap": False,
    }
    (OUTPUT_DIR / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")
    comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    prediction_frame = holdout_rows[[
        "timestamp", "run_id", "step_index", "service_name", TARGET, "simulator_scenario"
    ]].copy()
    prediction_frame["task60_prediction"] = baseline_predictions
    prediction_frame["task67_prediction"] = contextual_predictions
    prediction_frame["task60_correct"] = prediction_frame[TARGET].astype(str).to_numpy() == baseline_predictions
    prediction_frame["task67_correct"] = prediction_frame[TARGET].astype(str).to_numpy() == contextual_predictions
    prediction_frame.to_csv(OUTPUT_DIR / "holdout_predictions.csv", index=False)

    importance = _feature_importance(contextual_model)
    importance.to_csv(OUTPUT_DIR / "contextual_feature_importance.csv", index=False)
    joblib.dump(contextual_model, CANDIDATE_DIR / "task67_cross_service_classifier_candidate.joblib")

    # Per-service and network-class comparison supports the Task 66 hypothesis.
    by_service_rows = []
    for service, group in prediction_frame.groupby("service_name", sort=True):
        for name, column in (("task60", "task60_correct"), ("task67", "task67_correct")):
            by_service_rows.append({
                "service_name": service,
                "model": name,
                "records": int(len(group)),
                "accuracy": float(group[column].mean()),
            })
    pd.DataFrame(by_service_rows).to_csv(OUTPUT_DIR / "accuracy_by_service.csv", index=False)

    network_holdout = y_holdout == "network_degradation"
    network_summary = {
        "support": int(network_holdout.sum()),
        "task60_recall": float((baseline_predictions[network_holdout.to_numpy()] == "network_degradation").mean()),
        "task67_recall": float((contextual_predictions[network_holdout.to_numpy()] == "network_degradation").mean()),
        "task60_error_destinations": _network_error_pairs(y_holdout, baseline_predictions),
        "task67_error_destinations": _network_error_pairs(y_holdout, contextual_predictions),
    }

    sha256 = _sha256(dataset_path)
    summary = {
        "task": 67,
        "title": "Independent-seed cross-service context feature experiment",
        "evaluation_mode": "offline_independent_seed_holdout",
        "provenance": {
            "generator_seed": GENERATOR_SEED,
            "split_seed": SPLIT_SEED,
            "dataset_sha256": sha256,
            "records": int(len(frame)),
            "runs": int(frame["run_id"].nunique()),
            "holdout_records": int(len(holdout)),
            "holdout_runs": int(holdout["run_id"].nunique()),
            "target": TARGET,
            "label_source": "simulator-generated event_scenario labels",
        },
        "feature_design": {
            "raw_event_features": BASE_INPUT_FEATURES,
            "event_engineered_features": list(ENGINEERED_NUMERIC_FEATURES),
            "cross_service_features": list(CROSS_SERVICE_FEATURES),
            "snapshot_alignment": ["run_id", "step_index", "timestamp"],
            "expected_services_per_snapshot": ["auth-service", "order-service", "payment-service", "database-service"],
            "uses_labels_or_status": False,
            "uses_future_rows": False,
        },
        "models": {
            "task60_frozen_candidate": baseline_metrics,
            "task67_cross_service_candidate": contextual_metrics,
            "task67_minus_task60": {
                metric: float(contextual_metrics[metric] - baseline_metrics[metric])
                for metric in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1")
            },
        },
        "network_degradation_focus": network_summary,
        "promotion_review_status": "EXPERIMENTAL_CANDIDATE_REQUIRES_REVIEW",
        "safety": {
            "production_models_modified": False,
            "task60_candidate_modified": False,
            "api_called": False,
            "sqlite_accessed": False,
            "deployed_inference_changed": False,
        },
        "limitations": [
            "Both models are compared on the same independent-seed holdout, with run-level split isolation.",
            "The Task 67 model is trained only on the new seed's train and validation runs; the holdout is excluded from fitting.",
            "Labels are simulator-generated and do not establish production accuracy.",
            "Task 67 is an experimental candidate; it is not promoted or wired into production or shadow inference.",
            "Cross-service features require aligned telemetry snapshots from all four services; missing-service fallback is not implemented.",
            "The feature hypothesis was informed by prior Task 66 error analysis; the new-seed holdout reduces reuse of the Task 60 holdout but remains within the same simulator family.",
        ],
        "output_dir": str(OUTPUT_DIR),
    }
    (OUTPUT_DIR / "task67_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps({
        "task": 67,
        "holdout_records": int(len(holdout)),
        "holdout_runs": int(holdout["run_id"].nunique()),
        "task60_frozen_candidate": {
            key: baseline_metrics[key] for key in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1")
        },
        "task67_cross_service_candidate": {
            key: contextual_metrics[key] for key in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1")
        },
        "network_degradation_focus": network_summary,
        "promotion_review_status": summary["promotion_review_status"],
        "output_dir": str(OUTPUT_DIR),
    }, indent=2))
    print("Production models, Task 60 candidate, API, SQLite and deployed inference were not modified.")
    print("NOTE: Evaluation labels are simulator-generated, not independent production ground truth.")
    return summary


def main() -> None:
    random.seed(GENERATOR_SEED)
    np.random.seed(GENERATOR_SEED)
    evaluate()


if __name__ == "__main__":
    main()
