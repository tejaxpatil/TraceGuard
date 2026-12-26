"""Task 60: deterministic, run-isolated scenario replay and anomaly calibration.

This experiment is offline. It imports the project's simulator generator but does
not send telemetry to FastAPI, write to SQLite, or replace deployed model files.
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml_engine.preprocessing.event_features import (
    ENGINEERED_NUMERIC_FEATURES,
    EventFeatureEngineer,
)
from simulator.run import SERVICES, generate_event

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "reports" / "task60"
CANDIDATE_DIR = REPORT_DIR / "candidates"
SCENARIOS = (
    "none",
    "database_failure",
    "database_saturation",
    "payment_latency",
    "auth_cpu_spike",
    "network_degradation",
)
SCENARIO_CONTEXT = {"none": "normal"}
RAW_NUMERIC_FEATURES = [
    "cpu_percent", "memory_percent", "latency_ms", "error_rate", "request_rate"
]
CATEGORICAL_FEATURES = ["service_name"]
MODEL_INPUT_FEATURES = RAW_NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "event_scenario"
TARGET_FALSE_POSITIVE_RATES = [0.01, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25]
SEED = 42


def build_replay_dataset(
    runs_per_scenario: int = 30,
    steps_per_run: int = 20,
    seed: int = SEED,
) -> pd.DataFrame:
    """Generate repeatable multi-run telemetry without contacting the API.

    Each run is generated with an independent deterministic random seed. Every
    four-service batch shares a timestamp, and run_id is retained for splitting.
    """
    if runs_per_scenario < 5:
        raise ValueError("At least 5 runs per scenario are required for a 60/20/20 split.")
    if steps_per_run < 1:
        raise ValueError("steps_per_run must be at least 1.")

    rows: list[dict[str, Any]] = []
    epoch = datetime(2026, 1, 1, tzinfo=timezone.utc)

    for scenario_index, simulator_scenario in enumerate(SCENARIOS):
        context = SCENARIO_CONTEXT.get(simulator_scenario, simulator_scenario)
        for run_index in range(runs_per_scenario):
            run_id = f"{context}-run-{run_index + 1:03d}"
            run_seed = seed + scenario_index * 100_003 + run_index * 997
            random.seed(run_seed)
            # A deterministic, non-overlapping time window per run.
            run_start = epoch + timedelta(days=scenario_index * 100 + run_index)

            for step_index in range(steps_per_run):
                batch_timestamp = (run_start + timedelta(seconds=step_index * 30)).isoformat()
                for service in SERVICES:
                    event = generate_event(service, simulator_scenario)
                    event["timestamp"] = batch_timestamp
                    event["scenario_context"] = context
                    event["simulator_scenario"] = simulator_scenario
                    event["run_id"] = run_id
                    event["step_index"] = step_index
                    # Re-label at service-event level, matching Task 58 policy.
                    event["event_scenario"] = context if event["status"] == "degraded" else "normal"
                    event["is_anomaly"] = int(event["status"] == "degraded")
                    rows.append(event)

    frame = pd.DataFrame(rows)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).astype(str)
    return frame


def split_by_run(
    frame: pd.DataFrame, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create disjoint 60/20/20 splits by complete run, within each context."""
    train_ids: list[str] = []
    validation_ids: list[str] = []
    holdout_ids: list[str] = []
    rng = random.Random(seed)

    for _context, group in frame.groupby("scenario_context", sort=True):
        run_ids = sorted(group["run_id"].unique().tolist())
        if len(run_ids) < 5:
            raise ValueError("Each scenario context needs at least 5 independent runs.")
        rng.shuffle(run_ids)
        n_train = int(len(run_ids) * 0.60)
        n_validation = int(len(run_ids) * 0.20)
        n_train = max(1, n_train)
        n_validation = max(1, n_validation)
        if n_train + n_validation >= len(run_ids):
            n_validation = len(run_ids) - n_train - 1
        train_ids.extend(run_ids[:n_train])
        validation_ids.extend(run_ids[n_train:n_train + n_validation])
        holdout_ids.extend(run_ids[n_train + n_validation:])

    train = frame[frame["run_id"].isin(train_ids)].copy()
    validation = frame[frame["run_id"].isin(validation_ids)].copy()
    holdout = frame[frame["run_id"].isin(holdout_ids)].copy()

    train_runs, validation_runs, holdout_runs = set(train_ids), set(validation_ids), set(holdout_ids)
    if train_runs & validation_runs or train_runs & holdout_runs or validation_runs & holdout_runs:
        raise RuntimeError("Run leakage detected between replay splits.")
    return train, validation, holdout


def classifier_pipeline(engineered: bool) -> Pipeline:
    if engineered:
        numeric_features = ENGINEERED_NUMERIC_FEATURES
        steps: list[tuple[str, Any]] = [("feature_engineering", EventFeatureEngineer())]
    else:
        numeric_features = RAW_NUMERIC_FEATURES
        steps = []

    preprocessing = ColumnTransformer(
        transformers=[
            ("service", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numeric", "passthrough", numeric_features),
        ]
    )
    steps.extend([
        ("preprocessing", preprocessing),
        ("classifier", RandomForestClassifier(
            n_estimators=400,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
        )),
    ])
    return Pipeline(steps)


def classifier_metrics(model: Pipeline, frame: pd.DataFrame) -> dict[str, Any]:
    actual = frame[TARGET].astype(str)
    predicted = model.predict(frame[MODEL_INPUT_FEATURES])
    labels = sorted(set(actual.unique()) | set(predicted))
    matrix = confusion_matrix(actual, predicted, labels=labels)
    report = classification_report(actual, predicted, labels=labels, output_dict=True, zero_division=0)
    return {
        "records": int(len(frame)),
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(actual, predicted, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(actual, predicted, average="weighted", zero_division=0)),
        "labels": labels,
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "predictions": predicted,
    }


def make_anomaly_pipeline(contamination: float | str) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("isolation_forest", IsolationForest(
            n_estimators=300,
            contamination=contamination,
            random_state=SEED,
            n_jobs=-1,
        )),
    ])


def anomaly_metrics(y_true: np.ndarray, y_pred: np.ndarray, anomaly_scores: np.ndarray) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) else 0.0
    return {
        "records": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "specificity": specificity,
        "false_positive_rate": float(1.0 - specificity),
        "roc_auc": float(roc_auc_score(y_true, anomaly_scores)) if len(np.unique(y_true)) == 2 else None,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "predicted_anomaly_count": int(np.sum(y_pred)),
    }


def calibrate_thresholds(
    detector: Pipeline,
    validation: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Calibrate score cut-offs using validation-normal records only.

    Higher anomaly scores mean more anomalous. A threshold is selected on the
    validation split by balanced accuracy; the holdout is never used to select it.
    """
    normal_validation = validation[validation["is_anomaly"] == 0]
    if normal_validation.empty:
        raise ValueError("No normal records in validation split for threshold calibration.")

    x_validation = validation[RAW_NUMERIC_FEATURES]
    y_validation = validation["is_anomaly"].astype(int).to_numpy()
    scores_validation = -detector.decision_function(x_validation)
    normal_scores = -detector.decision_function(normal_validation[RAW_NUMERIC_FEATURES])

    rows: list[dict[str, Any]] = []
    candidates: list[tuple[float, float, float, dict[str, Any]]] = []
    for target_fpr in TARGET_FALSE_POSITIVE_RATES:
        threshold = float(np.quantile(normal_scores, 1.0 - target_fpr, method="higher"))
        predictions = (scores_validation > threshold).astype(int)
        metrics = anomaly_metrics(y_validation, predictions, scores_validation)
        normal_mask = y_validation == 0
        measured_validation_fpr = float(predictions[normal_mask].mean()) if normal_mask.any() else 0.0
        row = {
            "target_false_positive_rate": target_fpr,
            "threshold": threshold,
            "validation_false_positive_rate": measured_validation_fpr,
            "validation_balanced_accuracy": metrics["balanced_accuracy"],
            "validation_precision": metrics["precision"],
            "validation_recall": metrics["recall"],
            "validation_f1": metrics["f1"],
            "validation_specificity": metrics["specificity"],
        }
        rows.append(row)
        # Predeclared choice: maximize validation balanced accuracy; tie-break on lower FPR.
        candidates.append((metrics["balanced_accuracy"], -measured_validation_fpr, threshold, row))

    selected = max(candidates, key=lambda item: (item[0], item[1]))[3]
    return pd.DataFrame(rows), selected


def evaluate_per_scenario(holdout: pd.DataFrame, predictions: np.ndarray) -> pd.DataFrame:
    frame = holdout.copy()
    frame["predicted_anomaly"] = predictions
    affected = frame[frame["is_anomaly"] == 1]
    rows = []
    for scenario, group in affected.groupby("scenario_context", sort=True):
        rows.append({
            "scenario": scenario,
            "affected_records": int(len(group)),
            "detected_records": int(group["predicted_anomaly"].sum()),
            "recall": float(group["predicted_anomaly"].mean()),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled TraceGuard scenario replay and calibration.")
    parser.add_argument("--runs-per-scenario", type=int, default=30)
    parser.add_argument("--steps-per-run", type=int, default=20)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args()

    if args.runs_per_scenario < 5 or args.steps_per_run < 1:
        parser.error("--runs-per-scenario must be >= 5 and --steps-per-run must be >= 1")

    output_dir = args.output_dir.resolve()
    candidate_dir = output_dir / "candidates"
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_dir.mkdir(parents=True, exist_ok=True)

    frame = build_replay_dataset(args.runs_per_scenario, args.steps_per_run, args.seed)
    train, validation, holdout = split_by_run(frame, args.seed)

    print("TRACEGUARD — TASK 60 CONTROLLED SCENARIO REPLAY")
    print(f"Rows: {len(frame)} | scenarios: {frame['scenario_context'].nunique()} | services: {frame['service_name'].nunique()}")
    print(f"Runs/scenario: {args.runs_per_scenario} | steps/run: {args.steps_per_run}")
    print(f"Split by complete run: train={len(train)} validation={len(validation)} holdout={len(holdout)}")
    print(f"Event labels: {frame[TARGET].value_counts().sort_index().to_dict()}")
    print(f"Anomaly prevalence: {frame['is_anomaly'].mean():.4f}")
    print("Offline only: no API calls, SQLite writes, or production model changes.")

    frame.to_csv(output_dir / "controlled_replay_dataset.csv", index=False)
    split_manifest = {
        "train_run_ids": sorted(train["run_id"].unique().tolist()),
        "validation_run_ids": sorted(validation["run_id"].unique().tolist()),
        "holdout_run_ids": sorted(holdout["run_id"].unique().tolist()),
    }
    (output_dir / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")

    # Classifier: compare raw vs engineered input; select on validation macro-F1.
    classifier_validation: dict[str, dict[str, Any]] = {}
    for name, engineered in [("raw_features", False), ("engineered_features", True)]:
        model = classifier_pipeline(engineered)
        model.fit(train[MODEL_INPUT_FEATURES], train[TARGET].astype(str))
        metrics = classifier_metrics(model, validation)
        classifier_validation[name] = {k: v for k, v in metrics.items() if k != "predictions"}
        print(f"Classifier {name}: validation macro-F1={metrics['macro_f1']:.4f} accuracy={metrics['accuracy']:.4f}")

    selected_classifier_name = max(classifier_validation, key=lambda key: classifier_validation[key]["macro_f1"])
    selected_engineered = selected_classifier_name == "engineered_features"
    classifier_train = pd.concat([train, validation], ignore_index=True)
    selected_classifier = classifier_pipeline(selected_engineered)
    selected_classifier.fit(classifier_train[MODEL_INPUT_FEATURES], classifier_train[TARGET].astype(str))
    selected_classifier_holdout = classifier_metrics(selected_classifier, holdout)
    selected_classifier_predictions = selected_classifier_holdout.pop("predictions")
    joblib.dump(selected_classifier, candidate_dir / "task60_event_classifier_candidate.joblib")

    # For transparency, evaluate both feature variants on the same untouched holdout.
    classifier_holdout_comparison = {}
    for name, engineered in [("raw_features", False), ("engineered_features", True)]:
        model = classifier_pipeline(engineered)
        model.fit(classifier_train[MODEL_INPUT_FEATURES], classifier_train[TARGET].astype(str))
        metrics = classifier_metrics(model, holdout)
        preds = metrics.pop("predictions")
        classifier_holdout_comparison[name] = metrics
        if name == selected_classifier_name:
            classifier_holdout_report = pd.DataFrame(metrics["classification_report"]).T
            classifier_holdout_report.to_csv(output_dir / "classifier_holdout_report.csv")
            labels = metrics["labels"]
            pd.DataFrame(
                metrics["confusion_matrix"],
                index=[f"actual_{label}" for label in labels],
                columns=[f"predicted_{label}" for label in labels],
            ).to_csv(output_dir / "classifier_holdout_confusion_matrix.csv")
            pred_frame = holdout[["timestamp", "run_id", "scenario_context", "service_name", TARGET]].copy()
            pred_frame["predicted_event_scenario"] = preds
            pred_frame.to_csv(output_dir / "classifier_holdout_predictions.csv", index=False)

    pd.DataFrame([
        {"feature_variant": name, "validation_macro_f1": metrics["macro_f1"], "validation_accuracy": metrics["accuracy"]}
        for name, metrics in classifier_validation.items()
    ]).to_csv(output_dir / "classifier_validation_comparison.csv", index=False)

    # Anomaly detector: fit on training-normal observations only.
    train_normal = train[train["is_anomaly"] == 0]
    if len(train_normal) < 50:
        raise ValueError("Insufficient training-normal replay rows for Isolation Forest.")
    x_train_normal = train_normal[RAW_NUMERIC_FEATURES]
    anomaly_candidate = make_anomaly_pipeline("auto")
    anomaly_candidate.fit(x_train_normal)
    calibration_frame, selected_calibration = calibrate_thresholds(anomaly_candidate, validation)
    calibration_frame.to_csv(output_dir / "anomaly_threshold_calibration.csv", index=False)

    # Final holdout is evaluated once at the validation-selected score threshold.
    x_holdout = holdout[RAW_NUMERIC_FEATURES]
    y_holdout = holdout["is_anomaly"].astype(int).to_numpy()
    candidate_scores = -anomaly_candidate.decision_function(x_holdout)
    candidate_predictions = (candidate_scores > float(selected_calibration["threshold"])).astype(int)
    candidate_holdout_metrics = anomaly_metrics(y_holdout, candidate_predictions, candidate_scores)
    candidate_holdout_metrics["selected_threshold"] = float(selected_calibration["threshold"])
    candidate_holdout_metrics["selected_target_false_positive_rate"] = float(selected_calibration["target_false_positive_rate"])
    candidate_holdout_metrics["validation_balanced_accuracy_at_selected_threshold"] = float(selected_calibration["validation_balanced_accuracy"])
    joblib.dump(anomaly_candidate, candidate_dir / "task60_anomaly_detector_candidate.joblib")

    # Reference baseline uses same train-normal rows and IsolationForest contamination=0.25.
    baseline_detector = make_anomaly_pipeline(0.25)
    baseline_detector.fit(x_train_normal)
    baseline_scores = -baseline_detector.decision_function(x_holdout)
    baseline_predictions = (baseline_detector.predict(x_holdout) == -1).astype(int)
    baseline_holdout_metrics = anomaly_metrics(y_holdout, baseline_predictions, baseline_scores)

    pd.DataFrame([
        {"model": "calibrated_candidate", **candidate_holdout_metrics},
        {"model": "contamination_0_25_baseline", **baseline_holdout_metrics},
    ]).to_csv(output_dir / "anomaly_holdout_comparison.csv", index=False)
    evaluate_per_scenario(holdout, candidate_predictions).to_csv(
        output_dir / "anomaly_candidate_recall_by_scenario.csv", index=False
    )
    anomaly_predictions_frame = holdout[[
        "timestamp", "run_id", "scenario_context", "service_name", "status", "is_anomaly"
    ]].copy()
    anomaly_predictions_frame["candidate_anomaly_score"] = candidate_scores
    anomaly_predictions_frame["candidate_predicted_anomaly"] = candidate_predictions
    anomaly_predictions_frame["baseline_anomaly_score"] = baseline_scores
    anomaly_predictions_frame["baseline_predicted_anomaly"] = baseline_predictions
    anomaly_predictions_frame.to_csv(output_dir / "anomaly_holdout_predictions.csv", index=False)

    manifest = {
        "seed": args.seed,
        "runs_per_scenario": args.runs_per_scenario,
        "steps_per_run": args.steps_per_run,
        "records": int(len(frame)),
        "scenario_context_counts": {str(k): int(v) for k, v in frame["scenario_context"].value_counts().sort_index().items()},
        "event_scenario_counts": {str(k): int(v) for k, v in frame[TARGET].value_counts().sort_index().items()},
        "status_counts": {str(k): int(v) for k, v in frame["status"].value_counts().sort_index().items()},
        "anomaly_prevalence": float(frame["is_anomaly"].mean()),
        "split_records": {"train": int(len(train)), "validation": int(len(validation)), "holdout": int(len(holdout))},
        "split_method": "60/20/20 by complete independent run within each scenario context",
        "classifier": {
            "validation_results": classifier_validation,
            "selected_variant": selected_classifier_name,
            "holdout_comparison": classifier_holdout_comparison,
        },
        "anomaly_detector": {
            "threshold_grid": TARGET_FALSE_POSITIVE_RATES,
            "selected_validation_threshold": selected_calibration,
            "candidate_holdout": candidate_holdout_metrics,
            "contamination_0_25_baseline_holdout": baseline_holdout_metrics,
        },
        "safety": {
            "deployed_models_modified": False,
            "production_inference_modified": False,
            "api_called": False,
            "sqlite_written": False,
        },
        "limitations": [
            "Synthetic simulator replay measures performance on the simulator's generated distributions, not production ground truth.",
            "Thresholds are selected on validation-normal data and validation balanced accuracy; final holdout is not used for selection.",
            "The calibrated candidate Isolation Forest uses the training-normal records and a validation-calibrated score threshold.",
            "Independent run splitting prevents records from the same replay run crossing train, validation, and holdout.",
        ],
    }
    (output_dir / "task60_summary.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\nCLASSIFIER FINAL HOLDOUT")
    print(f"Selected variant: {selected_classifier_name}")
    for name, metrics in classifier_holdout_comparison.items():
        print(f"{name:22s} accuracy={metrics['accuracy']:.4f} macro-F1={metrics['macro_f1']:.4f}")
    print("\nANOMALY THRESHOLD CALIBRATION")
    print(f"Selected target FPR: {selected_calibration['target_false_positive_rate']:.3f}")
    print(f"Selected score threshold: {selected_calibration['threshold']:.6f}")
    print(f"Validation balanced accuracy: {selected_calibration['validation_balanced_accuracy']:.4f}")
    print("\nANOMALY FINAL HOLDOUT")
    print(f"Calibrated candidate: balanced_accuracy={candidate_holdout_metrics['balanced_accuracy']:.4f} "
          f"F1={candidate_holdout_metrics['f1']:.4f} recall={candidate_holdout_metrics['recall']:.4f} "
          f"specificity={candidate_holdout_metrics['specificity']:.4f}")
    print(f"Contamination 0.25 baseline: balanced_accuracy={baseline_holdout_metrics['balanced_accuracy']:.4f} "
          f"F1={baseline_holdout_metrics['f1']:.4f} recall={baseline_holdout_metrics['recall']:.4f} "
          f"specificity={baseline_holdout_metrics['specificity']:.4f}")
    print(f"\nReports and candidate models written to: {output_dir}")
    print("Deployed models, API decisions, alerts, and SQLite data were not modified.")
    print("NOTE: These are synthetic replay results, not production performance claims.")


if __name__ == "__main__":
    main()
