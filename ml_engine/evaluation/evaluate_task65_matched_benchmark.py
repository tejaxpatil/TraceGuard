"""Task 65: compare deployed and Task 60 candidate models on one fixed holdout.

This is an offline, read-only evaluation. It does not contact FastAPI, access
SQLite, write model artifacts, or modify production inference behaviour.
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

ROOT = Path(__file__).resolve().parents[2]
TASK60_DIR = ROOT / "reports" / "task60"
CANDIDATE_DIR = TASK60_DIR / "candidates"
OUTPUT_DIR = ROOT / "reports" / "task65"
DATASET_PATH = TASK60_DIR / "controlled_replay_dataset.csv"
SPLIT_PATH = TASK60_DIR / "split_manifest.json"
TASK60_SUMMARY_PATH = TASK60_DIR / "task60_summary.json"

PRODUCTION_CLASSIFIER_PATH = ROOT / "models" / "scenario_classifier.joblib"
PRODUCTION_ANOMALY_PATH = ROOT / "models" / "anomaly_detector.joblib"
CANDIDATE_CLASSIFIER_PATH = CANDIDATE_DIR / "task60_event_classifier_candidate.joblib"
CANDIDATE_ANOMALY_PATH = CANDIDATE_DIR / "task60_anomaly_detector_candidate.joblib"

CLASSIFIER_FEATURES = [
    "cpu_percent", "memory_percent", "latency_ms", "error_rate",
    "request_rate", "service_name",
]
ANOMALY_FEATURES = [
    "cpu_percent", "memory_percent", "latency_ms", "error_rate", "request_rate",
]
CLASSIFIER_TARGET = "event_scenario"
ANOMALY_TARGET = "is_anomaly"


def _require_files(paths: list[Path]) -> None:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Task 65 requires existing Task 60 data and model artifacts. Missing: "
            + ", ".join(missing)
        )


def _classification_metrics(y_true: pd.Series, y_pred: np.ndarray) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    actual = y_true.astype(str).to_numpy()
    predicted = np.asarray(y_pred).astype(str)
    labels = sorted(set(actual.tolist()) | set(predicted.tolist()))
    matrix = confusion_matrix(actual, predicted, labels=labels)
    report = classification_report(
        actual, predicted, labels=labels, output_dict=True, zero_division=0
    )
    overall = {
        "records": int(len(actual)),
        "accuracy": float(accuracy_score(actual, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(actual, predicted, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(actual, predicted, average="weighted", zero_division=0)),
        "labels": labels,
        "confusion_matrix": matrix.astype(int).tolist(),
    }
    per_class = []
    for label in labels:
        values = report[label]
        per_class.append({
            "model": "",
            "class": label,
            "precision": float(values["precision"]),
            "recall": float(values["recall"]),
            "f1": float(values["f1-score"]),
            "support": int(values["support"]),
        })
    return overall, per_class


def _anomaly_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    anomaly_scores: np.ndarray,
) -> dict[str, Any]:
    actual = np.asarray(y_true, dtype=int)
    predicted = np.asarray(y_pred, dtype=int)
    scores = np.asarray(anomaly_scores, dtype=float)
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) else 0.0
    auc = float(roc_auc_score(actual, scores)) if len(np.unique(actual)) == 2 else None
    return {
        "records": int(len(actual)),
        "accuracy": float(accuracy_score(actual, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "specificity": specificity,
        "false_positive_rate": float(1.0 - specificity),
        "roc_auc": auc,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "predicted_anomaly_count": int(predicted.sum()),
    }


def _delta(candidate: dict[str, Any], production: dict[str, Any], keys: list[str]) -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    for key in keys:
        left, right = candidate.get(key), production.get(key)
        result[key] = None if left is None or right is None else float(left - right)
    return result


def load_holdout() -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    _require_files([DATASET_PATH, SPLIT_PATH, TASK60_SUMMARY_PATH])
    frame = pd.read_csv(DATASET_PATH)
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    task60_summary = json.loads(TASK60_SUMMARY_PATH.read_text(encoding="utf-8"))

    required_columns = set(CLASSIFIER_FEATURES + [
        CLASSIFIER_TARGET, ANOMALY_TARGET, "run_id", "scenario_context", "simulator_scenario"
    ])
    missing_columns = required_columns - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Task 60 dataset is missing columns: {sorted(missing_columns)}")

    holdout_ids = set(split.get("holdout_run_ids", []))
    if not holdout_ids:
        raise ValueError("Task 60 split manifest has no holdout_run_ids.")
    train_ids = set(split.get("train_run_ids", []))
    validation_ids = set(split.get("validation_run_ids", []))
    if train_ids & validation_ids or train_ids & holdout_ids or validation_ids & holdout_ids:
        raise ValueError("Task 60 split manifest contains overlapping run IDs.")
    if not holdout_ids.issubset(set(frame["run_id"].astype(str).unique())):
        raise ValueError("Some holdout run IDs from the manifest are absent in the dataset.")

    holdout = frame[frame["run_id"].astype(str).isin(holdout_ids)].copy()
    holdout.reset_index(drop=True, inplace=True)
    if holdout.empty:
        raise ValueError("Task 65 holdout is empty.")
    if holdout[CLASSIFIER_TARGET].isna().any() or holdout[ANOMALY_TARGET].isna().any():
        raise ValueError("Task 65 holdout contains missing ground-truth labels.")
    if set(holdout[ANOMALY_TARGET].astype(int).unique()) != {0, 1}:
        raise ValueError("Task 65 requires both normal and anomalous holdout labels.")

    provenance = {
        "dataset_path": str(DATASET_PATH.relative_to(ROOT)),
        "split_path": str(SPLIT_PATH.relative_to(ROOT)),
        "dataset_sha256": hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest(),
        "holdout_records": int(len(holdout)),
        "holdout_runs": int(holdout["run_id"].nunique()),
        "holdout_run_ids": sorted(holdout_ids),
        "event_scenario_distribution": {
            str(k): int(v) for k, v in holdout[CLASSIFIER_TARGET].value_counts().sort_index().items()
        },
        "anomaly_distribution": {
            str(int(k)): int(v) for k, v in holdout[ANOMALY_TARGET].astype(int).value_counts().sort_index().items()
        },
        "simulator_scenarios": sorted(holdout["simulator_scenario"].astype(str).unique().tolist()),
        "environment": {
            "python": __import__("platform").python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    return holdout, provenance, task60_summary


def evaluate() -> dict[str, Any]:
    _require_files([
        PRODUCTION_CLASSIFIER_PATH, PRODUCTION_ANOMALY_PATH,
        CANDIDATE_CLASSIFIER_PATH, CANDIDATE_ANOMALY_PATH,
    ])
    holdout, provenance, task60_summary = load_holdout()
    classifier_x = holdout[CLASSIFIER_FEATURES]
    anomaly_x = holdout[ANOMALY_FEATURES]
    classifier_y = holdout[CLASSIFIER_TARGET].astype(str)
    anomaly_y = holdout[ANOMALY_TARGET].astype(int)

    production_classifier = joblib.load(PRODUCTION_CLASSIFIER_PATH)
    candidate_classifier = joblib.load(CANDIDATE_CLASSIFIER_PATH)
    production_anomaly = joblib.load(PRODUCTION_ANOMALY_PATH)
    candidate_anomaly = joblib.load(CANDIDATE_ANOMALY_PATH)

    # Both classifier models receive exactly the same event-level feature rows.
    production_class_predictions = production_classifier.predict(classifier_x)
    candidate_class_predictions = candidate_classifier.predict(classifier_x)
    production_class_metrics, production_per_class = _classification_metrics(
        classifier_y, production_class_predictions
    )
    candidate_class_metrics, candidate_per_class = _classification_metrics(
        classifier_y, candidate_class_predictions
    )
    for row in production_per_class:
        row["model"] = "production"
    for row in candidate_per_class:
        row["model"] = "task60_candidate"

    # Production keeps its deployed IsolationForest predict() threshold.
    production_anomaly_predictions = (production_anomaly.predict(anomaly_x) == -1).astype(int)
    production_anomaly_scores = -production_anomaly.decision_function(anomaly_x)

    # Candidate uses the score threshold selected on Task 60 validation data.
    threshold_config = task60_summary.get("anomaly_detector", {}).get("selected_validation_threshold", {})
    threshold = threshold_config.get("threshold")
    if threshold is None:
        raise ValueError("Task 60 summary does not contain its validation-selected anomaly threshold.")
    threshold = float(threshold)
    candidate_anomaly_scores = -candidate_anomaly.decision_function(anomaly_x)
    candidate_anomaly_predictions = (candidate_anomaly_scores > threshold).astype(int)

    production_anomaly_metrics = _anomaly_metrics(
        anomaly_y, production_anomaly_predictions, production_anomaly_scores
    )
    candidate_anomaly_metrics = _anomaly_metrics(
        anomaly_y, candidate_anomaly_predictions, candidate_anomaly_scores
    )

    classifier_comparison = {
        "production": production_class_metrics,
        "task60_candidate": candidate_class_metrics,
        "candidate_minus_production": _delta(
            candidate_class_metrics, production_class_metrics,
            ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"],
        ),
    }
    anomaly_comparison = {
        "production": production_anomaly_metrics,
        "task60_candidate": candidate_anomaly_metrics,
        "candidate_minus_production": _delta(
            candidate_anomaly_metrics, production_anomaly_metrics,
            ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "specificity", "false_positive_rate", "roc_auc"],
        ),
        "candidate_threshold": threshold,
        "threshold_source": "Task 60 validation split; holdout not used for threshold selection",
    }

    paired = holdout[[
        "timestamp", "run_id", "scenario_context", "simulator_scenario", "service_name",
        CLASSIFIER_TARGET, ANOMALY_TARGET,
    ]].copy()
    paired["production_scenario"] = np.asarray(production_class_predictions).astype(str)
    paired["candidate_scenario"] = np.asarray(candidate_class_predictions).astype(str)
    paired["production_anomaly"] = production_anomaly_predictions
    paired["candidate_anomaly"] = candidate_anomaly_predictions
    paired["production_anomaly_score"] = np.asarray(production_anomaly_scores, dtype=float)
    paired["candidate_anomaly_score"] = np.asarray(candidate_anomaly_scores, dtype=float)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"model": "production", **production_class_metrics},
        {"model": "task60_candidate", **candidate_class_metrics},
    ]).drop(columns=["labels", "confusion_matrix"]).to_csv(
        OUTPUT_DIR / "classifier_comparison.csv", index=False
    )
    pd.DataFrame(production_per_class + candidate_per_class).to_csv(
        OUTPUT_DIR / "classifier_per_class.csv", index=False
    )
    pd.DataFrame([
        {"model": "production", **production_anomaly_metrics},
        {"model": "task60_candidate", **candidate_anomaly_metrics},
    ]).to_csv(OUTPUT_DIR / "anomaly_comparison.csv", index=False)
    paired.to_csv(OUTPUT_DIR / "paired_holdout_predictions.csv", index=False)

    summary = {
        "task": 65,
        "title": "Matched Production-versus-Candidate Holdout Benchmark",
        "evaluation_mode": "offline_read_only",
        "provenance": provenance,
        "classifier": classifier_comparison,
        "anomaly_detector": anomaly_comparison,
        "references": {
            "task60_selected_classifier_variant": task60_summary.get("classifier", {}).get("selected_variant"),
            "task60_candidate_holdout": task60_summary.get("classifier", {}).get("holdout_comparison", {}).get(
                task60_summary.get("classifier", {}).get("selected_variant", ""), {}
            ),
            "task60_candidate_anomaly_holdout": task60_summary.get("anomaly_detector", {}).get("candidate_holdout", {}),
        },
        "safety": {
            "production_models_modified": False,
            "candidate_models_modified": False,
            "production_inference_modified": False,
            "api_called": False,
            "sqlite_read_or_written": False,
        },
        "limitations": [
            "The holdout labels are generated by the TraceGuard simulator, not independently adjudicated production incidents.",
            "The deployed classifier was trained under older scenario-context label semantics; it is evaluated here against Task 60 event-level labels.",
            "The production IsolationForest uses its deployed predict() decision threshold; the candidate uses the Task 60 validation-selected score threshold.",
            "Results support controlled offline comparison only and do not authorize automatic model promotion.",
        ],
        "promotion_review_status": "HUMAN_REVIEW_REQUIRED_NO_AUTOMATIC_PROMOTION",
    }
    (OUTPUT_DIR / "task65_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )

    report_lines = [
        "# Task 65 — Matched Production-versus-Candidate Holdout Benchmark",
        "",
        "## Evaluation scope",
        "",
        f"- Holdout records: {provenance['holdout_records']}",
        f"- Independent replay runs: {provenance['holdout_runs']}",
        f"- Dataset SHA-256: `{provenance['dataset_sha256']}`",
        "- Both production and candidate models received the same holdout event rows.",
        "- Evaluation is offline and read-only; no API or SQLite access occurred.",
        "",
        "## Scenario classifier",
        "",
        "| Metric | Production | Task 60 candidate | Candidate − production |",
        "|---|---:|---:|---:|",
    ]
    for metric in ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"]:
        p = production_class_metrics[metric]
        c = candidate_class_metrics[metric]
        report_lines.append(f"| {metric} | {p:.4f} | {c:.4f} | {c - p:+.4f} |")
    report_lines += [
        "",
        "## Anomaly detector",
        "",
        "| Metric | Production | Task 60 candidate | Candidate − production |",
        "|---|---:|---:|---:|",
    ]
    for metric in ["balanced_accuracy", "precision", "recall", "f1", "specificity", "false_positive_rate", "roc_auc"]:
        p = production_anomaly_metrics[metric]
        c = candidate_anomaly_metrics[metric]
        if p is None or c is None:
            report_lines.append(f"| {metric} | {p} | {c} | n/a |")
        else:
            report_lines.append(f"| {metric} | {p:.4f} | {c:.4f} | {c - p:+.4f} |")
    report_lines += [
        "",
        f"Candidate anomaly threshold: `{threshold:.12f}` (selected on validation data).",
        "",
        "## Promotion review",
        "",
        "**HUMAN_REVIEW_REQUIRED_NO_AUTOMATIC_PROMOTION**",
        "",
        "The benchmark provides a direct, same-holdout comparison, but the labels are simulator-generated and the deployed classifier has older scenario-context training semantics. Do not promote either candidate from this report alone.",
        "",
        "## Limitations",
        "",
    ] + [f"- {item}" for item in summary["limitations"]] + [
        "",
        "## Generated files",
        "",
        "- `task65_summary.json`",
        "- `classifier_comparison.csv`",
        "- `classifier_per_class.csv`",
        "- `anomaly_comparison.csv`",
        "- `paired_holdout_predictions.csv`",
        "",
    ]
    (OUTPUT_DIR / "TASK65_MATCHED_BENCHMARK.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )
    return summary


def main() -> None:
    summary = evaluate()
    print(json.dumps({
        "task": summary["task"],
        "holdout_records": summary["provenance"]["holdout_records"],
        "holdout_runs": summary["provenance"]["holdout_runs"],
        "classifier": summary["classifier"],
        "anomaly_detector": summary["anomaly_detector"],
        "promotion_review_status": summary["promotion_review_status"],
        "output_dir": str(OUTPUT_DIR),
    }, indent=2, allow_nan=False))
    print("\nProduction and candidate models were not modified.")
    print("No API calls or SQLite access were performed.")
    print("NOTE: Holdout labels are simulator-generated, not production ground truth.")


if __name__ == "__main__":
    main()
