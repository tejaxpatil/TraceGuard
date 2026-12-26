"""Reproducible holdout evaluation for TraceGuard's saved ML models.

Run from the TraceGuard project root:
    python -m ml_engine.evaluation.run_comprehensive_evaluation

This script never overwrites deployed model artifacts. It writes reports to
reports/task56/ and evaluates:
1) the saved scenario classifier on the same per-scenario chronological
   80/20 split used by train_classifier.py; and
2) Isolation Forest using a chronological 80/20 split of healthy normal
   telemetry. Each detector is fitted only on the training-normal fold and
   tested on held-out normal telemetry plus all labelled synthetic fault
   records. The deployed anomaly_detector.joblib is not modified.
"""
from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import IsolationForest
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT / "data" / "processed" / "traceguard_dataset.csv"
CLASSIFIER_PATH = ROOT / "models" / "scenario_classifier.joblib"
ANOMALY_MODEL_PATH = ROOT / "models" / "anomaly_detector.joblib"
REPORT_DIR = ROOT / "reports" / "task56"

CLASSIFIER_FEATURES = [
    "cpu_percent",
    "memory_percent",
    "latency_ms",
    "error_rate",
    "request_rate",
    "service_name",
]
ANOMALY_FEATURES = [
    "cpu_percent",
    "memory_percent",
    "latency_ms",
    "error_rate",
    "request_rate",
]
TARGET = "scenario"
CONTAMINATION_VALUES = [0.05, 0.10, 0.15, 0.20, 0.25]
DEPLOYED_CONTAMINATION = 0.25
RANDOM_STATE = 42


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if pd.isna(value):
        return None
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(_json_safe(payload), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _validate_inputs() -> pd.DataFrame:
    required = set(
        CLASSIFIER_FEATURES + ANOMALY_FEATURES + [TARGET, "timestamp", "status"]
    )
    for path in (DATASET_PATH, CLASSIFIER_PATH, ANOMALY_MODEL_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required TraceGuard artifact not found: {path}")

    df = pd.read_csv(DATASET_PATH)
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    if df["timestamp"].isna().any():
        raise ValueError("Dataset contains invalid or missing timestamps.")
    if df[TARGET].isna().any():
        raise ValueError("Dataset contains missing scenario labels.")
    if not set(df["status"].unique()).issubset({"healthy", "degraded", "down"}):
        raise ValueError("Dataset contains unknown service status values.")
    return df


def _chronological_classifier_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    for _, group in df.groupby(TARGET, sort=True):
        group = group.sort_values("timestamp").reset_index(drop=True)
        split_index = int(len(group) * 0.8)
        if split_index <= 0 or split_index >= len(group):
            raise ValueError("Each scenario needs at least two records for an 80/20 split.")
        train_parts.append(group.iloc[:split_index])
        test_parts.append(group.iloc[split_index:])
    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True),
    )


def _evaluate_classifier(df: pd.DataFrame) -> dict[str, Any]:
    train_df, test_df = _chronological_classifier_split(df)
    model = joblib.load(CLASSIFIER_PATH)

    X_train = train_df[CLASSIFIER_FEATURES]
    y_train = train_df[TARGET].astype(str)
    X_test = test_df[CLASSIFIER_FEATURES]
    y_test = test_df[TARGET].astype(str)

    predictions = model.predict(X_test).astype(str)
    probabilities = model.predict_proba(X_test)
    classes = [str(value) for value in model.classes_]
    confidence = probabilities.max(axis=1)
    labels = sorted(df[TARGET].astype(str).unique())

    report = classification_report(
        y_test, predictions, labels=labels, output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(y_test, predictions, labels=labels)

    # Feature-independent most-frequent baseline, fitted only on the training labels.
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(np.zeros((len(y_train), 1)), y_train)
    baseline_predictions = baseline.predict(np.zeros((len(y_test), 1)))

    report_rows = {
        name: (values if isinstance(values, dict) else {"score": values})
        for name, values in report.items()
    }
    report_df = pd.DataFrame.from_dict(report_rows, orient="index")
    report_df.index.name = "class_or_average"
    report_df.to_csv(REPORT_DIR / "classifier_classification_report.csv")

    matrix_df = pd.DataFrame(
        matrix,
        index=[f"actual_{label}" for label in labels],
        columns=[f"predicted_{label}" for label in labels],
    )
    matrix_df.to_csv(REPORT_DIR / "classifier_confusion_matrix.csv", index_label="actual")

    prediction_df = test_df[["timestamp", "service_name", TARGET]].copy()
    prediction_df = prediction_df.rename(columns={TARGET: "actual_scenario"})
    prediction_df["predicted_scenario"] = predictions
    prediction_df["top_class_probability"] = confidence
    prediction_df["correct"] = prediction_df["actual_scenario"] == prediction_df["predicted_scenario"]
    prediction_df.to_csv(REPORT_DIR / "classifier_predictions.csv", index=False)

    importance = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="f1_macro",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    importance_df = pd.DataFrame(
        {
            "feature": CLASSIFIER_FEATURES,
            "importance_mean": importance.importances_mean,
            "importance_std": importance.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    importance_df.to_csv(REPORT_DIR / "classifier_permutation_importance.csv", index=False)

    metrics = {
        "model": "scenario_classifier.joblib",
        "evaluation_method": "per-scenario chronological 80/20 split; saved model evaluated on the later 20% of each scenario",
        "training_records": len(train_df),
        "test_records": len(test_df),
        "labels": labels,
        "accuracy": accuracy_score(y_test, predictions),
        "macro_precision": precision_score(y_test, predictions, average="macro", zero_division=0),
        "macro_recall": recall_score(y_test, predictions, average="macro", zero_division=0),
        "macro_f1": f1_score(y_test, predictions, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_test, predictions, average="weighted", zero_division=0),
        "mean_top_class_probability": float(np.mean(confidence)),
        "confidence_note": "Top-class predict_proba values are not calibrated confidence estimates.",
        "majority_baseline_accuracy": accuracy_score(y_test, baseline_predictions),
        "majority_baseline_macro_f1": f1_score(y_test, baseline_predictions, average="macro", zero_division=0),
        "classification_report": report,
        "confusion_matrix_labels_order": labels,
        "confusion_matrix": matrix.tolist(),
        "class_support": test_df[TARGET].value_counts().sort_index().to_dict(),
        "model_class_order": classes,
    }
    _write_json(REPORT_DIR / "classifier_metrics.json", metrics)
    return metrics


def _build_detector(contamination: float) -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "isolation_forest",
                IsolationForest(
                    n_estimators=200,
                    contamination=contamination,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def _evaluate_anomaly_detector(df: pd.DataFrame) -> dict[str, Any]:
    # Only healthy, labelled-normal observations enter the unsupervised training fold.
    normal_df = df[(df[TARGET] == "normal") & (df["status"] == "healthy")].copy()
    normal_df = normal_df.sort_values("timestamp").reset_index(drop=True)
    split_index = int(len(normal_df) * 0.8)
    if split_index < 20 or split_index >= len(normal_df):
        raise ValueError("Not enough healthy normal telemetry for an 80/20 holdout evaluation.")

    normal_train = normal_df.iloc[:split_index].copy()
    normal_test = normal_df.iloc[split_index:].copy()
    fault_test = df[df[TARGET] != "normal"].copy()
    test_df = pd.concat([normal_test, fault_test], ignore_index=True)

    X_train = normal_train[ANOMALY_FEATURES]
    X_test = test_df[ANOMALY_FEATURES]
    y_true = (test_df[TARGET] != "normal").astype(int).to_numpy()

    comparison_rows: list[dict[str, Any]] = []
    selected_details: dict[str, Any] | None = None
    selected_predictions: np.ndarray | None = None
    selected_scores: np.ndarray | None = None

    for contamination in CONTAMINATION_VALUES:
        detector = _build_detector(contamination)
        detector.fit(X_train)
        raw_predictions = detector.predict(X_test)
        y_pred = (raw_predictions == -1).astype(int)
        decision_scores = -detector.decision_function(X_test)  # higher means more anomalous
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        specificity = float(tn / (tn + fp)) if (tn + fp) else 0.0
        recall = recall_score(y_true, y_pred, zero_division=0)
        row = {
            "contamination": contamination,
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall,
            "f1_score": f1_score(y_true, y_pred, zero_division=0),
            "specificity_normal_recall": specificity,
            "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
            "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
            "roc_auc": roc_auc_score(y_true, decision_scores),
            "average_precision": average_precision_score(y_true, decision_scores),
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
            "predicted_anomaly_count": int(y_pred.sum()),
        }
        comparison_rows.append(row)
        if np.isclose(contamination, DEPLOYED_CONTAMINATION):
            selected_details = row
            selected_predictions = y_pred
            selected_scores = decision_scores

    if selected_details is None or selected_predictions is None or selected_scores is None:
        raise RuntimeError("Configured deployed contamination was not evaluated.")

    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(REPORT_DIR / "anomaly_contamination_comparison.csv", index=False)

    y_true_labels = ["normal" if value == 0 else "synthetic_fault" for value in y_true]
    y_pred_labels = ["normal" if value == 0 else "anomaly" for value in selected_predictions]
    # Use the same label vocabulary for ground truth and predictions.
    y_pred_labels = ["normal" if value == 0 else "synthetic_fault" for value in selected_predictions]
    anomaly_report = classification_report(
        y_true_labels,
        y_pred_labels,
        labels=["normal", "synthetic_fault"],
        output_dict=True,
        zero_division=0,
    )
    anomaly_report_rows = {
        name: (values if isinstance(values, dict) else {"score": values})
        for name, values in anomaly_report.items()
    }
    pd.DataFrame.from_dict(anomaly_report_rows, orient="index").rename_axis(
        "class_or_average"
    ).to_csv(REPORT_DIR / "anomaly_classification_report.csv")

    matrix = confusion_matrix(y_true, selected_predictions, labels=[0, 1])
    pd.DataFrame(
        matrix,
        index=["actual_normal", "actual_synthetic_fault"],
        columns=["predicted_normal", "predicted_anomaly"],
    ).to_csv(REPORT_DIR / "anomaly_confusion_matrix.csv", index_label="actual")

    anomaly_predictions = test_df[["timestamp", "service_name", TARGET, "status"]].copy()
    anomaly_predictions["actual_anomaly"] = y_true
    anomaly_predictions["predicted_anomaly"] = selected_predictions
    anomaly_predictions["anomaly_score_higher_is_more_anomalous"] = selected_scores
    anomaly_predictions.to_csv(REPORT_DIR / "anomaly_predictions.csv", index=False)

    scenario_rows = []
    fault_mask = test_df[TARGET] != "normal"
    fault_predictions = selected_predictions[fault_mask.to_numpy()]
    fault_labels = test_df.loc[fault_mask, TARGET].astype(str).to_numpy()
    for scenario in sorted(np.unique(fault_labels)):
        mask = fault_labels == scenario
        scenario_rows.append(
            {
                "scenario": scenario,
                "records": int(mask.sum()),
                "detected_as_anomaly": int(fault_predictions[mask].sum()),
                "detection_recall": float(fault_predictions[mask].mean()) if mask.any() else 0.0,
            }
        )
    pd.DataFrame(scenario_rows).to_csv(REPORT_DIR / "anomaly_recall_by_scenario.csv", index=False)

    best_row = comparison.sort_values(
        ["f1_score", "balanced_accuracy"], ascending=False
    ).iloc[0].to_dict()
    metrics = {
        "evaluation_method": "chronological 80/20 split of healthy normal telemetry; train only on first 80% of normal records; test on held-out normal records plus all labelled synthetic fault records",
        "training_normal_records": len(normal_train),
        "held_out_normal_records": len(normal_test),
        "synthetic_fault_test_records": len(fault_test),
        "test_records": len(test_df),
        "test_anomaly_prevalence": float(y_true.mean()),
        "evaluated_contamination": DEPLOYED_CONTAMINATION,
        "selected_contamination_metrics": selected_details,
        "best_contamination_by_f1_in_comparison": best_row,
        "classification_report": anomaly_report,
        "confusion_matrix_labels_order": ["normal", "synthetic_fault"],
        "confusion_matrix": matrix.tolist(),
        "limitations": [
            "Evaluation uses labelled synthetic fault telemetry, not production incidents.",
            "The test set contains all synthetic faults and only the held-out normal fold; precision and accuracy depend on this test prevalence.",
            "A separate Isolation Forest is fitted for evaluation. The deployed anomaly_detector.joblib is not changed.",
            "The selected contamination is the current configured value (0.25); comparison results do not automatically change the deployed model.",
        ],
    }
    _write_json(REPORT_DIR / "anomaly_metrics.json", metrics)
    return metrics


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    df = _validate_inputs()

    print("TRACEGUARD — COMPREHENSIVE ML HOLDOUT EVALUATION")
    print(f"Dataset: {DATASET_PATH}")
    print(f"Records: {len(df)} | Scenarios: {df[TARGET].nunique()}")
    print(f"Timestamp range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"Runtime: Python {sys.version.split()[0]} | scikit-learn {sklearn.__version__} | pandas {pd.__version__} | NumPy {np.__version__}")

    classifier_metrics = _evaluate_classifier(df)
    anomaly_metrics = _evaluate_anomaly_detector(df)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(DATASET_PATH.relative_to(ROOT)),
        "dataset_records": len(df),
        "scenario_distribution": df[TARGET].value_counts().sort_index().to_dict(),
        "runtime": {
            "python": sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "classifier": {
            "accuracy": classifier_metrics["accuracy"],
            "macro_f1": classifier_metrics["macro_f1"],
            "weighted_f1": classifier_metrics["weighted_f1"],
            "majority_baseline_accuracy": classifier_metrics["majority_baseline_accuracy"],
            "majority_baseline_macro_f1": classifier_metrics["majority_baseline_macro_f1"],
            "train_records": classifier_metrics["training_records"],
            "test_records": classifier_metrics["test_records"],
        },
        "anomaly_detector": {
            "evaluation_contamination": anomaly_metrics["evaluated_contamination"],
            "precision": anomaly_metrics["selected_contamination_metrics"]["precision"],
            "recall": anomaly_metrics["selected_contamination_metrics"]["recall"],
            "f1_score": anomaly_metrics["selected_contamination_metrics"]["f1_score"],
            "balanced_accuracy": anomaly_metrics["selected_contamination_metrics"]["balanced_accuracy"],
            "specificity_normal_recall": anomaly_metrics["selected_contamination_metrics"]["specificity_normal_recall"],
            "roc_auc": anomaly_metrics["selected_contamination_metrics"]["roc_auc"],
            "training_normal_records": anomaly_metrics["training_normal_records"],
            "test_records": anomaly_metrics["test_records"],
            "test_anomaly_prevalence": anomaly_metrics["test_anomaly_prevalence"],
        },
        "report_directory": str(REPORT_DIR.relative_to(ROOT)),
    }
    _write_json(REPORT_DIR / "evaluation_summary.json", summary)

    print("\nSCENARIO CLASSIFIER")
    print(f"Accuracy: {classifier_metrics['accuracy']:.4f}")
    print(f"Macro F1: {classifier_metrics['macro_f1']:.4f}")
    print(f"Weighted F1: {classifier_metrics['weighted_f1']:.4f}")
    print(f"Majority baseline accuracy: {classifier_metrics['majority_baseline_accuracy']:.4f}")
    print(f"Majority baseline macro F1: {classifier_metrics['majority_baseline_macro_f1']:.4f}")

    print("\nISOLATION FOREST — 0.25 CONTAMINATION")
    chosen = anomaly_metrics["selected_contamination_metrics"]
    print(f"Precision: {chosen['precision']:.4f}")
    print(f"Recall: {chosen['recall']:.4f}")
    print(f"F1: {chosen['f1_score']:.4f}")
    print(f"Balanced accuracy: {chosen['balanced_accuracy']:.4f}")
    print(f"Normal specificity/recall: {chosen['specificity_normal_recall']:.4f}")
    print(f"ROC AUC: {chosen['roc_auc']:.4f}")

    print("\nCONTAMINATION COMPARISON")
    comparison = pd.read_csv(REPORT_DIR / "anomaly_contamination_comparison.csv")
    print(comparison[["contamination", "precision", "recall", "f1_score", "balanced_accuracy"]].to_string(index=False))

    print(f"\nReports written to: {REPORT_DIR}")
    print("Deployed model files were not modified.")
    print("NOTE: Dataset labels represent synthetic scenarios; metrics are not production performance claims.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Evaluation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
