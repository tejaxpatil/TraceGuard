"""Compare raw and engineered features using source-context chronological splits."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml_engine.preprocessing.event_features import EventFeatureEngineer, ENGINEERED_NUMERIC_FEATURES

ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT / "data" / "processed" / "traceguard_event_level_dataset.csv"
REPORT_DIR = ROOT / "reports" / "task58"
CANDIDATE_DIR = REPORT_DIR / "candidates"
RAW_NUMERIC_FEATURES = ["cpu_percent", "memory_percent", "latency_ms", "error_rate", "request_rate"]
CATEGORICAL_FEATURES = ["service_name"]
TARGET = "event_scenario"
CONTAMINATIONS = [0.05, 0.10, 0.15, 0.20, 0.25]
SEED = 42


def chronological_context_split(df: pd.DataFrame):
    """Split unique timestamps within each source scenario context to avoid sibling-row leakage."""
    train_ids, validation_ids, holdout_ids = [], [], []
    timestamps = pd.to_datetime(df["timestamp"], utc=True)
    work = df.copy()
    work["_split_timestamp"] = timestamps

    for _, group in work.groupby("scenario_context", sort=False):
        unique_times = np.array(sorted(group["_split_timestamp"].unique()))
        n = len(unique_times)
        if n < 5:
            raise ValueError("Each scenario context needs at least five distinct timestamps for 60/20/20 splitting.")
        train_end = max(1, int(n * 0.60))
        validation_end = max(train_end + 1, int(n * 0.80))
        validation_end = min(validation_end, n - 1)
        train_times = set(unique_times[:train_end])
        validation_times = set(unique_times[train_end:validation_end])
        holdout_times = set(unique_times[validation_end:])
        train_ids.extend(group.index[group["_split_timestamp"].isin(train_times)].tolist())
        validation_ids.extend(group.index[group["_split_timestamp"].isin(validation_times)].tolist())
        holdout_ids.extend(group.index[group["_split_timestamp"].isin(holdout_times)].tolist())

    return (
        df.loc[sorted(train_ids)].copy(),
        df.loc[sorted(validation_ids)].copy(),
        df.loc[sorted(holdout_ids)].copy(),
    )


def classifier_pipeline(engineered: bool) -> Pipeline:
    if engineered:
        numeric = ENGINEERED_NUMERIC_FEATURES
        steps = [("feature_engineering", EventFeatureEngineer())]
    else:
        numeric = RAW_NUMERIC_FEATURES
        steps = []
    preprocessing = ColumnTransformer(
        transformers=[
            ("service", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numeric", "passthrough", numeric),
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


def classifier_metrics(model: Pipeline, frame: pd.DataFrame) -> dict:
    X = frame[RAW_NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = frame[TARGET].astype(str)
    pred = model.predict(X)
    labels = sorted(pd.concat([y, pd.Series(pred)]).unique())
    matrix = confusion_matrix(y, pred, labels=labels)
    report = classification_report(y, pred, labels=labels, output_dict=True, zero_division=0)
    return {
        "records": int(len(frame)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "classification_report": report,
        "labels": labels,
        "confusion_matrix": matrix.tolist(),
        "predictions": pred,
    }


def anomaly_metrics(model: Pipeline, frame: pd.DataFrame) -> dict:
    y = frame["is_anomaly"].astype(int).to_numpy()
    X = frame[RAW_NUMERIC_FEATURES]
    pred = (model.predict(X) == -1).astype(int)
    anomaly_score = -model.decision_function(X)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "records": int(len(frame)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "normal_specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "false_positive_rate": float(fp / (tn + fp)) if (tn + fp) else 0.0,
        "roc_auc": float(roc_auc_score(y, anomaly_score)) if len(np.unique(y)) == 2 else None,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "predicted_anomaly_count": int(pred.sum()),
        "predictions": pred,
        "scores": anomaly_score,
    }


def make_detector(contamination: float) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("isolation_forest", IsolationForest(
            n_estimators=300,
            contamination=contamination,
            random_state=SEED,
            n_jobs=-1,
        )),
    ])


def main() -> None:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Event-level dataset not found: {DATASET_PATH}. "
            "Run python -m ml_engine.preprocessing.prepare_event_level_dataset first."
        )

    df = pd.read_csv(DATASET_PATH)
    required = set(RAW_NUMERIC_FEATURES + CATEGORICAL_FEATURES + ["timestamp", "scenario_context", TARGET, "is_anomaly"])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Event-level dataset is missing columns: {sorted(missing)}")

    train, validation, holdout = chronological_context_split(df)
    x_features = RAW_NUMERIC_FEATURES + CATEGORICAL_FEATURES
    y_train = train[TARGET].astype(str)
    y_validation = validation[TARGET].astype(str)
    y_holdout = holdout[TARGET].astype(str)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)

    print("TRACEGUARD — TASK 58 EVENT-LEVEL FEATURE EXPERIMENTS")
    print(f"Dataset: {DATASET_PATH}")
    print(f"Rows: {len(df)} | train={len(train)} | validation={len(validation)} | holdout={len(holdout)}")
    print("Split: 60/20/20 chronological within scenario_context, keeping same-timestamp service rows together")
    print(f"Event labels: {df[TARGET].value_counts().sort_index().to_dict()}")
    print(f"Anomaly prevalence: {df['is_anomaly'].mean():.4f}")

    # Train both predeclared feature variants on the training fold; choose only using validation macro-F1.
    classifier_results = {}
    for name, engineered in [("raw_features", False), ("engineered_features", True)]:
        model = classifier_pipeline(engineered)
        model.fit(train[x_features], y_train)
        metrics = classifier_metrics(model, validation)
        classifier_results[name] = {k: v for k, v in metrics.items() if k != "predictions"}
        print(f"Classifier {name:22s} validation macro-F1={metrics['macro_f1']:.4f} accuracy={metrics['accuracy']:.4f}")

    selected_name = max(classifier_results, key=lambda k: classifier_results[k]["macro_f1"])
    selected_engineered = selected_name == "engineered_features"
    combined = pd.concat([train, validation]).sort_values("timestamp")
    selected_classifier = classifier_pipeline(selected_engineered)
    selected_classifier.fit(combined[x_features], combined[TARGET].astype(str))
    holdout_classifier = classifier_metrics(selected_classifier, holdout)
    holdout_classifier.pop("predictions")

    # Also evaluate the two predeclared model variants on the holdout for a transparent paired comparison.
    holdout_classifier_comparison = {}
    for name, engineered in [("raw_features", False), ("engineered_features", True)]:
        model = classifier_pipeline(engineered)
        model.fit(combined[x_features], combined[TARGET].astype(str))
        holdout_metrics = classifier_metrics(model, holdout)
        preds = holdout_metrics.pop("predictions")
        holdout_classifier_comparison[name] = holdout_metrics
        if name == selected_name:
            joblib.dump(model, CANDIDATE_DIR / "event_scenario_classifier_candidate.joblib")
            pred_frame = holdout[["timestamp", "scenario_context", "service_name", TARGET]].copy()
            pred_frame["predicted_event_scenario"] = preds
            pred_frame.to_csv(REPORT_DIR / "classifier_holdout_predictions.csv", index=False)
            labels = holdout_metrics["labels"]
            pd.DataFrame(
                holdout_metrics["confusion_matrix"],
                index=[f"actual_{label}" for label in labels],
                columns=[f"predicted_{label}" for label in labels],
            ).to_csv(REPORT_DIR / "classifier_holdout_confusion_matrix.csv")
            pd.DataFrame(holdout_metrics["classification_report"]).T.to_csv(
                REPORT_DIR / "classifier_holdout_classification_report.csv"
            )

    # Anomaly detector uses status-derived event labels; healthy service observations from fault runs
    # are legitimate normal examples. Validation selects contamination; holdout remains untouched.
    train_normal = train[train["is_anomaly"] == 0]
    validation_normal = validation[validation["is_anomaly"] == 0]
    combined_normal = combined[combined["is_anomaly"] == 0]
    if len(train_normal) < 20 or len(combined_normal) < 20:
        raise ValueError("Insufficient healthy training records for Isolation Forest.")

    contamination_results = {}
    for contamination in [0.05, 0.10, 0.15, 0.20, 0.25]:
        detector = make_detector(contamination)
        detector.fit(train_normal[RAW_NUMERIC_FEATURES])
        metrics = anomaly_metrics(detector, validation)
        contamination_results[str(contamination)] = {k: v for k, v in metrics.items() if k not in {"predictions", "scores"}}
        print(
            f"IsolationForest contamination={contamination:.2f} "
            f"validation balanced-accuracy={metrics['balanced_accuracy']:.4f} "
            f"F1={metrics['f1']:.4f} recall={metrics['recall']:.4f} "
            f"specificity={metrics['normal_specificity']:.4f}"
        )

    selected_contamination = max(
        [float(value) for value in contamination_results],
        key=lambda value: (contamination_results[str(value)]["balanced_accuracy"], -value),
    )
    selected_detector = make_detector(selected_contamination)
    selected_detector.fit(combined_normal[RAW_NUMERIC_FEATURES])
    selected_anomaly_holdout = anomaly_metrics(selected_detector, holdout)
    selected_pred = selected_anomaly_holdout.pop("predictions")
    selected_scores = selected_anomaly_holdout.pop("scores")
    joblib.dump(selected_detector, CANDIDATE_DIR / "event_anomaly_detector_candidate.joblib")

    baseline_detector = make_detector(0.25)
    baseline_detector.fit(combined_normal[RAW_NUMERIC_FEATURES])
    baseline_anomaly_holdout = anomaly_metrics(baseline_detector, holdout)
    baseline_pred = baseline_anomaly_holdout.pop("predictions")
    baseline_anomaly_holdout.pop("scores")

    anomaly_prediction_frame = holdout[["timestamp", "scenario_context", "service_name", "event_scenario", "is_anomaly"]].copy()
    anomaly_prediction_frame["baseline_predicted_anomaly"] = baseline_pred
    anomaly_prediction_frame["selected_predicted_anomaly"] = selected_pred
    anomaly_prediction_frame["selected_anomaly_score"] = selected_scores
    anomaly_prediction_frame.to_csv(REPORT_DIR / "anomaly_holdout_predictions.csv", index=False)

    per_scenario = []
    for scenario, group in holdout[holdout[TARGET] != "normal"].groupby(TARGET):
        idx = group.index
        predicted = pd.Series(selected_pred, index=holdout.index)
        detected = int(predicted.loc[idx].sum())
        per_scenario.append({
            "scenario": scenario,
            "records": int(len(group)),
            "detected_as_anomaly": detected,
            "detection_recall": float(detected / len(group)) if len(group) else 0.0,
        })
    pd.DataFrame(per_scenario).to_csv(REPORT_DIR / "anomaly_recall_by_scenario.csv", index=False)

    summary = {
        "dataset": str(DATASET_PATH),
        "records": int(len(df)),
        "split": {"train": len(train), "validation": len(validation), "holdout": len(holdout), "method": "60/20/20 chronological within scenario_context; same timestamps grouped"},
        "event_scenario_counts": {str(k): int(v) for k, v in df[TARGET].value_counts().items()},
        "anomaly_prevalence": float(df["is_anomaly"].mean()),
        "classifier": {
            "validation_results": classifier_results,
            "selected_by_validation_macro_f1": selected_name,
            "selected_candidate_holdout": holdout_classifier,
            "holdout_comparison": holdout_classifier_comparison,
        },
        "anomaly_detector": {
            "validation_contamination_results": contamination_results,
            "selected_contamination_by_validation_balanced_accuracy": selected_contamination,
            "selected_candidate_holdout": selected_anomaly_holdout,
            "contamination_0_25_holdout": baseline_anomaly_holdout,
        },
        "deployed_models_modified": False,
        "labeling_note": "event_scenario uses scenario_context only for non-healthy rows; healthy service rows are normal. status is excluded from model features.",
        "comparison_note": "Task 56/57 metrics use the earlier run-context labels and are not directly comparable to this corrected per-service event-label objective.",
        "synthetic_data_limitation": "Metrics describe the supplied synthetic telemetry dataset, not production performance.",
    }
    (REPORT_DIR / "task58_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nCLASSIFIER FINAL HOLDOUT")
    print(f"Selected by validation: {selected_name}")
    print(f"Selected candidate macro-F1: {holdout_classifier['macro_f1']:.4f}")
    print("\nISOLATION FOREST FINAL HOLDOUT")
    print(f"Selected contamination: {selected_contamination:.2f}")
    print(f"Selected balanced accuracy: {selected_anomaly_holdout['balanced_accuracy']:.4f}")
    print(f"Selected F1: {selected_anomaly_holdout['f1']:.4f} | Recall: {selected_anomaly_holdout['recall']:.4f} | Specificity: {selected_anomaly_holdout['normal_specificity']:.4f}")
    print(f"\nReports and non-deployed candidates written to: {REPORT_DIR}")
    print("Deployed model files in models/ were not modified.")


if __name__ == "__main__":
    main()
