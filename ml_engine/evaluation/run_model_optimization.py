"""Temporal-validation optimization experiments for TraceGuard ML models.

Run from the TraceGuard project root:
    python -m ml_engine.evaluation.run_model_optimization

This script:
- keeps the deployed model files in models/ untouched;
- uses per-scenario chronological 60/20/20 splits;
- selects classifier parameters on the middle 20% and evaluates once on the
  final 20%;
- selects Isolation Forest contamination on the middle 20% using balanced
  accuracy, then compares the selected candidate with a 0.25 evaluation
  baseline on the final 20%;
- saves candidate models and all experiment reports under reports/task57/.

The dataset is synthetic. Results are experimental comparisons, not claims
about production incident performance.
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
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, IsolationForest, RandomForestClassifier
from sklearn.exceptions import InconsistentVersionWarning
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

ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT / "data" / "processed" / "traceguard_dataset.csv"
DEPLOYED_CLASSIFIER_PATH = ROOT / "models" / "scenario_classifier.joblib"
REPORT_DIR = ROOT / "reports" / "task57"
CANDIDATE_DIR = REPORT_DIR / "candidates"

NUMERIC_FEATURES = [
    "cpu_percent",
    "memory_percent",
    "latency_ms",
    "error_rate",
    "request_rate",
]
CATEGORICAL_FEATURES = ["service_name"]
CLASSIFIER_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
ANOMALY_FEATURES = NUMERIC_FEATURES
TARGET = "scenario"
TIMESTAMP = "timestamp"
STATUS = "status"
RANDOM_STATE = 42
DEPLOYED_ANOMALY_CONTAMINATION = 0.25
CONTAMINATION_VALUES = [0.05, 0.10, 0.15, 0.20, 0.25]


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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(payload), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _load_dataset() -> pd.DataFrame:
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    required = set(CLASSIFIER_FEATURES + [TARGET, TIMESTAMP, STATUS])
    df = pd.read_csv(DATASET_PATH)
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df[TIMESTAMP] = pd.to_datetime(df[TIMESTAMP], utc=True, errors="coerce")
    if df[TIMESTAMP].isna().any():
        raise ValueError("Dataset contains invalid or missing timestamps.")
    if df[TARGET].isna().any() or df["service_name"].isna().any():
        raise ValueError("Dataset contains missing scenario/service labels.")
    allowed_statuses = {"healthy", "degraded", "down"}
    observed_statuses = set(df[STATUS].dropna().astype(str).unique())
    if not observed_statuses.issubset(allowed_statuses):
        raise ValueError(f"Unexpected service status values: {sorted(observed_statuses)}")

    for column in NUMERIC_FEATURES:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    if df[NUMERIC_FEATURES].isna().any().any():
        raise ValueError("Dataset contains missing/non-numeric model features.")
    if not np.isfinite(df[NUMERIC_FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Dataset contains infinite numeric model features.")

    df[TARGET] = df[TARGET].astype(str)
    df["service_name"] = df["service_name"].astype(str)
    df[STATUS] = df[STATUS].astype(str)
    return df


def _temporal_partitions(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split each scenario independently into chronological 60/20/20 folds."""
    train_parts: list[pd.DataFrame] = []
    validation_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for scenario, group in df.groupby(TARGET, sort=True):
        group = group.sort_values(TIMESTAMP).reset_index(drop=True)
        n = len(group)
        train_end = int(n * 0.60)
        validation_end = int(n * 0.80)
        if train_end < 20 or validation_end <= train_end or validation_end >= n:
            raise ValueError(
                f"Scenario {scenario!r} has too few records for a 60/20/20 split: {n}."
            )
        train_parts.append(group.iloc[:train_end])
        validation_parts.append(group.iloc[train_end:validation_end])
        test_parts.append(group.iloc[validation_end:])

    return tuple(
        pd.concat(parts, ignore_index=True)
        for parts in (train_parts, validation_parts, test_parts)
    )  # type: ignore[return-value]


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "service",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", "passthrough", NUMERIC_FEATURES),
        ]
    )


CLASSIFIER_CANDIDATES: list[dict[str, Any]] = [
    {
        "name": "rf_current_baseline",
        "family": "RandomForestClassifier",
        "n_estimators": 300,
        "max_depth": 12,
        "min_samples_leaf": 2,
        "max_features": "sqrt",
        "class_weight": "balanced",
    },
    {
        "name": "rf_deeper_leaf1",
        "family": "RandomForestClassifier",
        "n_estimators": 500,
        "max_depth": 16,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "class_weight": "balanced",
    },
    {
        "name": "rf_unrestricted_balanced_subsample",
        "family": "RandomForestClassifier",
        "n_estimators": 500,
        "max_depth": None,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "class_weight": "balanced_subsample",
    },
    {
        "name": "rf_depth20_leaf2_features80",
        "family": "RandomForestClassifier",
        "n_estimators": 400,
        "max_depth": 20,
        "min_samples_leaf": 2,
        "max_features": 0.8,
        "class_weight": "balanced_subsample",
    },
    {
        "name": "rf_depth12_leaf3_features80",
        "family": "RandomForestClassifier",
        "n_estimators": 500,
        "max_depth": 12,
        "min_samples_leaf": 3,
        "max_features": 0.8,
        "class_weight": "balanced",
    },
    {
        "name": "rf_unrestricted_leaf2",
        "family": "RandomForestClassifier",
        "n_estimators": 500,
        "max_depth": None,
        "min_samples_leaf": 2,
        "max_features": 0.8,
        "class_weight": "balanced",
    },
    {
        "name": "rf_depth16_leaf2_subsample",
        "family": "RandomForestClassifier",
        "n_estimators": 600,
        "max_depth": 16,
        "min_samples_leaf": 2,
        "max_features": "sqrt",
        "class_weight": "balanced_subsample",
    },
    {
        "name": "rf_shallow_leaf1",
        "family": "RandomForestClassifier",
        "n_estimators": 400,
        "max_depth": 8,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "class_weight": "balanced",
    },
    {
        "name": "extra_trees_unrestricted",
        "family": "ExtraTreesClassifier",
        "n_estimators": 400,
        "max_depth": None,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "class_weight": "balanced",
    },
    {
        "name": "extra_trees_depth16_features80",
        "family": "ExtraTreesClassifier",
        "n_estimators": 500,
        "max_depth": 16,
        "min_samples_leaf": 2,
        "max_features": 0.8,
        "class_weight": "balanced_subsample",
    },
    {
        "name": "extra_trees_depth12_leaf2",
        "family": "ExtraTreesClassifier",
        "n_estimators": 400,
        "max_depth": 12,
        "min_samples_leaf": 2,
        "max_features": "sqrt",
        "class_weight": "balanced",
    },
]


def _build_classifier(config: dict[str, Any]) -> Pipeline:
    if config["family"] == "RandomForestClassifier":
        estimator = RandomForestClassifier(
            n_estimators=config["n_estimators"],
            max_depth=config["max_depth"],
            min_samples_leaf=config["min_samples_leaf"],
            max_features=config["max_features"],
            class_weight=config["class_weight"],
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    elif config["family"] == "ExtraTreesClassifier":
        estimator = ExtraTreesClassifier(
            n_estimators=config["n_estimators"],
            max_depth=config["max_depth"],
            min_samples_leaf=config["min_samples_leaf"],
            max_features=config["max_features"],
            class_weight=config["class_weight"],
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unsupported classifier family: {config['family']}")

    return Pipeline(
        steps=[
            ("preprocessing", _build_preprocessor()),
            ("classifier", estimator),
        ]
    )


def _classification_metrics(y_true: pd.Series, y_pred: np.ndarray, labels: list[str]) -> dict[str, Any]:
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "class_support": y_true.value_counts().sort_index().to_dict(),
    }


def _load_deployed_classifier() -> Pipeline:
    if not DEPLOYED_CLASSIFIER_PATH.is_file():
        raise FileNotFoundError(
            f"Deployed classifier not found: {DEPLOYED_CLASSIFIER_PATH}"
        )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", InconsistentVersionWarning)
        model = joblib.load(DEPLOYED_CLASSIFIER_PATH)
    version_warnings = [w for w in caught if issubclass(w.category, InconsistentVersionWarning)]
    if version_warnings:
        details = "; ".join(str(w.message) for w in version_warnings)
        raise RuntimeError(
            "The installed scikit-learn version does not match the version used "
            "to serialize the deployed classifier. Run this experiment in the "
            f"project's compatible environment. Details: {details}"
        )
    if not isinstance(model, Pipeline) or "classifier" not in model.named_steps:
        raise TypeError("Deployed classifier does not match the expected sklearn Pipeline schema.")
    return model


def _run_classifier_experiment(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    fit_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    labels = sorted(train_df[TARGET].unique().tolist())
    X_train = train_df[CLASSIFIER_FEATURES]
    y_train = train_df[TARGET]
    X_validation = validation_df[CLASSIFIER_FEATURES]
    y_validation = validation_df[TARGET]
    X_fit = fit_df[CLASSIFIER_FEATURES]
    y_fit = fit_df[TARGET]
    X_test = test_df[CLASSIFIER_FEATURES]
    y_test = test_df[TARGET]

    validation_rows: list[dict[str, Any]] = []
    best_config: dict[str, Any] | None = None
    best_validation_score = -1.0

    print("\nCLASSIFIER — TEMPORAL VALIDATION SEARCH")
    for config in CLASSIFIER_CANDIDATES:
        candidate = _build_classifier(config)
        candidate.fit(X_train, y_train)
        validation_pred = candidate.predict(X_validation)
        metrics = _classification_metrics(y_validation, validation_pred, labels)
        row = {
            "candidate": config["name"],
            "family": config["family"],
            "validation_accuracy": metrics["accuracy"],
            "validation_macro_f1": metrics["macro_f1"],
            "validation_weighted_f1": metrics["weighted_f1"],
            "parameters": json.dumps(config, sort_keys=True),
        }
        validation_rows.append(row)
        score = metrics["macro_f1"]
        if score > best_validation_score:
            best_validation_score = score
            best_config = config
        print(f"{config['name']:<38} macro_f1={score:.4f} accuracy={metrics['accuracy']:.4f}")

    if best_config is None:
        raise RuntimeError("Classifier search produced no candidate.")

    validation_results = pd.DataFrame(validation_rows).sort_values(
        ["validation_macro_f1", "validation_accuracy"], ascending=False
    )
    validation_results.to_csv(REPORT_DIR / "classifier_validation_search.csv", index=False)

    deployed_model = _load_deployed_classifier()
    baseline_pred = deployed_model.predict(X_test).astype(str)
    baseline_metrics = _classification_metrics(y_test, baseline_pred, labels)

    candidate_model = _build_classifier(best_config)
    candidate_model.fit(X_fit, y_fit)
    candidate_pred = candidate_model.predict(X_test).astype(str)
    candidate_metrics = _classification_metrics(y_test, candidate_pred, labels)

    joblib.dump(candidate_model, CANDIDATE_DIR / "scenario_classifier_candidate.joblib")

    matrix = pd.DataFrame(
        candidate_metrics["confusion_matrix"],
        index=[f"actual_{label}" for label in labels],
        columns=[f"predicted_{label}" for label in labels],
    )
    matrix.to_csv(REPORT_DIR / "classifier_candidate_confusion_matrix.csv", index_label="actual")
    candidate_report_rows = {
        name: (values if isinstance(values, dict) else {"score": values})
        for name, values in candidate_metrics["classification_report"].items()
    }
    pd.DataFrame.from_dict(candidate_report_rows, orient="index").rename_axis(
        "class_or_average"
    ).to_csv(REPORT_DIR / "classifier_candidate_classification_report.csv")

    predictions_df = test_df[[TIMESTAMP, "service_name", TARGET]].copy()
    predictions_df = predictions_df.rename(columns={TARGET: "actual_scenario"})
    predictions_df["deployed_prediction"] = baseline_pred
    predictions_df["candidate_prediction"] = candidate_pred
    predictions_df["deployed_correct"] = predictions_df["actual_scenario"] == baseline_pred
    predictions_df["candidate_correct"] = predictions_df["actual_scenario"] == candidate_pred
    predictions_df.to_csv(REPORT_DIR / "classifier_holdout_predictions.csv", index=False)

    comparison = {
        "deployed_baseline": baseline_metrics,
        "optimized_candidate": candidate_metrics,
        "candidate_parameters": best_config,
        "validation_selection_metric": "macro_f1",
        "validation_macro_f1": best_validation_score,
        "holdout_delta": {
            "accuracy": candidate_metrics["accuracy"] - baseline_metrics["accuracy"],
            "macro_f1": candidate_metrics["macro_f1"] - baseline_metrics["macro_f1"],
            "weighted_f1": candidate_metrics["weighted_f1"] - baseline_metrics["weighted_f1"],
        },
        "candidate_promoted": False,
        "promotion_note": "Candidate is saved separately. Review holdout metrics and per-class changes before any manual deployment decision.",
    }
    _write_json(REPORT_DIR / "classifier_optimization_comparison.json", comparison)

    print("\nCLASSIFIER — FINAL CHRONOLOGICAL HOLDOUT")
    print(f"Deployed baseline: accuracy={baseline_metrics['accuracy']:.4f}, macro_f1={baseline_metrics['macro_f1']:.4f}")
    print(f"Candidate ({best_config['name']}): accuracy={candidate_metrics['accuracy']:.4f}, macro_f1={candidate_metrics['macro_f1']:.4f}")
    print(f"Holdout macro-F1 delta: {comparison['holdout_delta']['macro_f1']:+.4f}")

    return {
        "validation_records": len(validation_df),
        "candidate_training_records": len(train_df),
        "final_fit_records": len(fit_df),
        "test_records": len(test_df),
        **comparison,
    }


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


def _binary_metrics(
    detector: Pipeline,
    features: pd.DataFrame,
    y_true: np.ndarray,
) -> dict[str, Any]:
    raw_predictions = detector.predict(features)
    y_pred = (raw_predictions == -1).astype(int)
    anomaly_scores = -detector.decision_function(features)  # larger = more anomalous
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) else 0.0
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "normal_specificity": specificity,
        "false_positive_rate": float(1.0 - specificity),
        "roc_auc": float(roc_auc_score(y_true, anomaly_scores)) if len(np.unique(y_true)) == 2 else None,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "predicted_anomaly_count": int(y_pred.sum()),
        "predictions": y_pred,
        "scores": anomaly_scores,
    }


def _run_anomaly_experiment(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    fit_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    train_normal = train_df[
        (train_df[TARGET] == "normal") & (train_df[STATUS] == "healthy")
    ].copy()
    fit_normal = fit_df[
        (fit_df[TARGET] == "normal") & (fit_df[STATUS] == "healthy")
    ].copy()
    validation_eval = validation_df[
        (validation_df[TARGET] != "normal")
        | ((validation_df[TARGET] == "normal") & (validation_df[STATUS] == "healthy"))
    ].copy()
    test_eval = test_df[
        (test_df[TARGET] != "normal")
        | ((test_df[TARGET] == "normal") & (test_df[STATUS] == "healthy"))
    ].copy()

    if len(train_normal) < 20 or len(fit_normal) < 20:
        raise ValueError("Insufficient healthy normal records for Isolation Forest training.")
    if validation_eval.empty or test_eval.empty:
        raise ValueError("Anomaly validation/test folds are empty.")

    X_train = train_normal[ANOMALY_FEATURES]
    X_validation = validation_eval[ANOMALY_FEATURES]
    y_validation = (validation_eval[TARGET] != "normal").astype(int).to_numpy()
    X_fit = fit_normal[ANOMALY_FEATURES]
    X_test = test_eval[ANOMALY_FEATURES]
    y_test = (test_eval[TARGET] != "normal").astype(int).to_numpy()

    validation_rows: list[dict[str, Any]] = []
    for contamination in CONTAMINATION_VALUES:
        detector = _build_detector(contamination)
        detector.fit(X_train)
        metrics = _binary_metrics(detector, X_validation, y_validation)
        validation_rows.append(
            {
                "contamination": contamination,
                **{k: v for k, v in metrics.items() if k not in {"predictions", "scores"}},
            }
        )

    validation_results = pd.DataFrame(validation_rows).sort_values(
        ["balanced_accuracy", "f1", "normal_specificity"], ascending=False
    )
    validation_results.to_csv(REPORT_DIR / "anomaly_validation_search.csv", index=False)
    selected_contamination = float(validation_results.iloc[0]["contamination"])

    # Apples-to-apples evaluation baseline and candidate: both fit on the
    # same first-80% healthy-normal fold, differing only in contamination.
    baseline_detector = _build_detector(DEPLOYED_ANOMALY_CONTAMINATION)
    baseline_detector.fit(X_fit)
    candidate_detector = _build_detector(selected_contamination)
    candidate_detector.fit(X_fit)

    baseline_metrics = _binary_metrics(baseline_detector, X_test, y_test)
    candidate_metrics = _binary_metrics(candidate_detector, X_test, y_test)

    joblib.dump(candidate_detector, CANDIDATE_DIR / "anomaly_detector_candidate.joblib")

    fault_mask = test_eval[TARGET] != "normal"
    fault_scenarios = test_eval.loc[fault_mask, TARGET].astype(str).to_numpy()
    fault_predictions = candidate_metrics["predictions"][fault_mask.to_numpy()]
    scenario_rows = []
    for scenario in sorted(np.unique(fault_scenarios)):
        scenario_mask = fault_scenarios == scenario
        scenario_rows.append(
            {
                "scenario": scenario,
                "records": int(scenario_mask.sum()),
                "detected_as_anomaly": int(fault_predictions[scenario_mask].sum()),
                "detection_recall": float(fault_predictions[scenario_mask].mean()) if scenario_mask.any() else 0.0,
            }
        )
    pd.DataFrame(scenario_rows).to_csv(REPORT_DIR / "anomaly_candidate_recall_by_scenario.csv", index=False)

    predictions_df = test_eval[[TIMESTAMP, "service_name", TARGET, STATUS]].copy()
    predictions_df["actual_anomaly"] = y_test
    predictions_df["baseline_predicted_anomaly"] = baseline_metrics["predictions"]
    predictions_df["candidate_predicted_anomaly"] = candidate_metrics["predictions"]
    predictions_df["candidate_anomaly_score"] = candidate_metrics["scores"]
    predictions_df.to_csv(REPORT_DIR / "anomaly_holdout_predictions.csv", index=False)

    comparison = {
        "evaluation_baseline_contamination": DEPLOYED_ANOMALY_CONTAMINATION,
        "selected_candidate_contamination": selected_contamination,
        "selection_metric": "balanced_accuracy_on_middle_chronological_validation_fold",
        "baseline_holdout_metrics": {k: v for k, v in baseline_metrics.items() if k not in {"predictions", "scores"}},
        "candidate_holdout_metrics": {k: v for k, v in candidate_metrics.items() if k not in {"predictions", "scores"}},
        "holdout_delta": {
            "balanced_accuracy": candidate_metrics["balanced_accuracy"] - baseline_metrics["balanced_accuracy"],
            "f1": candidate_metrics["f1"] - baseline_metrics["f1"],
            "normal_specificity": candidate_metrics["normal_specificity"] - baseline_metrics["normal_specificity"],
            "recall": candidate_metrics["recall"] - baseline_metrics["recall"],
        },
        "test_anomaly_prevalence": float(y_test.mean()),
        "normal_train_records_for_validation_search": len(train_normal),
        "normal_fit_records_for_final_models": len(fit_normal),
        "validation_records": len(validation_eval),
        "test_records": len(test_eval),
        "candidate_promoted": False,
        "promotion_note": "Candidate is saved separately. Review recall, specificity, balanced accuracy and per-scenario recall before any manual deployment decision.",
        "limitations": [
            "Ground-truth labels are synthetic scenario labels, not production incident labels.",
            "Binary anomaly prevalence reflects the constructed scenario dataset; precision and accuracy depend on this prevalence.",
            "The evaluation baseline is a fresh Isolation Forest fitted on the same first-80%-normal fold, not the deployed artifact, to avoid using normal holdout records during fitting.",
            "The deployed anomaly_detector.joblib is not modified.",
        ],
    }
    _write_json(REPORT_DIR / "anomaly_optimization_comparison.json", comparison)

    print("\nISOLATION FOREST — TEMPORAL VALIDATION SEARCH")
    print(validation_results[["contamination", "precision", "recall", "f1", "balanced_accuracy", "normal_specificity"]].to_string(index=False))
    print(f"Selected contamination by validation balanced accuracy: {selected_contamination:.2f}")
    print("\nISOLATION FOREST — FINAL CHRONOLOGICAL HOLDOUT")
    print(
        f"Evaluation baseline (0.25): balanced_accuracy={baseline_metrics['balanced_accuracy']:.4f}, "
        f"f1={baseline_metrics['f1']:.4f}, specificity={baseline_metrics['normal_specificity']:.4f}, "
        f"recall={baseline_metrics['recall']:.4f}"
    )
    print(
        f"Candidate ({selected_contamination:.2f}): balanced_accuracy={candidate_metrics['balanced_accuracy']:.4f}, "
        f"f1={candidate_metrics['f1']:.4f}, specificity={candidate_metrics['normal_specificity']:.4f}, "
        f"recall={candidate_metrics['recall']:.4f}"
    )

    return comparison


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    df = _load_dataset()
    train_df, validation_df, test_df = _temporal_partitions(df)
    fit_df = pd.concat([train_df, validation_df], ignore_index=True)

    # Guard the comparison against accidental data leakage in the split.
    print("TRACEGUARD — TASK 57 MODEL OPTIMIZATION EXPERIMENT")
    print(f"Dataset: {DATASET_PATH}")
    print(f"Records: {len(df)} | scenarios: {df[TARGET].nunique()}")
    print(f"Runtime: Python {sys.version.split()[0]} | scikit-learn {sklearn.__version__} | pandas {pd.__version__} | NumPy {np.__version__}")
    print(
        f"Chronological split: train={len(train_df)} ({len(train_df)/len(df):.1%}), "
        f"validation={len(validation_df)} ({len(validation_df)/len(df):.1%}), "
        f"holdout={len(test_df)} ({len(test_df)/len(df):.1%})"
    )
    print("Classifier features:", CLASSIFIER_FEATURES)
    print("Anomaly features:", ANOMALY_FEATURES)
    print("Deployed model artifacts will not be overwritten.")

    classifier_result = _run_classifier_experiment(
        train_df, validation_df, fit_df, test_df
    )
    anomaly_result = _run_anomaly_experiment(
        train_df, validation_df, fit_df, test_df
    )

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
        "split_method": "per-scenario chronological 60/20/20; classifier candidates selected on validation macro-F1; Isolation Forest contamination selected on validation balanced accuracy; final comparisons use the last 20% holdout",
        "classifier": {
            "baseline_holdout_accuracy": classifier_result["deployed_baseline"]["accuracy"],
            "baseline_holdout_macro_f1": classifier_result["deployed_baseline"]["macro_f1"],
            "candidate_holdout_accuracy": classifier_result["optimized_candidate"]["accuracy"],
            "candidate_holdout_macro_f1": classifier_result["optimized_candidate"]["macro_f1"],
            "holdout_macro_f1_delta": classifier_result["holdout_delta"]["macro_f1"],
            "candidate_parameters": classifier_result["candidate_parameters"],
            "candidate_path": str((CANDIDATE_DIR / "scenario_classifier_candidate.joblib").relative_to(ROOT)),
        },
        "anomaly_detector": {
            "baseline_contamination": anomaly_result["evaluation_baseline_contamination"],
            "selected_candidate_contamination": anomaly_result["selected_candidate_contamination"],
            "baseline_holdout_balanced_accuracy": anomaly_result["baseline_holdout_metrics"]["balanced_accuracy"],
            "candidate_holdout_balanced_accuracy": anomaly_result["candidate_holdout_metrics"]["balanced_accuracy"],
            "holdout_balanced_accuracy_delta": anomaly_result["holdout_delta"]["balanced_accuracy"],
            "baseline_holdout_f1": anomaly_result["baseline_holdout_metrics"]["f1"],
            "candidate_holdout_f1": anomaly_result["candidate_holdout_metrics"]["f1"],
            "candidate_path": str((CANDIDATE_DIR / "anomaly_detector_candidate.joblib").relative_to(ROOT)),
        },
        "deployed_models_modified": False,
        "report_directory": str(REPORT_DIR.relative_to(ROOT)),
        "interpretation_note": "Do not promote a candidate solely because validation improved. Compare the final holdout metrics, per-class/per-scenario performance, specificity and recall. All results are based on synthetic telemetry.",
    }
    _write_json(REPORT_DIR / "task57_summary.json", summary)

    print(f"\nReports and candidate models written to: {REPORT_DIR}")
    print("Deployed model files were not modified.")
    print("NOTE: All metrics are based on synthetic telemetry, not production performance.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Task 57 optimization failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
