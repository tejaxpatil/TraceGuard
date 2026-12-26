"""Task 66: read-only classifier error and feature-overlap analysis.

Uses the same run-isolated Task 60 holdout as Task 65. It does not train models,
write model artifacts, contact the API, or access SQLite.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report

from ml_engine.evaluation.evaluate_task65_matched_benchmark import (
    CLASSIFIER_FEATURES,
    CLASSIFIER_TARGET,
    CANDIDATE_CLASSIFIER_PATH,
    load_holdout,
)

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "reports" / "task66"
NUMERIC_FEATURES = [
    "cpu_percent", "memory_percent", "latency_ms", "error_rate", "request_rate"
]
FOCUS_CLASS = "network_degradation"


def _prediction_frame(
    holdout: pd.DataFrame,
    model: Any,
) -> pd.DataFrame:
    """Return one row per holdout record with candidate predictions/confidence."""
    x = holdout[CLASSIFIER_FEATURES]
    predictions = np.asarray(model.predict(x)).astype(str)
    if len(predictions) != len(holdout):
        raise ValueError("Classifier returned a prediction count that does not match the holdout.")

    probabilities = np.asarray(model.predict_proba(x), dtype=float)
    classes = np.asarray(model.classes_).astype(str)
    if probabilities.ndim != 2 or probabilities.shape != (len(holdout), len(classes)):
        raise ValueError("Classifier probability output has an unexpected shape.")
    if not np.isfinite(probabilities).all():
        raise ValueError("Classifier probabilities contain non-finite values.")

    order = np.argsort(probabilities, axis=1)
    best_idx = order[:, -1]
    second_idx = order[:, -2] if probabilities.shape[1] > 1 else best_idx
    best_probability = probabilities[np.arange(len(holdout)), best_idx]
    second_probability = probabilities[np.arange(len(holdout)), second_idx]

    result_columns = [
        "timestamp", "run_id", "scenario_context", "simulator_scenario", "service_name",
        CLASSIFIER_TARGET, *NUMERIC_FEATURES,
    ]
    result = holdout[result_columns].copy().reset_index(drop=True)
    result["candidate_prediction"] = predictions
    result["is_correct"] = result[CLASSIFIER_TARGET].astype(str).to_numpy() == predictions
    result["top_prediction"] = classes[best_idx]
    result["top_probability"] = best_probability
    result["second_prediction"] = classes[second_idx]
    result["second_probability"] = second_probability
    result["probability_margin"] = best_probability - second_probability
    return result


def _error_pairs(predictions: pd.DataFrame) -> pd.DataFrame:
    errors = predictions.loc[~predictions["is_correct"]]
    if errors.empty:
        return pd.DataFrame(columns=["actual_scenario", "predicted_scenario", "count", "actual_class_error_percent"])
    totals = predictions[CLASSIFIER_TARGET].value_counts()
    pairs = (
        errors.groupby([CLASSIFIER_TARGET, "candidate_prediction"], dropna=False)
        .size().rename("count").reset_index()
        .rename(columns={CLASSIFIER_TARGET: "actual_scenario", "candidate_prediction": "predicted_scenario"})
    )
    pairs["actual_class_error_percent"] = pairs.apply(
        lambda row: float(row["count"] / totals[row["actual_scenario"]] * 100.0), axis=1
    )
    return pairs.sort_values(["count", "actual_scenario"], ascending=[False, True]).reset_index(drop=True)


def _class_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    report = classification_report(
        predictions[CLASSIFIER_TARGET].astype(str),
        predictions["candidate_prediction"].astype(str),
        output_dict=True,
        zero_division=0,
    )
    rows = []
    for label, values in report.items():
        if label in {"accuracy", "macro avg", "weighted avg"}:
            continue
        rows.append({
            "scenario": label,
            "precision": float(values["precision"]),
            "recall": float(values["recall"]),
            "f1": float(values["f1-score"]),
            "support": int(values["support"]),
        })
    return pd.DataFrame(rows).sort_values("scenario").reset_index(drop=True)


def _confidence_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (scenario, correct), group in predictions.groupby([CLASSIFIER_TARGET, "is_correct"], sort=True):
        rows.append({
            "actual_scenario": str(scenario),
            "prediction_correct": bool(correct),
            "records": int(len(group)),
            "mean_top_probability": float(group["top_probability"].mean()),
            "median_top_probability": float(group["top_probability"].median()),
            "p90_top_probability": float(group["top_probability"].quantile(0.90)),
            "mean_probability_margin": float(group["probability_margin"].mean()),
        })
    return pd.DataFrame(rows)


def _network_error_profiles(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    focus = predictions.loc[predictions[CLASSIFIER_TARGET].astype(str) == FOCUS_CLASS].copy()
    if focus.empty:
        empty = pd.DataFrame()
        return empty, empty

    by_prediction_service = (
        focus.groupby(["candidate_prediction", "service_name"], dropna=False)
        .size().rename("records").reset_index()
    )
    by_prediction_service["records_percent_of_network_class"] = (
        by_prediction_service["records"] / len(focus) * 100.0
    )

    # Feature profiles distinguish correctly recognized network events from each
    # predicted destination class; only descriptive quantiles are calculated.
    profiles = []
    for (predicted, service), group in focus.groupby(["candidate_prediction", "service_name"], sort=True):
        row: dict[str, Any] = {
            "candidate_prediction": str(predicted),
            "service_name": str(service),
            "records": int(len(group)),
            "correct_predictions": bool(str(predicted) == FOCUS_CLASS),
        }
        for feature in NUMERIC_FEATURES:
            values = pd.to_numeric(group[feature], errors="coerce")
            row[f"{feature}_median"] = float(values.median()) if values.notna().any() else None
            row[f"{feature}_q25"] = float(values.quantile(0.25)) if values.notna().any() else None
            row[f"{feature}_q75"] = float(values.quantile(0.75)) if values.notna().any() else None
        row["mean_top_probability"] = float(group["top_probability"].mean())
        row["mean_probability_margin"] = float(group["probability_margin"].mean())
        profiles.append(row)
    return by_prediction_service, pd.DataFrame(profiles)


def _feature_importance(model: Any) -> pd.DataFrame:
    """Read global tree impurity importances when the fitted pipeline exposes them."""
    named_steps = getattr(model, "named_steps", {})
    classifier = named_steps.get("classifier") if hasattr(named_steps, "get") else None
    preprocessing = named_steps.get("preprocessing") if hasattr(named_steps, "get") else None
    if classifier is None or preprocessing is None or not hasattr(classifier, "feature_importances_"):
        return pd.DataFrame(columns=["feature", "importance"])
    try:
        names = list(preprocessing.get_feature_names_out())
        importances = np.asarray(classifier.feature_importances_, dtype=float)
    except Exception:
        return pd.DataFrame(columns=["feature", "importance"])
    if len(names) != len(importances):
        return pd.DataFrame(columns=["feature", "importance"])
    return pd.DataFrame({"feature": names, "importance": importances}).sort_values(
        "importance", ascending=False
    ).reset_index(drop=True)


def _safe_records(frame: pd.DataFrame, limit: int = 12) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    return json.loads(frame.head(limit).to_json(orient="records"))


def analyze() -> dict[str, Any]:
    if not CANDIDATE_CLASSIFIER_PATH.is_file():
        raise FileNotFoundError(f"Task 66 candidate classifier not found: {CANDIDATE_CLASSIFIER_PATH}")
    holdout, provenance, _task60_summary = load_holdout()
    model = joblib.load(CANDIDATE_CLASSIFIER_PATH)

    predictions = _prediction_frame(holdout, model)
    error_pairs = _error_pairs(predictions)
    per_class = _class_metrics(predictions)
    confidence = _confidence_summary(predictions)
    network_by_service, network_profiles = _network_error_profiles(predictions)
    feature_importance = _feature_importance(model)

    errors = predictions.loc[~predictions["is_correct"]].copy()
    high_confidence_errors = errors.loc[errors["top_probability"] >= 0.80]
    network = predictions.loc[predictions[CLASSIFIER_TARGET].astype(str) == FOCUS_CLASS]
    network_errors = network.loc[~network["is_correct"]]
    network_recall = float(network["is_correct"].mean()) if len(network) else None

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(OUTPUT_DIR / "candidate_holdout_predictions.csv", index=False)
    error_pairs.to_csv(OUTPUT_DIR / "candidate_error_pairs.csv", index=False)
    per_class.to_csv(OUTPUT_DIR / "candidate_per_class_metrics.csv", index=False)
    confidence.to_csv(OUTPUT_DIR / "candidate_confidence_summary.csv", index=False)
    network_by_service.to_csv(OUTPUT_DIR / "network_errors_by_service.csv", index=False)
    network_profiles.to_csv(OUTPUT_DIR / "network_error_feature_profiles.csv", index=False)
    feature_importance.to_csv(OUTPUT_DIR / "candidate_feature_importance.csv", index=False)

    summary = {
        "task": 66,
        "title": "Task 60 Candidate Classifier Error Analysis",
        "evaluation_mode": "offline_read_only",
        "provenance": provenance,
        "candidate_classifier": {
            "records": int(len(predictions)),
            "correct": int(predictions["is_correct"].sum()),
            "errors": int((~predictions["is_correct"]).sum()),
            "accuracy_percent": float(predictions["is_correct"].mean() * 100.0),
            "high_confidence_errors_at_or_above_0_80": int(len(high_confidence_errors)),
            "per_class_metrics": json.loads(per_class.to_json(orient="records")),
            "largest_error_pairs": _safe_records(error_pairs),
            "confidence_summary": _safe_records(confidence, limit=50),
            "top_feature_importances": _safe_records(feature_importance, limit=15),
        },
        "focus_class": {
            "scenario": FOCUS_CLASS,
            "support": int(len(network)),
            "correct": int(network["is_correct"].sum()),
            "errors": int(len(network_errors)),
            "recall_percent": None if network_recall is None else round(network_recall * 100.0, 4),
            "error_destinations": _safe_records(
                error_pairs.loc[error_pairs["actual_scenario"] == FOCUS_CLASS], limit=20
            ),
            "errors_by_service_and_destination": _safe_records(network_by_service, limit=50),
            "feature_profiles_by_destination_and_service": _safe_records(network_profiles, limit=100),
        },
        "interpretation_notes": [
            "This is descriptive error analysis of the fixed Task 60 holdout; no model is retrained.",
            "Feature importance is global tree impurity importance, not causal attribution.",
            "Classifier probability values are raw Random Forest probabilities and are not asserted to be calibrated.",
            "Holdout labels are simulator-generated and are not independently adjudicated production ground truth.",
            "The Task 60 candidate artifact is not promoted or modified.",
        ],
        "safety": {
            "production_models_modified": False,
            "candidate_models_modified": False,
            "api_called": False,
            "sqlite_read_or_written": False,
            "model_training_performed": False,
        },
        "output_dir": str(OUTPUT_DIR),
    }
    (OUTPUT_DIR / "task66_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    _write_markdown(summary, OUTPUT_DIR / "TASK66_CLASSIFIER_ERROR_ANALYSIS.md")
    return summary


def _write_markdown(summary: dict[str, Any], path: Path) -> None:
    focus = summary["focus_class"]
    cls = summary["candidate_classifier"]
    lines = [
        "# Task 66 — Candidate Classifier Error Analysis",
        "",
        "## Scope",
        "",
        f"- Holdout records: {summary['provenance']['holdout_records']}",
        f"- Independent holdout runs: {summary['provenance']['holdout_runs']}",
        f"- Candidate correct: {cls['correct']}",
        f"- Candidate errors: {cls['errors']}",
        f"- Candidate accuracy: {cls['accuracy_percent']:.2f}%",
        f"- Errors with top Random Forest probability >= 0.80: {cls['high_confidence_errors_at_or_above_0_80']}",
        "",
        f"## Focus: {focus['scenario']}",
        "",
        f"- Support: {focus['support']}",
        f"- Correct: {focus['correct']}",
        f"- Errors: {focus['errors']}",
        f"- Recall: {focus['recall_percent']}%" if focus['recall_percent'] is not None else "- Recall: not available",
        "",
        "### Error destinations",
        "",
        "| Predicted class | Count | Share of focus class |\n|---|---:|---:|",
    ]
    for row in focus["error_destinations"]:
        lines.append(
            f"| {row['predicted_scenario']} | {row['count']} | {row['actual_class_error_percent']:.2f}% |"
        )
    lines += [
        "",
        "### Interpretation cautions",
        "",
        *[f"- {item}" for item in summary["interpretation_notes"]],
        "",
        "## Generated files",
        "",
        "- `task66_summary.json`",
        "- `candidate_holdout_predictions.csv`",
        "- `candidate_error_pairs.csv`",
        "- `candidate_per_class_metrics.csv`",
        "- `candidate_confidence_summary.csv`",
        "- `network_errors_by_service.csv`",
        "- `network_error_feature_profiles.csv`",
        "- `candidate_feature_importance.csv`",
        "",
        "No model, production inference, API, or SQLite state was changed.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    print(json.dumps(analyze(), indent=2))
    print("\nTask 66 is descriptive only. No model artifacts were modified.")


if __name__ == "__main__":
    main()
