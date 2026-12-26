"""Run candidate ML artifacts in shadow mode against recent stored telemetry.

This script does not alter the production inference engine, alert decisions,
SQLite database, or deployed artifacts under models/.
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[2]
API_BASE_URL = os.environ.get("TRACEGUARD_API_URL", "http://localhost:8000").rstrip("/")
LIMIT = int(os.environ.get("TRACEGUARD_SHADOW_LIMIT", "1000"))
CANDIDATE_DIR = ROOT / "reports" / "task58" / "candidates"
CLASSIFIER_CANDIDATE_PATH = CANDIDATE_DIR / "event_scenario_classifier_candidate.joblib"
ANOMALY_CANDIDATE_PATH = CANDIDATE_DIR / "event_anomaly_detector_candidate.joblib"
REPORT_DIR = ROOT / "reports" / "task59"

RAW_NUMERIC_FEATURES = [
    "cpu_percent", "memory_percent", "latency_ms", "error_rate", "request_rate"
]
CLASSIFIER_FEATURES = RAW_NUMERIC_FEATURES + ["service_name"]
VALID_STATUSES = {"healthy", "degraded", "down"}


def fetch_recent_telemetry() -> list[dict[str, Any]]:
    url = f"{API_BASE_URL}/api/v1/telemetry?limit={LIMIT}&offset=0"
    request = Request(url, headers={"Accept": "application/json"})
    try:
        with urlopen(request, timeout=15) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        raise RuntimeError(f"Telemetry API returned HTTP {exc.code}: {exc.reason}") from exc
    except URLError as exc:
        raise RuntimeError(
            f"Could not reach TraceGuard API at {API_BASE_URL}. "
            "Start the API container and retry."
        ) from exc

    events = payload.get("events")
    if not isinstance(events, list):
        raise RuntimeError("Telemetry API response did not contain an 'events' list.")
    if not events:
        raise RuntimeError("The telemetry API returned no events. Generate telemetry before shadow evaluation.")
    return events


def validate_artifact(name: str, model: Any, required_steps: set[str]) -> dict[str, Any]:
    if not hasattr(model, "named_steps"):
        raise TypeError(f"{name} is not a scikit-learn Pipeline with named_steps.")
    steps = list(model.named_steps.keys())
    missing_steps = required_steps - set(steps)
    if missing_steps:
        raise ValueError(f"{name} is missing expected pipeline steps: {sorted(missing_steps)}")
    return {"artifact": name, "pipeline_steps": steps, "validation": "passed"}


def finite_event_frame(event: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    missing = set(CLASSIFIER_FEATURES) - set(event)
    if missing:
        raise ValueError(f"missing input fields: {sorted(missing)}")

    values: dict[str, Any] = {"service_name": str(event["service_name"])}
    for feature in RAW_NUMERIC_FEATURES:
        value = float(event[feature])
        if not math.isfinite(value):
            raise ValueError(f"{feature} is not finite")
        values[feature] = value

    classifier_frame = pd.DataFrame([values], columns=CLASSIFIER_FEATURES)
    anomaly_frame = classifier_frame[RAW_NUMERIC_FEATURES].copy()
    return classifier_frame, anomaly_frame


def binary_metrics(y_true: list[int], y_pred: list[int], scores: list[float] | None = None) -> dict[str, Any]:
    if not y_true:
        return {"records_with_reference_status": 0, "note": "No valid status labels were available."}
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    has_both_classes = len(set(y_true)) == 2
    result: dict[str, Any] = {
        "records_with_reference_status": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)) if has_both_classes else None,
        "specificity": float(tn / (tn + fp)) if (tn + fp) else None,
        "false_positive_rate": float(fp / (tn + fp)) if (tn + fp) else None,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    if scores is not None and has_both_classes:
        result["roc_auc"] = float(roc_auc_score(y_true, scores))
    else:
        result["roc_auc"] = None
    return result


def main() -> int:
    if LIMIT < 1 or LIMIT > 1000:
        raise ValueError("TRACEGUARD_SHADOW_LIMIT must be between 1 and 1000.")
    for path in (CLASSIFIER_CANDIDATE_PATH, ANOMALY_CANDIDATE_PATH):
        if not path.exists():
            raise FileNotFoundError(
                f"Candidate artifact not found: {path}\n"
                "Run Task 58 feature experiments before Task 59."
            )

    # Import after paths are established; this loads the currently deployed models only.
    from ml_engine.inference.intelligence_engine import TraceGuardIntelligenceEngine

    print("TRACEGUARD — TASK 59 SHADOW INFERENCE EVALUATION")
    print(f"API: {API_BASE_URL}")
    print(f"Candidate directory: {CANDIDATE_DIR}")
    print("Production inference and alert decisions will not be changed.")

    candidate_classifier = joblib.load(CLASSIFIER_CANDIDATE_PATH)
    candidate_anomaly = joblib.load(ANOMALY_CANDIDATE_PATH)
    artifact_checks = [
        validate_artifact("event_scenario_classifier_candidate", candidate_classifier,
                          {"feature_engineering", "preprocessing", "classifier"}),
        validate_artifact("event_anomaly_detector_candidate", candidate_anomaly,
                          {"scaler", "isolation_forest"}),
    ]
    if not hasattr(candidate_classifier, "predict_proba"):
        raise TypeError("Candidate classifier does not implement predict_proba().")
    if not hasattr(candidate_anomaly, "decision_function"):
        raise TypeError("Candidate anomaly detector does not implement decision_function().")

    production_engine = TraceGuardIntelligenceEngine()
    events = fetch_recent_telemetry()
    rows: list[dict[str, Any]] = []
    skipped = 0
    candidate_labels: Counter[str] = Counter()
    production_labels: Counter[str] = Counter()
    status_reference: list[int] = []
    candidate_anomaly_predictions: list[int] = []
    candidate_anomaly_scores: list[float] = []
    production_anomaly_predictions: list[int] = []
    classifier_disagreements = 0
    anomaly_disagreements = 0

    classifier_classes = [str(value) for value in candidate_classifier.named_steps["classifier"].classes_]

    for event in events:
        try:
            classifier_frame, anomaly_frame = finite_event_frame(event)
            production_result = production_engine.analyze(event)
            candidate_scenario = str(candidate_classifier.predict(classifier_frame)[0])
            probabilities = candidate_classifier.predict_proba(classifier_frame)[0]
            probability_map = {str(label): float(prob) for label, prob in zip(classifier_classes, probabilities)}
            candidate_confidence = float(max(probabilities))

            anomaly_class = int(candidate_anomaly.predict(anomaly_frame)[0])
            candidate_is_anomaly = int(anomaly_class == -1)
            candidate_score = float(-candidate_anomaly.decision_function(anomaly_frame)[0])
            if not math.isfinite(candidate_score) or not math.isfinite(candidate_confidence):
                raise ValueError("model produced a non-finite score or confidence")

            production_scenario = str(production_result.get("predicted_scenario", "unknown"))
            production_is_anomaly = int(bool(production_result.get("is_anomaly", False)))
            candidate_labels[candidate_scenario] += 1
            production_labels[production_scenario] += 1
            classifier_disagrees = candidate_scenario != production_scenario
            anomaly_disagrees = candidate_is_anomaly != production_is_anomaly
            classifier_disagreements += int(classifier_disagrees)
            anomaly_disagreements += int(anomaly_disagrees)

            status = str(event.get("status", "")).lower()
            reference_anomaly: int | None = None
            if status in VALID_STATUSES:
                reference_anomaly = int(status != "healthy")
                status_reference.append(reference_anomaly)
                candidate_anomaly_predictions.append(candidate_is_anomaly)
                candidate_anomaly_scores.append(candidate_score)
                production_anomaly_predictions.append(production_is_anomaly)

            rows.append({
                "timestamp": event.get("timestamp"),
                "service_name": event.get("service_name"),
                "status_reference": status or None,
                "reference_is_anomaly": reference_anomaly,
                "production_scenario": production_scenario,
                "candidate_event_scenario": candidate_scenario,
                "candidate_scenario_confidence": round(candidate_confidence, 6),
                "candidate_top_predictions": json.dumps(
                    sorted(probability_map.items(), key=lambda item: item[1], reverse=True)[:3]
                ),
                "classifier_disagreement": classifier_disagrees,
                "production_is_anomaly": production_is_anomaly,
                "candidate_is_anomaly": candidate_is_anomaly,
                "candidate_anomaly_score": round(candidate_score, 6),
                "anomaly_disagreement": anomaly_disagrees,
            })
        except (KeyError, TypeError, ValueError) as exc:
            skipped += 1
            print(f"Skipping malformed event: {exc}", file=sys.stderr)

    if not rows:
        raise RuntimeError("No telemetry records could be evaluated. Check the telemetry schema and model artifacts.")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    csv_path = REPORT_DIR / "shadow_predictions.csv"
    frame.to_csv(csv_path, index=False)

    reference_count = len(status_reference)
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "api_base_url": API_BASE_URL,
        "telemetry_requested_limit": LIMIT,
        "telemetry_returned": len(events),
        "records_evaluated": len(rows),
        "records_skipped": skipped,
        "candidate_artifacts": {
            "classifier": str(CLASSIFIER_CANDIDATE_PATH.relative_to(ROOT)),
            "anomaly_detector": str(ANOMALY_CANDIDATE_PATH.relative_to(ROOT)),
            "checks": artifact_checks,
        },
        "classifier_shadow": {
            "candidate_prediction_distribution": dict(candidate_labels),
            "production_prediction_distribution": dict(production_labels),
            "disagreements": classifier_disagreements,
            "disagreement_rate": classifier_disagreements / len(rows),
            "interpretation": (
                "Agreement is descriptive only: the legacy classifier was trained on scenario-context labels, "
                "while the candidate predicts per-service event labels. Disagreement is not itself an error rate."
            ),
        },
        "anomaly_shadow": {
            "production_vs_candidate_disagreements": anomaly_disagreements,
            "disagreement_rate": anomaly_disagreements / len(rows),
            "reference_status_counts": dict(Counter(
                "anomaly" if value else "normal" for value in status_reference
            )),
            "candidate_metrics_against_status_reference": binary_metrics(
                status_reference, candidate_anomaly_predictions, candidate_anomaly_scores
            ),
            "production_metrics_against_status_reference": binary_metrics(
                status_reference, production_anomaly_predictions
            ),
            "reference_note": (
                "Status is used only as an evaluation reference, never as a model input. "
                "Treat these metrics as simulator/reference-label metrics, not production ground truth."
            ),
        },
        "safety": {
            "deployed_model_artifacts_modified": False,
            "production_inference_modified": False,
            "alert_decisions_modified": False,
            "database_written_by_this_script": False,
        },
        "limitations": [
            "This is a one-time shadow comparison over recent stored telemetry, not continuous shadow serving.",
            "The candidate classifier predicts per-service event labels; the deployed classifier predicts legacy scenario-context labels.",
            "Telemetry status is a simulator/reference label and may not represent independently adjudicated production ground truth.",
            "The candidate models remain non-deployed until a separate promotion decision and integration test."
        ],
        "predictions_csv": str(csv_path.relative_to(ROOT)),
    }
    json_path = REPORT_DIR / "shadow_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Records returned: {len(events)} | evaluated: {len(rows)} | skipped: {skipped}")
    print("\nCLASSIFIER SHADOW COMPARISON")
    print(f"Candidate disagreement with legacy production classifier: {classifier_disagreements}/{len(rows)} ({classifier_disagreements / len(rows):.2%})")
    print("Note: classifier disagreement is descriptive; label semantics differ.")
    print("\nANOMALY SHADOW COMPARISON")
    print(f"Production/candidate disagreements: {anomaly_disagreements}/{len(rows)} ({anomaly_disagreements / len(rows):.2%})")
    if reference_count:
        candidate_metrics = summary["anomaly_shadow"]["candidate_metrics_against_status_reference"]
        production_metrics = summary["anomaly_shadow"]["production_metrics_against_status_reference"]
        print(f"Reference-labeled records: {reference_count}")
        print(f"Candidate balanced accuracy: {candidate_metrics.get('balanced_accuracy')}")
        print(f"Production balanced accuracy: {production_metrics.get('balanced_accuracy')}")
    else:
        print("No recognized status values were available for anomaly reference metrics.")
    print(f"\nReports written to: {REPORT_DIR}")
    print("Deployed models, API decisions, alerts, and SQLite data were not modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
