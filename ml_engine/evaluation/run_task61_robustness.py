"""Task 61: multi-seed, severity, noise, drift and threshold robustness tests.

Uses Task 60 candidate artifacts and the existing controlled simulator generator.
This script is offline: it does not call FastAPI, write SQLite, or modify deployed
models. Results are synthetic replay metrics, not production performance claims.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
)

from ml_engine.evaluation.run_task60_controlled_replay import (
    MODEL_INPUT_FEATURES,
    RAW_NUMERIC_FEATURES,
    TARGET,
    build_replay_dataset,
    split_by_run,
)

ROOT = Path(__file__).resolve().parents[2]
TASK60_DIR = ROOT / "reports" / "task60"
TASK60_CANDIDATES = TASK60_DIR / "candidates"
OUTPUT_DIR = ROOT / "reports" / "task61"
DEFAULT_SEEDS = (101, 2025, 4096, 8191, 16384)
TARGET_FPRS = (0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25)
SEVERITY_LEVELS = (0.35, 0.65, 1.0)
NOISE_LEVELS = (0.05, 0.10, 0.20)


def anomaly_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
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
        "roc_auc": float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) == 2 else None,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def classifier_metrics(model, frame: pd.DataFrame) -> dict[str, Any]:
    actual = frame[TARGET].astype(str).to_numpy()
    predicted = model.predict(frame[MODEL_INPUT_FEATURES])
    return {
        "records": int(len(frame)),
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(actual, predicted, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(actual, predicted, average="weighted", zero_division=0)),
        "classification_report": classification_report(
            actual, predicted, output_dict=True, zero_division=0
        ),
        "predictions": predicted,
    }


def candidate_anomaly_scores(detector, frame: pd.DataFrame) -> np.ndarray:
    return -np.asarray(detector.decision_function(frame[RAW_NUMERIC_FEATURES]), dtype=float)


def production_anomaly_predictions(detector, frame: pd.DataFrame) -> np.ndarray:
    """Return deployed detector predictions (1=anomaly, 0=normal)."""
    return (np.asarray(detector.predict(frame[RAW_NUMERIC_FEATURES])) == -1).astype(int)


def apply_severity(
    frame: pd.DataFrame,
    normal_centres: pd.DataFrame,
    severity: float,
) -> pd.DataFrame:
    """Move fault observations toward each service's normal centre.

    Severity 1.0 preserves the simulator's generated fault values; lower values
    create milder faults. Ground-truth labels remain unchanged by design.
    """
    if not 0.0 < severity <= 1.0:
        raise ValueError("severity must be in (0, 1].")
    result = frame.copy(deep=True)
    affected = result["is_anomaly"].astype(int) == 1
    for idx in result.index[affected]:
        service = result.at[idx, "service_name"]
        if service not in normal_centres.index:
            raise ValueError(f"Missing normal reference for service {service!r}.")
        for feature in RAW_NUMERIC_FEATURES:
            centre = float(normal_centres.at[service, feature])
            original = float(result.at[idx, feature])
            result.at[idx, feature] = centre + severity * (original - centre)
    return result


def apply_noise(
    frame: pd.DataFrame,
    normal_std: pd.Series,
    noise_level: float,
    seed: int,
) -> pd.DataFrame:
    """Add reproducible Gaussian measurement noise to numeric telemetry."""
    if noise_level < 0 or noise_level > 1:
        raise ValueError("noise_level must be between 0 and 1.")
    result = frame.copy(deep=True)
    rng = np.random.default_rng(seed)
    for feature in RAW_NUMERIC_FEATURES:
        scale = max(float(normal_std.get(feature, 0.0)), 1e-6) * noise_level
        result[feature] = pd.to_numeric(result[feature], errors="raise") + rng.normal(
            0.0, scale, size=len(result)
        )
    result["cpu_percent"] = result["cpu_percent"].clip(0, 100)
    result["memory_percent"] = result["memory_percent"].clip(0, 100)
    result["latency_ms"] = result["latency_ms"].clip(lower=0)
    result["request_rate"] = result["request_rate"].clip(lower=0)
    result["error_rate"] = result["error_rate"].clip(0, 1)
    return result


def apply_normal_drift(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply a controlled benign baseline shift only to healthy observations."""
    result = frame.copy(deep=True)
    normal_mask = result["is_anomaly"].astype(int) == 0
    result.loc[normal_mask, "cpu_percent"] += 6.0
    result.loc[normal_mask, "memory_percent"] += 4.0
    result.loc[normal_mask, "latency_ms"] *= 1.25
    result.loc[normal_mask, "error_rate"] += 0.005
    result.loc[normal_mask, "request_rate"] *= 1.10
    result["cpu_percent"] = result["cpu_percent"].clip(0, 100)
    result["memory_percent"] = result["memory_percent"].clip(0, 100)
    result["error_rate"] = result["error_rate"].clip(0, 1)
    return result


def normal_reference(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    healthy = train[train["is_anomaly"].astype(int) == 0]
    if healthy.empty:
        raise ValueError("Training split has no normal records.")
    centres = healthy.groupby("service_name")[RAW_NUMERIC_FEATURES].mean()
    std = healthy[RAW_NUMERIC_FEATURES].std(ddof=0).fillna(0.0)
    return centres, std


def load_artifacts() -> tuple[Any, Any, Any, float]:
    classifier_path = TASK60_CANDIDATES / "task60_event_classifier_candidate.joblib"
    candidate_detector_path = TASK60_CANDIDATES / "task60_anomaly_detector_candidate.joblib"
    deployed_detector_path = ROOT / "models" / "anomaly_detector.joblib"
    summary_path = TASK60_DIR / "task60_summary.json"
    required = [classifier_path, candidate_detector_path, deployed_detector_path, summary_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Task 61 prerequisites are missing. Run Task 60 first and verify the deployed "
            "anomaly model exists:\n" + "\n".join(missing)
        )

    classifier = joblib.load(classifier_path)
    candidate_detector = joblib.load(candidate_detector_path)
    deployed_detector = joblib.load(deployed_detector_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    threshold = float(summary["anomaly_detector"]["selected_validation_threshold"]["threshold"])
    return classifier, candidate_detector, deployed_detector, threshold


def evaluate_anomaly_pair(candidate_detector, deployed_detector, frame, threshold):
    y_true = frame["is_anomaly"].astype(int).to_numpy()
    candidate_scores = candidate_anomaly_scores(candidate_detector, frame)
    candidate_pred = (candidate_scores > threshold).astype(int)
    candidate = anomaly_metrics(y_true, candidate_pred, candidate_scores)

    deployed_pred = production_anomaly_predictions(deployed_detector, frame)
    # Isolation Forest's decision function is useful for model-specific ranking,
    # but the deployed model's pre-fit score scale need not match the candidate's.
    deployed_scores = -np.asarray(deployed_detector.decision_function(frame[RAW_NUMERIC_FEATURES]), dtype=float)
    deployed = anomaly_metrics(y_true, deployed_pred, deployed_scores)
    return candidate, deployed, candidate_scores, candidate_pred, deployed_pred


def run_experiment(
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    runs_per_scenario: int = 30,
    steps_per_run: int = 20,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, Any]:
    classifier, candidate_detector, deployed_detector, fixed_threshold = load_artifacts()
    if not seeds or any(seed == 42 for seed in seeds):
        raise ValueError("Provide at least one new seed; seed 42 is reserved for Task 60 training.")

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("TRACEGUARD — TASK 61 ROBUSTNESS AND GENERALIZATION")
    print(f"Seeds: {list(seeds)} | runs/scenario={runs_per_scenario} | steps/run={steps_per_run}")
    print(f"Task 60 fixed candidate anomaly threshold: {fixed_threshold:.6f}")
    print("Offline evaluation only: no FastAPI calls, SQLite writes, or deployed-model changes.")

    seed_rows: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    severity_rows: list[dict[str, Any]] = []
    noise_rows: list[dict[str, Any]] = []
    drift_rows: list[dict[str, Any]] = []
    scenario_rows: list[dict[str, Any]] = []

    first_holdout: pd.DataFrame | None = None
    first_train: pd.DataFrame | None = None
    first_validation: pd.DataFrame | None = None

    for seed in seeds:
        dataset = build_replay_dataset(runs_per_scenario, steps_per_run, seed)
        train, validation, holdout = split_by_run(dataset, seed)
        if first_holdout is None:
            first_holdout, first_train, first_validation = holdout, train, validation

        class_result = classifier_metrics(classifier, holdout)
        class_result.pop("classification_report", None)
        class_result.pop("predictions", None)
        candidate, deployed, _, _, _ = evaluate_anomaly_pair(
            candidate_detector, deployed_detector, holdout, fixed_threshold
        )
        seed_rows.append({
            "seed": seed,
            "holdout_records": len(holdout),
            "classifier_accuracy": class_result["accuracy"],
            "classifier_macro_f1": class_result["macro_f1"],
            "classifier_weighted_f1": class_result["weighted_f1"],
            **{f"candidate_{key}": value for key, value in candidate.items() if key != "records"},
            **{f"deployed_{key}": value for key, value in deployed.items() if key != "records"},
        })

        # Threshold sensitivity is calibrated using validation-normal rows only.
        validation_normal = validation[validation["is_anomaly"].astype(int) == 0]
        validation_normal_scores = candidate_anomaly_scores(candidate_detector, validation_normal)
        y_holdout = holdout["is_anomaly"].astype(int).to_numpy()
        holdout_scores = candidate_anomaly_scores(candidate_detector, holdout)
        for target_fpr in TARGET_FPRS:
            calibrated_threshold = float(np.quantile(
                validation_normal_scores, 1.0 - target_fpr, method="higher"
            ))
            predictions = (holdout_scores > calibrated_threshold).astype(int)
            metrics = anomaly_metrics(y_holdout, predictions, holdout_scores)
            threshold_rows.append({
                "seed": seed,
                "target_validation_fpr": target_fpr,
                "threshold": calibrated_threshold,
                **metrics,
            })

        print(
            f"Seed {seed}: classifier macro-F1={class_result['macro_f1']:.4f}; "
            f"candidate anomaly BA={candidate['balanced_accuracy']:.4f}; "
            f"deployed anomaly BA={deployed['balanced_accuracy']:.4f}"
        )

    assert first_holdout is not None and first_train is not None and first_validation is not None
    centres, normal_std = normal_reference(first_train)
    base_y = first_holdout["is_anomaly"].astype(int).to_numpy()

    # Severity: progressively shrink each fault observation toward its service's
    # normal training centre; the underlying reference label remains fault.
    for severity in SEVERITY_LEVELS:
        stressed = apply_severity(first_holdout, centres, severity)
        cls = classifier_metrics(classifier, stressed)
        anomaly, deployed, _, _, _ = evaluate_anomaly_pair(
            candidate_detector, deployed_detector, stressed, fixed_threshold
        )
        severity_rows.append({
            "severity_strength": severity,
            "classifier_accuracy": cls["accuracy"],
            "classifier_macro_f1": cls["macro_f1"],
            **{f"candidate_{key}": value for key, value in anomaly.items() if key != "records"},
            **{f"deployed_{key}": value for key, value in deployed.items() if key != "records"},
        })

    # Noise: scales are derived from training-normal telemetry, never holdout labels.
    for level in NOISE_LEVELS:
        stressed = apply_noise(first_holdout, normal_std, level, seed=9000 + int(level * 1000))
        cls = classifier_metrics(classifier, stressed)
        anomaly, deployed, _, _, _ = evaluate_anomaly_pair(
            candidate_detector, deployed_detector, stressed, fixed_threshold
        )
        noise_rows.append({
            "noise_level_of_normal_std": level,
            "classifier_accuracy": cls["accuracy"],
            "classifier_macro_f1": cls["macro_f1"],
            **{f"candidate_{key}": value for key, value in anomaly.items() if key != "records"},
            **{f"deployed_{key}": value for key, value in deployed.items() if key != "records"},
        })

    # Benign normal drift: only healthy records are shifted. This tests false-alarm
    # sensitivity to a changed operating baseline, not fault recall.
    drifted = apply_normal_drift(first_holdout)
    normal_mask = drifted["is_anomaly"].astype(int).to_numpy() == 0
    cls_pred = classifier.predict(drifted[MODEL_INPUT_FEATURES])
    normal_fault_prediction_rate = float(np.mean(cls_pred[normal_mask] != "normal")) if normal_mask.any() else 0.0
    candidate_scores = candidate_anomaly_scores(candidate_detector, drifted)
    candidate_pred = (candidate_scores > fixed_threshold).astype(int)
    deployed_pred = production_anomaly_predictions(deployed_detector, drifted)
    drift_rows.append({
        "drift_profile": "normal_cpu_plus6_memory_plus4_latency_x1.25_error_plus0.005_request_x1.10",
        "normal_records": int(normal_mask.sum()),
        "candidate_normal_false_positive_rate": float(candidate_pred[normal_mask].mean()),
        "deployed_normal_false_positive_rate": float(deployed_pred[normal_mask].mean()),
        "classifier_normal_as_fault_rate": normal_fault_prediction_rate,
    })

    # Per-scenario recall on the first independent holdout.
    scenario_frame = first_holdout.copy()
    scenario_frame["candidate_predicted_anomaly"] = candidate_pred = (
        candidate_anomaly_scores(candidate_detector, first_holdout) > fixed_threshold
    ).astype(int)
    scenario_frame["deployed_predicted_anomaly"] = production_anomaly_predictions(
        deployed_detector, first_holdout
    )
    for scenario, group in scenario_frame[scenario_frame["is_anomaly"].astype(int) == 1].groupby("scenario_context"):
        scenario_rows.append({
            "scenario": scenario,
            "records": int(len(group)),
            "candidate_recall": float(group["candidate_predicted_anomaly"].mean()),
            "deployed_recall": float(group["deployed_predicted_anomaly"].mean()),
        })

    seed_df = pd.DataFrame(seed_rows)
    threshold_df = pd.DataFrame(threshold_rows)
    severity_df = pd.DataFrame(severity_rows)
    noise_df = pd.DataFrame(noise_rows)
    drift_df = pd.DataFrame(drift_rows)
    scenario_df = pd.DataFrame(scenario_rows)
    seed_df.to_csv(output_dir / "multi_seed_metrics.csv", index=False)
    threshold_df.to_csv(output_dir / "threshold_sensitivity.csv", index=False)
    severity_df.to_csv(output_dir / "severity_robustness.csv", index=False)
    noise_df.to_csv(output_dir / "noise_robustness.csv", index=False)
    drift_df.to_csv(output_dir / "normal_drift_robustness.csv", index=False)
    scenario_df.to_csv(output_dir / "per_scenario_recall.csv", index=False)

    numeric_seed_cols = [c for c in seed_df.columns if c != "seed"]
    aggregate = {
        column: {
            "mean": float(seed_df[column].mean()),
            "std": float(seed_df[column].std(ddof=1)) if len(seed_df) > 1 else 0.0,
            "min": float(seed_df[column].min()),
            "max": float(seed_df[column].max()),
        }
        for column in numeric_seed_cols
    }
    summary = {
        "seeds": list(seeds),
        "runs_per_scenario": runs_per_scenario,
        "steps_per_run": steps_per_run,
        "multi_seed_holdout_metrics": seed_rows,
        "multi_seed_aggregate": aggregate,
        "threshold_sensitivity": threshold_rows,
        "severity_robustness": severity_rows,
        "noise_robustness": noise_rows,
        "normal_drift_robustness": drift_rows,
        "per_scenario_recall": scenario_rows,
        "fixed_task60_candidate_threshold": fixed_threshold,
        "safety": {
            "deployed_models_modified": False,
            "production_inference_modified": False,
            "api_called": False,
            "sqlite_written": False,
        },
        "limitations": [
            "All evaluation labels and distributions come from the synthetic simulator.",
            "Task 60 candidate artifacts are fixed; Task 61 does not retrain or promote models.",
            "Multi-seed tests measure repeatability under the same simulator design, not independent real-world ground truth.",
            "Severity and drift profiles are controlled stress transformations, not observed production incidents.",
            "Normal drift is measured by false-positive rates on healthy reference records after a benign feature shift.",
        ],
    }
    (output_dir / "task61_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nMULTI-SEED SUMMARY (mean across seeds)")
    for metric in ("classifier_macro_f1", "candidate_balanced_accuracy", "candidate_f1", "candidate_recall", "candidate_specificity"):
        if metric in aggregate:
            print(f"{metric:34s} {aggregate[metric]['mean']:.4f} ± {aggregate[metric]['std']:.4f}")
    print("\nSEVERITY ROBUSTNESS")
    print(severity_df[["severity_strength", "candidate_balanced_accuracy", "candidate_recall", "candidate_specificity"]].to_string(index=False))
    print("\nNOISE ROBUSTNESS")
    print(noise_df[["noise_level_of_normal_std", "candidate_balanced_accuracy", "candidate_f1"]].to_string(index=False))
    print("\nNORMAL DRIFT")
    print(drift_df.to_string(index=False))
    print(f"\nReports written to: {output_dir}")
    print("Deployed models, FastAPI decisions, alerts, and SQLite data were not modified.")
    print("NOTE: Results are synthetic robustness experiments, not production performance claims.")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Task 61 robustness and generalization tests.")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--runs-per-scenario", type=int, default=30)
    parser.add_argument("--steps-per-run", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    try:
        run_experiment(tuple(args.seeds), args.runs_per_scenario, args.steps_per_run, args.output_dir)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise SystemExit(f"Task 61 could not run: {exc}") from exc


if __name__ == "__main__":
    main()
