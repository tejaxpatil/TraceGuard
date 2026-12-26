"""Read-only analysis of persisted TraceGuard production-vs-shadow predictions.

This utility does not call the API, write to SQLite, change model artifacts, or
make production decisions. It reports agreement and operational characteristics,
not model accuracy (there are no independently adjudicated labels in this store).
"""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = ROOT / "data" / "traceguard.db"
DEFAULT_OUTPUT = ROOT / "reports" / "task64"
TABLE = "shadow_inference_results"


def _number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _percent(numerator: int, denominator: int) -> float | None:
    return round(100.0 * numerator / denominator, 2) if denominator else None


def _quantile(values: list[float], q: float) -> float | None:
    """Linear-interpolated quantile; q is in [0, 1]."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 4)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    result = ordered[lower] + (ordered[upper] - ordered[lower]) * fraction
    return round(result, 4)


def read_records(db_path: Path, host: str | None = None) -> list[dict[str, Any]]:
    if not db_path.is_file():
        raise FileNotFoundError(f"SQLite database not found: {db_path}")

    # Open explicitly read-only. URL-encode spaces and other URI-sensitive chars.
    uri_path = quote(db_path.resolve().as_posix(), safe="/:\\")
    connection = sqlite3.connect(f"file:{uri_path}?mode=ro", uri=True, timeout=5)
    connection.row_factory = sqlite3.Row
    try:
        exists = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (TABLE,)
        ).fetchone()
        if not exists:
            raise RuntimeError(
                f"Table '{TABLE}' was not found. Confirm Task 62 shadow integration is applied."
            )
        rows = connection.execute(
            f"SELECT id, created_at, status, service_name, production_scenario, "
            f"production_is_anomaly, shadow_scenario, shadow_confidence, "
            f"shadow_is_anomaly, shadow_anomaly_score, anomaly_threshold, "
            f"classifier_duration_ms, anomaly_duration_ms, total_duration_ms, "
            f"error, payload FROM {TABLE} ORDER BY id ASC"
        ).fetchall()
    finally:
        connection.close()

    records: list[dict[str, Any]] = []
    for row in rows:
        payload = json.loads(row["payload"] or "{}")
        telemetry = payload.get("telemetry") or {}
        record = {
            "id": int(row["id"]),
            "created_at": row["created_at"],
            "status": row["status"],
            "service_name": row["service_name"],
            "host": telemetry.get("host"),
            "production_scenario": row["production_scenario"],
            "production_is_anomaly": (
                None if row["production_is_anomaly"] is None
                else bool(row["production_is_anomaly"])
            ),
            "shadow_scenario": row["shadow_scenario"],
            "shadow_confidence": _number(row["shadow_confidence"]),
            "shadow_is_anomaly": (
                None if row["shadow_is_anomaly"] is None
                else bool(row["shadow_is_anomaly"])
            ),
            "shadow_anomaly_score": _number(row["shadow_anomaly_score"]),
            "anomaly_threshold": _number(row["anomaly_threshold"]),
            "classifier_duration_ms": _number(row["classifier_duration_ms"]),
            "anomaly_duration_ms": _number(row["anomaly_duration_ms"]),
            "total_duration_ms": _number(row["total_duration_ms"]),
            "error": row["error"],
        }
        if host is None or record["host"] == host:
            records.append(record)
    return records


def build_report(records: list[dict[str, Any]], host_filter: str | None,
                 minimum_observations: int) -> dict[str, Any]:
    successes = [r for r in records if r["status"] == "success"]
    failures = [r for r in records if r["status"] != "success"]
    scenario_pairs = [
        r for r in successes
        if r["production_scenario"] is not None and r["shadow_scenario"] is not None
    ]
    anomaly_pairs = [
        r for r in successes
        if r["production_is_anomaly"] is not None and r["shadow_is_anomaly"] is not None
    ]

    scenario_agreements = sum(
        r["production_scenario"] == r["shadow_scenario"] for r in scenario_pairs
    )
    anomaly_agreements = sum(
        r["production_is_anomaly"] == r["shadow_is_anomaly"] for r in anomaly_pairs
    )

    scenario_matrix: Counter[tuple[str, str]] = Counter(
        (str(r["production_scenario"]), str(r["shadow_scenario"]))
        for r in scenario_pairs
    )
    per_service: dict[str, dict[str, Any]] = {}
    services = sorted({str(r["service_name"] or "unknown") for r in successes})
    for service in services:
        subset = [r for r in successes if str(r["service_name"] or "unknown") == service]
        scenario_subset = [r for r in subset if r["production_scenario"] is not None and r["shadow_scenario"] is not None]
        anomaly_subset = [r for r in subset if r["production_is_anomaly"] is not None and r["shadow_is_anomaly"] is not None]
        per_service[service] = {
            "records": len(subset),
            "scenario_agreements": sum(r["production_scenario"] == r["shadow_scenario"] for r in scenario_subset),
            "scenario_comparisons": len(scenario_subset),
            "scenario_agreement_percent": _percent(
                sum(r["production_scenario"] == r["shadow_scenario"] for r in scenario_subset),
                len(scenario_subset),
            ),
            "anomaly_agreements": sum(r["production_is_anomaly"] == r["shadow_is_anomaly"] for r in anomaly_subset),
            "anomaly_comparisons": len(anomaly_subset),
            "anomaly_agreement_percent": _percent(
                sum(r["production_is_anomaly"] == r["shadow_is_anomaly"] for r in anomaly_subset),
                len(anomaly_subset),
            ),
        }

    confidences = [r["shadow_confidence"] for r in successes if r["shadow_confidence"] is not None]
    durations = [r["total_duration_ms"] for r in successes if r["total_duration_ms"] is not None]
    classifier_durations = [r["classifier_duration_ms"] for r in successes if r["classifier_duration_ms"] is not None]
    anomaly_durations = [r["anomaly_duration_ms"] for r in successes if r["anomaly_duration_ms"] is not None]
    prediction_counts = Counter(str(r["shadow_scenario"]) for r in successes if r["shadow_scenario"] is not None)

    # Evidence gate is deliberately conservative: volume is necessary but not
    # sufficient, and this store contains no independently adjudicated labels.
    enough_volume = len(successes) >= minimum_observations
    report = {
        "task": "Task 64 — Shadow Evidence Analysis",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "database_scope": "read_only",
        "host_filter": host_filter,
        "minimum_observations_for_review": minimum_observations,
        "sample": {
            "total_records": len(records),
            "successful": len(successes),
            "failed": len(failures),
            "success_rate_percent": _percent(len(successes), len(records)),
        },
        "production_shadow_comparison": {
            "scenario_comparisons": len(scenario_pairs),
            "scenario_agreements": scenario_agreements,
            "scenario_disagreements": len(scenario_pairs) - scenario_agreements,
            "scenario_agreement_percent": _percent(scenario_agreements, len(scenario_pairs)),
            "anomaly_comparisons": len(anomaly_pairs),
            "anomaly_agreements": anomaly_agreements,
            "anomaly_disagreements": len(anomaly_pairs) - anomaly_agreements,
            "anomaly_agreement_percent": _percent(anomaly_agreements, len(anomaly_pairs)),
            "scenario_pair_counts": [
                {"production": production, "shadow": shadow, "count": count}
                for (production, shadow), count in sorted(scenario_matrix.items())
            ],
        },
        "shadow_outputs": {
            "scenario_prediction_counts": dict(sorted(prediction_counts.items())),
            "confidence_mean": round(sum(confidences) / len(confidences), 6) if confidences else None,
            "confidence_p50": _quantile(confidences, 0.50),
            "confidence_p90": _quantile(confidences, 0.90),
        },
        "latency_ms": {
            "total_p50": _quantile(durations, 0.50),
            "total_p95": _quantile(durations, 0.95),
            "classifier_p50": _quantile(classifier_durations, 0.50),
            "anomaly_p50": _quantile(anomaly_durations, 0.50),
        },
        "per_service": per_service,
        "promotion_review": {
            "status": "REVIEW_REQUIRED" if enough_volume else "HOLD_INSUFFICIENT_SHADOW_SAMPLE",
            "successful_observations_required": minimum_observations,
            "successful_observations_available": len(successes),
            "independent_ground_truth_available": False,
            "eligible_for_automatic_promotion": False,
            "recommendation": (
                "Do not promote from shadow agreement alone. Review a larger shadow sample "
                "and validate against independently adjudicated event labels before any promotion decision."
            ),
        },
        "interpretation_limits": [
            "Production-versus-shadow agreement is not model accuracy.",
            "The deployed classifier and Task 60 candidate were trained with different label semantics; scenario disagreement is descriptive only.",
            "Anomaly agreement is not correctness without independent event labels.",
            "Synthetic replay inputs are integration evidence, not production ground truth.",
            "Classifier confidence is a model score, not a calibrated probability.",
            "The default 100-observation review trigger is an operational triage setting, not a statistical sufficiency guarantee.",
        ],
    }
    return report


def write_outputs(records: list[dict[str, Any]], report: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "task64_shadow_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    fields = [
        "id", "created_at", "host", "service_name", "status",
        "production_scenario", "shadow_scenario", "scenario_agreement",
        "production_is_anomaly", "shadow_is_anomaly", "anomaly_agreement",
        "shadow_confidence", "shadow_anomaly_score", "anomaly_threshold",
        "classifier_duration_ms", "anomaly_duration_ms", "total_duration_ms", "error",
    ]
    with (output_dir / "task64_shadow_records.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for r in records:
            writer.writerow({
                **r,
                "scenario_agreement": (
                    "" if r["production_scenario"] is None or r["shadow_scenario"] is None
                    else r["production_scenario"] == r["shadow_scenario"]
                ),
                "anomaly_agreement": (
                    "" if r["production_is_anomaly"] is None or r["shadow_is_anomaly"] is None
                    else r["production_is_anomaly"] == r["shadow_is_anomaly"]
                ),
            })

    comparison = report["production_shadow_comparison"]
    sample = report["sample"]
    review = report["promotion_review"]
    scope = "read-only SQLite analysis"
    if report["host_filter"]:
        scope += f" (host={report['host_filter']})"
    lines = [
        "# Task 64 — Shadow Evidence Analysis", "",
        f"- Generated: {report['generated_at']}",
        f"- Scope: {scope}",
        "", "## Execution summary", "",
        f"- Records analysed: {sample['total_records']}",
        f"- Successful: {sample['successful']}",
        f"- Failed: {sample['failed']}",
        f"- Success rate: {sample['success_rate_percent']}%",
        "", "## Production-versus-shadow comparison", "",
        f"- Scenario agreement: {comparison['scenario_agreements']}/{comparison['scenario_comparisons']} ({comparison['scenario_agreement_percent']}%)",
        f"- Anomaly agreement: {comparison['anomaly_agreements']}/{comparison['anomaly_comparisons']} ({comparison['anomaly_agreement_percent']}%)",
        "", "Scenario pair counts:", "",
        "| Production prediction | Shadow prediction | Count |",
        "|---|---|---:|",
    ]
    for item in comparison["scenario_pair_counts"]:
        lines.append(f"| {item['production']} | {item['shadow']} | {item['count']} |")
    lines.extend([
        "", "## Latency", "",
        f"- Total inference p50: {report['latency_ms']['total_p50']} ms",
        f"- Total inference p95: {report['latency_ms']['total_p95']} ms",
        f"- Classifier p50: {report['latency_ms']['classifier_p50']} ms",
        f"- Anomaly detector p50: {report['latency_ms']['anomaly_p50']} ms",
        "", "## Promotion review", "",
        f"- Status: **{review['status']}**",
        f"- Minimum observations for review: {review['successful_observations_required']}",
        f"- Successful observations available: {review['successful_observations_available']}",
        "- Note: the default 100-observation trigger is an operational review threshold, not a statistical sufficiency guarantee.",
        "- Independent ground truth available: **No**",
        "- Automatic promotion eligible: **No**",
        f"- Recommendation: {review['recommendation']}",
        "", "## Limitations", "",
    ])
    lines.extend(f"- {item}" for item in report["interpretation_limits"])
    lines.append("")
    (output_dir / "TASK64_SHADOW_ANALYSIS.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB, help="SQLite DB path (read-only).")
    parser.add_argument("--host", default=None, help="Optional exact telemetry host filter, e.g. task62-controlled-replay.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--min-observations", type=int, default=100)
    args = parser.parse_args()
    if args.min_observations < 1:
        parser.error("--min-observations must be >= 1")

    records = read_records(args.db_path, args.host)
    report = build_report(records, args.host, args.min_observations)
    write_outputs(records, report, args.output_dir)
    print(json.dumps({
        "records_analysed": report["sample"]["total_records"],
        "successful": report["sample"]["successful"],
        "failed": report["sample"]["failed"],
        "scenario_agreement_percent": report["production_shadow_comparison"]["scenario_agreement_percent"],
        "anomaly_agreement_percent": report["production_shadow_comparison"]["anomaly_agreement_percent"],
        "promotion_review_status": report["promotion_review"]["status"],
        "output_dir": str(args.output_dir.resolve()),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
