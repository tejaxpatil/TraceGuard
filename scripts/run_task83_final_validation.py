from __future__ import annotations

import argparse
import json
import re
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "reports" / "task83"


def _request(base_url: str, path: str, *, method: str = "GET", payload: dict[str, Any] | None = None, timeout: float = 15.0) -> tuple[int, dict[str, Any] | str, dict[str, str]]:
    data = None if payload is None else json.dumps(payload, separators=(",", ":")).encode("utf-8")
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = Request(base_url.rstrip("/") + path, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=timeout) as response:
            raw = response.read()
            content_type = response.headers.get("Content-Type", "")
            if "json" in content_type:
                body: dict[str, Any] | str = json.loads(raw.decode("utf-8"))
            else:
                body = raw.decode("utf-8", errors="replace")
            return response.status, body, {k.lower(): v for k, v in response.headers.items()}
    except HTTPError as exc:
        raw = exc.read()
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            body = raw.decode("utf-8", errors="replace")
        return exc.code, body, {k.lower(): v for k, v in exc.headers.items()}
    except URLError as exc:
        raise RuntimeError(f"Could not reach {base_url}{path}: {exc.reason}") from exc


def _check(checks: list[dict[str, Any]], name: str, passed: bool, details: Any = None) -> None:
    checks.append({"name": name, "passed": bool(passed), "details": details})


def _snapshot_payload(snapshot_id: str) -> dict[str, Any]:
    base = datetime.now(timezone.utc)
    specs = [
        ("auth-service", 32.0, 48.0, 65.0, 0.005, 45.0),
        ("order-service", 35.0, 52.0, 80.0, 0.006, 40.0),
        ("payment-service", 38.0, 55.0, 95.0, 0.007, 35.0),
    ]
    events = []
    for index, (service, cpu, memory, latency, error_rate, request_rate) in enumerate(specs):
        events.append(
            {
                "timestamp": (base + timedelta(milliseconds=index * 100)).isoformat().replace("+00:00", "Z"),
                "service_name": service,
                "host": "task83-validation",
                "cpu_percent": cpu,
                "memory_percent": memory,
                "latency_ms": latency,
                "error_rate": error_rate,
                "request_rate": request_rate,
                "status": "healthy",
            }
        )
    return {"snapshot_id": snapshot_id, "events": events}


def _metric_value(text: str, metric: str) -> float | None:
    pattern = re.compile(rf"^{re.escape(metric)}(?:\{{[^}}]*\}})?\s+([0-9eE+\-.]+)$", re.MULTILINE)
    match = pattern.search(text)
    return None if match is None else float(match.group(1))


def run_validation(base_url: str, timeout: float, live_write: bool) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    timings: dict[str, float] = {}
    errors: list[str] = []

    def get_json(name: str, path: str) -> dict[str, Any] | None:
        started = time.perf_counter()
        try:
            status, body, _headers = _request(base_url, path, timeout=timeout)
            timings[name] = round((time.perf_counter() - started) * 1000, 2)
            ok = status == 200 and isinstance(body, dict)
            _check(checks, name, ok, {"http_status": status})
            if not ok:
                errors.append(f"{name}: expected HTTP 200 JSON; got {status}")
                return None
            return body
        except Exception as exc:
            timings[name] = round((time.perf_counter() - started) * 1000, 2)
            _check(checks, name, False, str(exc))
            errors.append(f"{name}: {exc}")
            return None

    health = get_json("api_health", "/health")
    if health is not None:
        passed = health.get("status") == "ok" and health.get("database") == "connected"
        _check(checks, "sqlite_connected", passed, health.get("storage"))
        if not passed:
            errors.append("API health did not report status=ok and database=connected")

    shadow_status = get_json("legacy_shadow_status", "/api/v1/shadow/status")
    if shadow_status is not None:
        passed = bool(shadow_status.get("enabled")) and bool(shadow_status.get("ready"))
        _check(checks, "legacy_shadow_candidate_ready", passed, shadow_status)
        if not passed:
            errors.append("Legacy Task 60 shadow model is not ready")

    legacy_stats = get_json("legacy_shadow_stats", "/api/v1/shadow/stats")
    _ = legacy_stats

    snapshot_status = get_json("cross_service_snapshot_status", "/api/v1/shadow/snapshots/status")
    if snapshot_status is not None:
        passed = bool(snapshot_status.get("enabled")) and bool(snapshot_status.get("ready"))
        passed = passed and snapshot_status.get("minimum_services") == 3
        _check(checks, "task69_snapshot_candidate_ready", passed, snapshot_status)
        if not passed:
            errors.append("Task 69 snapshot shadow candidate is not ready or has unexpected minimum service count")

    snapshot_stats_before = get_json("snapshot_stats_before", "/api/v1/shadow/snapshots/stats")
    snapshot_results = get_json("snapshot_history", "/api/v1/shadow/snapshots/results?limit=5")
    monitor_status = get_json("monitor_status", "/api/v1/shadow/snapshots/monitor/status")
    monitor_stats = get_json("monitor_stats", "/api/v1/shadow/snapshots/monitor/stats")
    monitor_alerts = get_json("monitor_alerts", "/api/v1/shadow/snapshots/monitor/alerts?limit=5")
    episode_stats = get_json("episode_stats", "/api/v1/shadow/snapshots/monitor/episodes/stats")
    episodes = get_json("episode_history", "/api/v1/shadow/snapshots/monitor/episodes?limit=5")

    if monitor_status is not None:
        _check(checks, "shadow_monitoring_enabled", bool(monitor_status.get("enabled")), monitor_status)
    if monitor_stats is not None:
        _check(checks, "monitoring_stats_shape", all(k in monitor_stats for k in ("total_findings", "open", "acknowledged", "resolved")), list(monitor_stats))
    if episode_stats is not None:
        _check(checks, "episode_stats_shape", all(k in episode_stats for k in ("total_episodes", "open", "acknowledged", "resolved")), list(episode_stats))
    if snapshot_results is not None:
        _check(checks, "snapshot_history_shape", isinstance(snapshot_results.get("results"), list), list(snapshot_results))
    if monitor_alerts is not None:
        _check(checks, "monitor_alert_history_shape", isinstance(monitor_alerts.get("results"), list), list(monitor_alerts))
    if episodes is not None:
        _check(checks, "episode_history_shape", isinstance(episodes.get("results"), list), list(episodes))

    metrics_status, metrics_body, metrics_headers = _request(base_url, "/metrics", timeout=timeout)
    metrics_text = metrics_body if isinstance(metrics_body, str) else json.dumps(metrics_body)
    _check(checks, "prometheus_metrics_endpoint", metrics_status == 200 and "traceguard_cross_service_shadow_snapshots_total" in metrics_text, {"http_status": metrics_status})
    if metrics_status != 200 or "traceguard_cross_service_shadow_snapshots_total" not in metrics_text:
        errors.append("Prometheus metrics endpoint did not expose cross-service shadow metrics")

    security_headers = {
        "x-content-type-options": "nosniff",
        "x-frame-options": "DENY",
        "referrer-policy": "no-referrer",
        "cache-control": "no-store",
    }
    security_status_code, _security_body, security_response_headers = _request(
        base_url, "/api/v1/shadow/snapshots/status", timeout=timeout
    )
    security_headers_ok = security_status_code == 200 and all(
        security_response_headers.get(k) == v for k, v in security_headers.items()
    )
    _check(
        checks,
        "security_headers",
        security_headers_ok,
        {"http_status": security_status_code, **{k: security_response_headers.get(k) for k in security_headers}},
    )

    idempotency: dict[str, Any] | None = None
    if live_write:
        snapshot_id = "task83-final-" + uuid.uuid4().hex[:20]
        payload = _snapshot_payload(snapshot_id)
        before_total = None if snapshot_stats_before is None else snapshot_stats_before.get("total_snapshots")
        first_status, first_body, _ = _request(base_url, "/api/v1/shadow/snapshots", method="POST", payload=payload, timeout=timeout)
        _check(checks, "first_snapshot_submission", first_status == 200 and isinstance(first_body, dict) and first_body.get("status") == "success", {"http_status": first_status})
        if first_status != 200 or not isinstance(first_body, dict):
            errors.append("Task 83 synthetic snapshot submission did not succeed")
        else:
            retry_status, retry_body, _ = _request(base_url, "/api/v1/shadow/snapshots", method="POST", payload=payload, timeout=timeout)
            same_id = first_body.get("id") is not None and retry_body.get("id") == first_body.get("id") if isinstance(retry_body, dict) else False
            replay_flag = isinstance(retry_body, dict) and retry_body.get("idempotent_replay") is True
            _check(checks, "identical_retry_returns_same_id", retry_status == 200 and same_id and replay_flag, {"http_status": retry_status, "first_id": first_body.get("id"), "retry_id": retry_body.get("id") if isinstance(retry_body, dict) else None, "idempotent_replay": retry_body.get("idempotent_replay") if isinstance(retry_body, dict) else None})
            changed = json.loads(json.dumps(payload))
            changed["events"][0]["cpu_percent"] = 33.0
            conflict_status, _conflict_body, _ = _request(base_url, "/api/v1/shadow/snapshots", method="POST", payload=changed, timeout=timeout)
            _check(checks, "changed_payload_returns_409", conflict_status == 409, {"http_status": conflict_status})
            after_stats = get_json("snapshot_stats_after", "/api/v1/shadow/snapshots/stats")
            delta = None if after_stats is None or before_total is None else after_stats.get("total_snapshots", 0) - before_total
            _check(checks, "idempotent_retry_writes_one_record", delta == 1, {"before": before_total, "after": None if after_stats is None else after_stats.get("total_snapshots"), "delta": delta})
            idempotency = {"snapshot_id": snapshot_id, "first_id": first_body.get("id"), "retry_id": retry_body.get("id") if isinstance(retry_body, dict) else None, "retry_flag": retry_body.get("idempotent_replay") if isinstance(retry_body, dict) else None, "changed_payload_http_status": conflict_status}

    health_after = get_json("api_health_after", "/health")
    if health is not None and health_after is not None:
        before_storage = health.get("storage", {})
        after_storage = health_after.get("storage", {})
        stable = before_storage.get("telemetry_records") == after_storage.get("telemetry_records") and before_storage.get("intelligence_records") == after_storage.get("intelligence_records")
        _check(checks, "production_telemetry_counts_unchanged", stable, {"before": before_storage, "after": after_storage})
        if not stable:
            errors.append("Production telemetry/intelligence counts changed during snapshot validation")

    passed_count = sum(1 for item in checks if item["passed"])
    report = {
        "task": 83,
        "title": "TraceGuard final integrated system validation",
        "base_url": base_url,
        "mode": "live_shadow_validation_with_one_synthetic_snapshot" if live_write else "read_only_smoke_validation",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "checks_passed": passed_count,
        "checks_total": len(checks),
        "all_checks_passed": passed_count == len(checks),
        "checks": checks,
        "request_timings_ms": timings,
        "idempotency_probe": idempotency,
        "limitations": [
            "This validates the local development deployment, not external production security or multi-host scale.",
            "One unique synthetic cross-service shadow snapshot is written when --read-only is not specified.",
            "No production telemetry endpoint, production model, production alert decision or SQLite production telemetry row is intentionally modified."
        ],
        "errors": errors,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    output = REPORT_DIR / f"task83_final_validation_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(output)
    print(json.dumps(report, indent=2))
    print(f"\nReport saved: {output}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run TraceGuard Task 83 final local-system validation.")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--read-only", action="store_true", help="Skip the live idempotency probe; do not write a synthetic snapshot.")
    args = parser.parse_args()
    try:
        report = run_validation(args.base_url, args.timeout, live_write=not args.read_only)
    except Exception as exc:
        print(json.dumps({"task": 83, "fatal_error": str(exc)}, indent=2), file=sys.stderr)
        return 2
    return 0 if report["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
