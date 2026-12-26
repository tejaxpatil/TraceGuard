"""Task 74: bounded live load test for the Task 72 snapshot-shadow endpoint.

This script sends complete synthetic snapshots only to the shadow endpoint. It does
not call the production telemetry endpoint or alter model artifacts.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import statistics
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

SERVICES = (
    "auth-service",
    "order-service",
    "payment-service",
    "database-service",
)
DEFAULT_BASE_URL = "http://localhost:8000"
MAX_REQUESTS = 200
MAX_CONCURRENCY = 8


def percentile(values: list[float], percentile_value: float) -> float | None:
    """Return linearly interpolated percentile; None for an empty series."""
    if not values:
        return None
    if not 0 <= percentile_value <= 100:
        raise ValueError("percentile_value must be between 0 and 100")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile_value / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def build_snapshot(index: int, base_time: datetime | None = None) -> dict[str, Any]:
    """Build one normal four-service snapshot with an explicit shared ID."""
    if index < 0:
        raise ValueError("index must be non-negative")
    anchor = base_time or datetime.now(timezone.utc)
    if anchor.tzinfo is None:
        raise ValueError("base_time must be timezone-aware")
    snapshot_id = f"task74-load-{index:04d}-{uuid.uuid4().hex[:8]}"
    profiles = (
        (32.0, 48.0, 65.0, 0.005, 45.0),
        (35.0, 52.0, 80.0, 0.006, 40.0),
        (38.0, 55.0, 95.0, 0.007, 35.0),
        (42.0, 60.0, 35.0, 0.001, 90.0),
    )
    events = []
    for service_index, (service, profile) in enumerate(zip(SERVICES, profiles)):
        cpu, memory, latency, error_rate, request_rate = profile
        events.append({
            "timestamp": (anchor + timedelta(milliseconds=service_index * 100)).isoformat(),
            "service_name": service,
            "host": f"task74-{service}",
            "cpu_percent": cpu,
            "memory_percent": memory,
            "latency_ms": latency,
            "error_rate": error_rate,
            "request_rate": request_rate,
            "status": "healthy",
        })
    return {"snapshot_id": snapshot_id, "events": events}


def _request_json(url: str, *, method: str = "GET", payload: dict[str, Any] | None = None,
                  timeout: float = 10.0) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json", "User-Agent": "TraceGuard-Task74-LoadTest/1.0"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
            parsed = json.loads(body) if body else {}
            return response.status, parsed
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body) if body else {}
        except json.JSONDecodeError:
            parsed = {"detail": body[:1000]}
        return exc.code, parsed


def _send_one(base_url: str, index: int, timeout: float) -> dict[str, Any]:
    payload = build_snapshot(index)
    started = time.perf_counter()
    try:
        status_code, body = _request_json(
            f"{base_url}/api/v1/shadow/snapshots",
            method="POST",
            payload=payload,
            timeout=timeout,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return {
            "index": index,
            "http_status": status_code,
            "status": body.get("status", "http_error"),
            "snapshot_id": payload["snapshot_id"],
            "duration_ms": round(elapsed_ms, 4),
            "service_predictions": len((body.get("inference") or {}).get("predictions", [])),
            "error": body.get("detail") if status_code >= 400 else None,
        }
    except Exception as exc:  # network timeout, refused connection, malformed response
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return {
            "index": index,
            "http_status": None,
            "status": "client_error",
            "snapshot_id": payload["snapshot_id"],
            "duration_ms": round(elapsed_ms, 4),
            "service_predictions": 0,
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_load_test(base_url: str, requests: int, concurrency: int, timeout: float) -> dict[str, Any]:
    """Run a bounded concurrent test and return a JSON-serializable report."""
    base_url = base_url.rstrip("/")
    status_code, readiness = _request_json(f"{base_url}/api/v1/shadow/snapshots/status", timeout=timeout)
    if status_code != 200 or not readiness.get("enabled") or not readiness.get("ready"):
        raise RuntimeError(f"Snapshot shadow endpoint is not ready: HTTP {status_code}; {readiness}")

    before_code, before_stats = _request_json(f"{base_url}/api/v1/shadow/snapshots/stats", timeout=timeout)
    if before_code != 200:
        raise RuntimeError(f"Could not read pre-test stats: HTTP {before_code}; {before_stats}")

    wall_started = time.perf_counter()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(_send_one, base_url, i, timeout) for i in range(requests)]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
    wall_seconds = time.perf_counter() - wall_started
    results.sort(key=lambda item: item["index"])

    after_code, after_stats = _request_json(f"{base_url}/api/v1/shadow/snapshots/stats", timeout=timeout)
    if after_code != 200:
        raise RuntimeError(f"Could not read post-test stats: HTTP {after_code}; {after_stats}")

    latencies = [item["duration_ms"] for item in results]
    successful = sum(item["status"] == "success" and item["http_status"] == 200 for item in results)
    rejected = sum(item["status"] == "rejected" or item["http_status"] == 422 for item in results)
    errors = len(results) - successful - rejected
    return {
        "task": 74,
        "mode": "bounded_live_shadow_load_test",
        "base_url": base_url,
        "requested_snapshots": requests,
        "concurrency": concurrency,
        "request_event_count": 4,
        "results": {
            "completed": len(results),
            "successful": successful,
            "rejected": rejected,
            "client_or_server_errors": errors,
            "service_predictions_returned": sum(item["service_predictions"] for item in results),
            "wall_time_seconds": round(wall_seconds, 4),
            "throughput_snapshots_per_second": round(len(results) / wall_seconds, 4) if wall_seconds else None,
            "latency_mean_ms": round(statistics.mean(latencies), 4) if latencies else None,
            "latency_p50_ms": round(percentile(latencies, 50), 4) if latencies else None,
            "latency_p95_ms": round(percentile(latencies, 95), 4) if latencies else None,
            "latency_max_ms": round(max(latencies), 4) if latencies else None,
        },
        "storage": {
            "before": before_stats,
            "after": after_stats,
            "configured_retention_limit": after_stats.get("retention_limit"),
        },
        "request_results": results,
        "safety": {
            "production_telemetry_endpoint_called": False,
            "production_decisions_modified": False,
            "models_modified": False,
            "request_count_cap": MAX_REQUESTS,
            "concurrency_cap": MAX_CONCURRENCY,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_BASE_URL, help="TraceGuard API base URL")
    parser.add_argument("--requests", type=int, default=40, help=f"Snapshots to send (1-{MAX_REQUESTS})")
    parser.add_argument("--concurrency", type=int, default=4, help=f"Concurrent requests (1-{MAX_CONCURRENCY})")
    parser.add_argument("--timeout", type=float, default=15.0, help="Per-request timeout in seconds")
    parser.add_argument("--output-dir", default="reports/task74", help="Report output directory")
    args = parser.parse_args()

    if not 1 <= args.requests <= MAX_REQUESTS:
        parser.error(f"--requests must be between 1 and {MAX_REQUESTS}")
    if not 1 <= args.concurrency <= MAX_CONCURRENCY:
        parser.error(f"--concurrency must be between 1 and {MAX_CONCURRENCY}")
    if not 1 <= args.timeout <= 120:
        parser.error("--timeout must be between 1 and 120 seconds")

    report = run_load_test(args.url, args.requests, args.concurrency, args.timeout)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_path = output_dir / f"task74_live_load_{stamp}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nReport saved: {report_path}")


if __name__ == "__main__":
    main()
