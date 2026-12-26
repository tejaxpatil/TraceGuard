"""Task 75: bounded multi-wave soak test for cross-service shadow snapshots.

Sends only synthetic four-service snapshots to /api/v1/shadow/snapshots.
It never calls production telemetry ingestion or changes model artifacts.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import re
import statistics
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

DEFAULT_BASE_URL = "http://localhost:8000"
MAX_TOTAL_SNAPSHOTS = 120
MAX_BATCH_SIZE = 40
MAX_CONCURRENCY = 4
MAX_PAUSE_SECONDS = 10.0

SERVICES = (
    "auth-service",
    "order-service",
    "payment-service",
    "database-service",
)
PROFILES = (
    (32.0, 48.0, 65.0, 0.005, 45.0),
    (35.0, 52.0, 80.0, 0.006, 40.0),
    (38.0, 55.0, 95.0, 0.007, 35.0),
    (42.0, 60.0, 35.0, 0.001, 90.0),
)


def percentile(values: list[float], percentile_value: float) -> float | None:
    if not values:
        return None
    if not 0 <= percentile_value <= 100:
        raise ValueError("percentile_value must be between 0 and 100")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile_value / 100.0
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def validate_limits(total: int, batch_size: int, concurrency: int, pause_seconds: float, timeout: float) -> None:
    if not 1 <= total <= MAX_TOTAL_SNAPSHOTS:
        raise ValueError(f"total snapshots must be between 1 and {MAX_TOTAL_SNAPSHOTS}")
    if not 1 <= batch_size <= MAX_BATCH_SIZE:
        raise ValueError(f"batch size must be between 1 and {MAX_BATCH_SIZE}")
    if not 1 <= concurrency <= MAX_CONCURRENCY:
        raise ValueError(f"concurrency must be between 1 and {MAX_CONCURRENCY}")
    if not 0 <= pause_seconds <= MAX_PAUSE_SECONDS:
        raise ValueError(f"pause seconds must be between 0 and {MAX_PAUSE_SECONDS}")
    if not 1 <= timeout <= 120:
        raise ValueError("timeout must be between 1 and 120 seconds")


def build_snapshot(index: int, wave: int, anchor: datetime | None = None) -> dict[str, Any]:
    if index < 0 or wave < 1:
        raise ValueError("index must be non-negative and wave must be positive")
    base = anchor or datetime.now(timezone.utc)
    if base.tzinfo is None:
        raise ValueError("anchor must be timezone-aware")
    snapshot_id = f"task75-soak-w{wave}-{index:04d}-{uuid.uuid4().hex[:8]}"
    events = []
    for service_index, (service, profile) in enumerate(zip(SERVICES, PROFILES)):
        cpu, memory, latency, error_rate, request_rate = profile
        events.append({
            "timestamp": (base + timedelta(milliseconds=service_index * 100)).isoformat(),
            "service_name": service,
            "host": f"task75-{service}",
            "cpu_percent": cpu,
            "memory_percent": memory,
            "latency_ms": latency,
            "error_rate": error_rate,
            "request_rate": request_rate,
            "status": "healthy",
        })
    return {"snapshot_id": snapshot_id, "events": events}


def request_json(url: str, *, method: str = "GET", payload: dict[str, Any] | None = None,
                 timeout: float = 15.0) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json", "User-Agent": "TraceGuard-Task75-Soak/1.0"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
            return response.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            body = {"detail": raw[:1000]}
        return exc.code, body


def read_success_metric(base_url: str, timeout: float) -> float | None:
    req = urllib.request.Request(f"{base_url}/metrics", headers={"User-Agent": "TraceGuard-Task75-Soak/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            text = response.read().decode("utf-8", errors="replace")
    except Exception:
        return None
    match = re.search(r'^traceguard_cross_service_shadow_snapshots_total\{status="success"\}\s+([0-9.eE+-]+)\s*$', text, re.MULTILINE)
    return float(match.group(1)) if match else None


def send_one(base_url: str, index: int, wave: int, timeout: float) -> dict[str, Any]:
    payload = build_snapshot(index, wave)
    started = time.perf_counter()
    try:
        code, body = request_json(
            f"{base_url}/api/v1/shadow/snapshots", method="POST", payload=payload, timeout=timeout
        )
        elapsed = (time.perf_counter() - started) * 1000.0
        inference = body.get("inference") or {}
        predictions = inference.get("predictions") or []
        status = body.get("status", "http_error")
        return {
            "index": index, "wave": wave, "http_status": code, "status": status,
            "snapshot_id": payload["snapshot_id"], "duration_ms": round(elapsed, 4),
            "service_predictions": len(predictions),
            "error": body.get("detail") if code >= 400 else None,
        }
    except Exception as exc:
        elapsed = (time.perf_counter() - started) * 1000.0
        return {
            "index": index, "wave": wave, "http_status": None, "status": "client_error",
            "snapshot_id": payload["snapshot_id"], "duration_ms": round(elapsed, 4),
            "service_predictions": 0, "error": f"{type(exc).__name__}: {exc}",
        }


def summarize_wave(wave: int, results: list[dict[str, Any]], wall_seconds: float) -> dict[str, Any]:
    latencies = [r["duration_ms"] for r in results]
    successful = sum(r["status"] == "success" and r["http_status"] == 200 for r in results)
    rejected = sum(r["status"] == "rejected" or r["http_status"] == 422 for r in results)
    return {
        "wave": wave,
        "requested": len(results),
        "successful": successful,
        "rejected": rejected,
        "errors": len(results) - successful - rejected,
        "predictions_returned": sum(r["service_predictions"] for r in results),
        "wall_time_seconds": round(wall_seconds, 4),
        "throughput_snapshots_per_second": round(len(results) / wall_seconds, 4) if wall_seconds else None,
        "latency_mean_ms": round(statistics.mean(latencies), 4) if latencies else None,
        "latency_p50_ms": round(percentile(latencies, 50), 4) if latencies else None,
        "latency_p95_ms": round(percentile(latencies, 95), 4) if latencies else None,
        "latency_max_ms": round(max(latencies), 4) if latencies else None,
    }


def run_soak(base_url: str, total: int, batch_size: int, concurrency: int,
             pause_seconds: float, timeout: float) -> dict[str, Any]:
    validate_limits(total, batch_size, concurrency, pause_seconds, timeout)
    base_url = base_url.rstrip("/")

    health_code, health_before = request_json(f"{base_url}/health", timeout=timeout)
    if health_code != 200 or health_before.get("status") != "ok":
        raise RuntimeError(f"API health check failed: HTTP {health_code}; {health_before}")
    ready_code, readiness = request_json(f"{base_url}/api/v1/shadow/snapshots/status", timeout=timeout)
    if ready_code != 200 or not readiness.get("enabled") or not readiness.get("ready"):
        raise RuntimeError(f"Cross-service shadow endpoint is not ready: HTTP {ready_code}; {readiness}")
    stats_code, stats_before = request_json(f"{base_url}/api/v1/shadow/snapshots/stats", timeout=timeout)
    if stats_code != 200:
        raise RuntimeError(f"Could not read snapshot stats: HTTP {stats_code}; {stats_before}")
    metric_before = read_success_metric(base_url, timeout)

    wave_summaries: list[dict[str, Any]] = []
    all_results: list[dict[str, Any]] = []
    wall_started = time.perf_counter()
    wave_number = 0
    next_index = 0
    while next_index < total:
        wave_number += 1
        count = min(batch_size, total - next_index)
        wave_started = time.perf_counter()
        results: list[dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(send_one, base_url, idx, wave_number, timeout)
                       for idx in range(next_index, next_index + count)]
            for future in concurrent.futures.as_completed(futures):
                results.append(future.result())
        wave_wall = time.perf_counter() - wave_started
        results.sort(key=lambda item: item["index"])
        all_results.extend(results)
        wave_summaries.append(summarize_wave(wave_number, results, wave_wall))
        next_index += count
        if next_index < total and pause_seconds:
            time.sleep(pause_seconds)

    total_wall = time.perf_counter() - wall_started
    stats_after_code, stats_after = request_json(f"{base_url}/api/v1/shadow/snapshots/stats", timeout=timeout)
    if stats_after_code != 200:
        raise RuntimeError(f"Could not read post-test snapshot stats: HTTP {stats_after_code}; {stats_after}")
    health_after_code, health_after = request_json(f"{base_url}/health", timeout=timeout)
    metric_after = read_success_metric(base_url, timeout)

    total_success = sum(w["successful"] for w in wave_summaries)
    total_rejected = sum(w["rejected"] for w in wave_summaries)
    total_errors = sum(w["errors"] for w in wave_summaries)
    p95_values = [w["latency_p95_ms"] for w in wave_summaries if w["latency_p95_ms"] is not None]
    first_p95 = p95_values[0] if p95_values else None
    last_p95 = p95_values[-1] if p95_values else None
    p95_drift_percent = ((last_p95 - first_p95) / first_p95 * 100.0) if first_p95 else None

    return {
        "task": 75,
        "title": "Cross-service shadow multi-wave soak and health validation",
        "mode": "bounded_live_shadow_only",
        "base_url": base_url,
        "configuration": {
            "requested_snapshots": total, "batch_size": batch_size,
            "concurrency_per_wave": concurrency, "pause_between_waves_seconds": pause_seconds,
            "request_event_count": 4, "wave_count": len(wave_summaries),
        },
        "results": {
            "completed": len(all_results), "successful": total_success,
            "rejected": total_rejected, "client_or_server_errors": total_errors,
            "service_predictions_returned": sum(r["service_predictions"] for r in all_results),
            "wall_time_seconds": round(total_wall, 4),
            "throughput_snapshots_per_second": round(len(all_results) / total_wall, 4) if total_wall else None,
            "wave_p95_drift_percent_first_to_last": round(p95_drift_percent, 2) if p95_drift_percent is not None else None,
        },
        "waves": wave_summaries,
        "storage": {
            "before": stats_before, "after": stats_after,
            "successful_snapshot_count_delta": stats_after.get("successful", 0) - stats_before.get("successful", 0),
            "configured_retention_limit": stats_after.get("retention_limit"),
        },
        "health": {
            "before_http_status": health_code, "before": health_before,
            "after_http_status": health_after_code, "after": health_after,
            "healthy_after_run": health_after_code == 200 and health_after.get("status") == "ok",
        },
        "prometheus": {
            "success_counter_before": metric_before, "success_counter_after": metric_after,
            "counter_delta": metric_after - metric_before if metric_before is not None and metric_after is not None else None,
        },
        "request_results": all_results,
        "safety": {
            "production_telemetry_endpoint_called": False,
            "production_decisions_modified": False,
            "models_modified": False,
            "sqlite_directly_accessed": False,
            "maximum_total_snapshots": MAX_TOTAL_SNAPSHOTS,
            "maximum_batch_size": MAX_BATCH_SIZE,
            "maximum_concurrency": MAX_CONCURRENCY,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_BASE_URL)
    parser.add_argument("--requests", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--pause-seconds", type=float, default=2.0)
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--output-dir", default="reports/task75")
    args = parser.parse_args()
    try:
        validate_limits(args.requests, args.batch_size, args.concurrency, args.pause_seconds, args.timeout)
        report = run_soak(args.url, args.requests, args.batch_size, args.concurrency,
                          args.pause_seconds, args.timeout)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = output_dir / f"task75_soak_{stamp}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nReport saved: {path}")


if __name__ == "__main__":
    main()
