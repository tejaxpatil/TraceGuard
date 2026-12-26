from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

QUERIES = {
    "request_rate": 'sum by (service) (rate(traceguard_http_requests_total[5m]))',
    "request_observations_5m": 'sum by (service) (increase(traceguard_http_request_duration_seconds_count[5m]))',
    "p95_latency_seconds": (
        'histogram_quantile(0.95, '
        'sum by (le, service) (rate(traceguard_http_request_duration_seconds_bucket[5m])))'
    ),
}


def query_prometheus(client: httpx.Client, base_url: str, query: str) -> list[dict[str, Any]]:
    response = client.get(
        f"{base_url.rstrip('/')}/api/v1/query",
        params={"query": query},
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("status") != "success":
        raise RuntimeError(f"Prometheus query failed: {payload}")
    return payload.get("data", {}).get("result", [])


def main() -> None:
    parser = argparse.ArgumentParser(description="Snapshot TraceGuard Prometheus metrics.")
    parser.add_argument("--prometheus-url", default="http://127.0.0.1:9090")
    parser.add_argument("--interval", type=float, default=15.0)
    parser.add_argument("--duration", type=int, default=0, help="Seconds; 0 runs until Ctrl+C.")
    parser.add_argument("--output", default="data/raw/prometheus_snapshots.jsonl")
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    print(f"TraceGuard Prometheus collector -> {args.prometheus_url}")
    print(f"Output: {output} | interval: {args.interval}s")
    print("Press Ctrl+C to stop.")

    with httpx.Client(timeout=10.0) as client, output.open("a", encoding="utf-8") as handle:
        try:
            while True:
                snapshot: dict[str, Any] = {
                    "collected_at": datetime.now(timezone.utc).isoformat(),
                    "source": "prometheus",
                    "metrics": {},
                }
                try:
                    for name, query in QUERIES.items():
                        snapshot["metrics"][name] = query_prometheus(
                            client, args.prometheus_url, query
                        )
                    handle.write(json.dumps(snapshot, ensure_ascii=False) + "\n")
                    handle.flush()
                    service_count = len(snapshot["metrics"]["request_rate"])
                    print(f"Saved Prometheus snapshot | services with request-rate series: {service_count}")
                except (httpx.HTTPError, RuntimeError, ValueError) as exc:
                    print(f"Collection error: {exc}")

                if args.duration and time.monotonic() - started >= args.duration:
                    break
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\nCollector stopped.")


if __name__ == "__main__":
    main()
