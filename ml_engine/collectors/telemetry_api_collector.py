from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import httpx

FIELDS = [
    "timestamp", "service_name", "host", "cpu_percent", "memory_percent",
    "latency_ms", "error_rate", "request_rate", "status",
]


def event_key(event: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(event.get("timestamp", "")),
        str(event.get("service_name", "")),
        str(event.get("host", "")),
    )


def load_existing_keys(jsonl_path: Path) -> set[tuple[str, str, str]]:
    keys: set[tuple[str, str, str]] = set()
    if not jsonl_path.exists():
        return keys
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                keys.add(event_key(json.loads(line)))
            except (json.JSONDecodeError, TypeError):
                continue
    return keys


def ensure_csv_header(csv_path: Path) -> None:
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=FIELDS).writeheader()


def collect_once(
    client: httpx.Client,
    api_url: str,
    limit: int,
    jsonl_path: Path,
    csv_path: Path,
    seen: set[tuple[str, str, str]],
) -> int:
    response = client.get(
        f"{api_url.rstrip('/')}/api/v1/telemetry",
        params={"limit": limit},
    )
    response.raise_for_status()
    payload = response.json()
    events = payload.get("events", [])
    new_events = [event for event in events if event_key(event) not in seen]
    new_events.sort(key=lambda item: item.get("timestamp", ""))

    if not new_events:
        print(f"No new telemetry events. API currently returned {payload.get('count', 0)}.")
        return 0

    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    ensure_csv_header(csv_path)

    with jsonl_path.open("a", encoding="utf-8") as jsonl_handle, \
            csv_path.open("a", newline="", encoding="utf-8") as csv_handle:
        writer = csv.DictWriter(csv_handle, fieldnames=FIELDS, extrasaction="ignore")
        for event in new_events:
            jsonl_handle.write(json.dumps(event, ensure_ascii=False) + "\n")
            writer.writerow({field: event.get(field) for field in FIELDS})
            seen.add(event_key(event))

    print(f"Collected {len(new_events)} new events | total unique events: {len(seen)}")
    return len(new_events)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect TraceGuard API telemetry into local raw datasets.")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--interval", type=float, default=5.0)
    parser.add_argument("--duration", type=int, default=0, help="Seconds; 0 runs until Ctrl+C.")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--output-dir", default="data/raw")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    jsonl_path = output_dir / "telemetry_events.jsonl"
    csv_path = output_dir / "telemetry_events.csv"
    seen = load_existing_keys(jsonl_path)
    started = time.monotonic()

    print(f"TraceGuard telemetry collector -> {args.api_url}")
    print(f"JSONL: {jsonl_path} | CSV: {csv_path}")
    print("Press Ctrl+C to stop.")

    with httpx.Client(timeout=10.0) as client:
        try:
            while True:
                try:
                    collect_once(client, args.api_url, args.limit, jsonl_path, csv_path, seen)
                except (httpx.HTTPError, ValueError) as exc:
                    print(f"Collection error: {exc}")
                if args.duration and time.monotonic() - started >= args.duration:
                    break
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\nCollector stopped.")

    print(f"Finished. Unique events saved: {len(seen)}")


if __name__ == "__main__":
    main()
