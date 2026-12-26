"""Generate a small, controlled order workflow to populate Prometheus and Jaeger.

This sends demo requests through order-service -> auth/payment/database services.
It does not post telemetry to FastAPI or write to the TraceGuard SQLite database.
The database microservice keeps these demo orders in its in-memory list.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request


def main() -> int:
    parser = argparse.ArgumentParser(description="Send a few healthy demo orders for live tracing.")
    parser.add_argument("--count", type=int, default=5, help="Number of demo orders (1-20).")
    parser.add_argument("--base-url", default="http://localhost:8004")
    parser.add_argument("--delay", type=float, default=0.5)
    args = parser.parse_args()
    if not 1 <= args.count <= 20:
        parser.error("--count must be between 1 and 20")
    if args.delay < 0 or args.delay > 10:
        parser.error("--delay must be between 0 and 10 seconds")

    print("TRACEGUARD — TASK 61 LIVE ORDER SMOKE")
    print(f"Sending {args.count} demo order(s) to {args.base_url.rstrip('/')}/orders")
    print("These requests create service metrics and distributed traces; no telemetry API or SQLite writes.")

    success = 0
    for index in range(1, args.count + 1):
        payload = {
            "user_id": "task61-demo-user",
            "item": f"Task61 observability smoke test {index}",
            "amount": 49.99,
        }
        request = urllib.request.Request(
            f"{args.base_url.rstrip('/')}/orders",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer traceguard-demo-token",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=8) as response:
                result = json.loads(response.read().decode("utf-8"))
                print(f"{index}/{args.count}: HTTP {response.status} | order_id={result.get('order_id')} | status={result.get('order_status')}")
                success += 1
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            print(f"{index}/{args.count}: HTTP {exc.code} | {detail}")
        except (urllib.error.URLError, TimeoutError) as exc:
            print(f"{index}/{args.count}: request failed | {exc}")
            return 1
        if index < args.count and args.delay:
            time.sleep(args.delay)

    print(f"\nCompleted: {success}/{args.count} successful orders")
    print("Check Prometheus metrics and Jaeger traces. If failures occurred, inspect the Order Service terminal first.")
    return 0 if success == args.count else 1


if __name__ == "__main__":
    sys.exit(main())
