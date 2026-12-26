"""Read-only health check for the live TraceGuard API, Prometheus and Jaeger."""
from __future__ import annotations

import json
import sys
from urllib.error import URLError, HTTPError
from urllib.request import urlopen

API = "http://localhost:8000"
PROMETHEUS = "http://localhost:9090"
JAEGER = "http://localhost:16686"
EXPECTED_JOBS = {
    "traceguard-auth",
    "traceguard-payment",
    "traceguard-database",
    "traceguard-order",
}


def get_json(url: str, timeout: float = 4.0):
    with urlopen(url, timeout=timeout) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status} from {url}")
        return json.loads(response.read().decode("utf-8"))


def main() -> int:
    failed = False
    print("TRACEGUARD — TASK 61 LIVE OBSERVABILITY CHECK")

    try:
        health = get_json(f"{API}/health")
        ok = health.get("status") == "ok" and health.get("database") == "connected"
        print(f"FastAPI: {'UP' if ok else 'CHECK'} | {health}")
        failed |= not ok
    except (URLError, HTTPError, TimeoutError, ValueError, RuntimeError) as exc:
        print(f"FastAPI: DOWN | {exc}")
        failed = True

    try:
        response = get_json(f"{PROMETHEUS}/api/v1/targets")
        targets = response.get("data", {}).get("activeTargets", [])
        found_jobs = set()
        for target in targets:
            job = target.get("labels", {}).get("job", "unknown")
            health = target.get("health", "unknown")
            found_jobs.add(job)
            print(f"Prometheus target: {job:24s} {health.upper():8s} {target.get('scrapeUrl', '')}")
            if job in EXPECTED_JOBS and health != "up":
                failed = True
        missing = EXPECTED_JOBS - found_jobs
        if missing:
            print(f"Prometheus missing jobs: {sorted(missing)}")
            failed = True
        if not targets:
            print("Prometheus: no active targets were returned")
            failed = True
    except (URLError, HTTPError, TimeoutError, ValueError, RuntimeError) as exc:
        print(f"Prometheus: DOWN | {exc}")
        failed = True

    try:
        services = get_json(f"{JAEGER}/api/services")
        names = services.get("data", [])
        print(f"Jaeger: UP | discovered services: {names if names else 'none yet — generate an application request to create traces'}")
    except (URLError, HTTPError, TimeoutError, ValueError, RuntimeError) as exc:
        print(f"Jaeger: DOWN | {exc}")
        failed = True

    print("\nOVERALL:", "CHECK FAILED" if failed else "CORE OBSERVABILITY ENDPOINTS REACHABLE")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
