import argparse
import random
import time
from datetime import datetime, timezone

import httpx

SERVICES = ["auth-service", "order-service", "payment-service", "database-service"]


def generate_event(service: str, scenario: str) -> dict:
    cpu = random.uniform(8, 55)
    memory = random.uniform(25, 70)
    latency = random.uniform(15, 120)
    error_rate = random.uniform(0, 0.025)
    request_rate = random.uniform(15, 180)
    status = "healthy"

    if scenario == "database_failure":
        if service == "database-service":
            cpu = random.uniform(35, 70)
            memory = random.uniform(80, 95)
            latency = random.uniform(1200, 2500)
            error_rate = random.uniform(0.50, 0.90)
            status = "degraded"
        elif service in ("order-service", "payment-service"):
            latency = random.uniform(700, 1800)
            error_rate = random.uniform(0.20, 0.50)
            status = "degraded"

    elif scenario == "database_saturation":
        if service == "database-service":
            cpu = random.uniform(88, 99)
            memory = random.uniform(88, 98)
            latency = random.uniform(700, 1800)
            error_rate = random.uniform(0.18, 0.45)
            status = "degraded"
        elif service in ("order-service", "payment-service"):
            latency = random.uniform(350, 900)
            error_rate = random.uniform(0.08, 0.25)
            status = "degraded"

    elif scenario == "payment_latency" and service == "payment-service":
        latency = random.uniform(900, 2200)
        error_rate = random.uniform(0.10, 0.35)
        status = "degraded"

    elif scenario == "auth_cpu_spike" and service == "auth-service":
        cpu = random.uniform(90, 100)
        latency = random.uniform(400, 1200)
        status = "degraded"

    elif scenario == "network_degradation":
        latency = random.uniform(500, 1500)
        error_rate = random.uniform(0.05, 0.20)
        status = "degraded"

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "service_name": service,
        "host": f"{service}-local",
        "cpu_percent": round(cpu, 2),
        "memory_percent": round(memory, 2),
        "latency_ms": round(latency, 2),
        "error_rate": round(error_rate, 4),
        "request_rate": round(request_rate, 2),
        "status": status,
    }


def main():
    parser = argparse.ArgumentParser(description="TraceGuard synthetic telemetry simulator")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--scenario", choices=[
        "none", "database_saturation", "database_failure", "payment_latency",
        "auth_cpu_spike", "network_degradation"
    ], default="none")
    parser.add_argument("--duration", type=int, default=0,
                        help="Stop after N seconds; 0 means run until Ctrl+C.")
    args = parser.parse_args()

    endpoint = f"{args.url.rstrip('/')}/api/v1/telemetry/batch"
    started = time.monotonic()
    print(f"TraceGuard simulator -> {endpoint}")
    print(f"Scenario: {args.scenario} | interval: {args.interval}s | Ctrl+C to stop")

    with httpx.Client(timeout=5.0) as client:
        try:
            while True:
                batch = {"events": [generate_event(service, args.scenario) for service in SERVICES]}
                response = client.post(endpoint, json=batch)
                response.raise_for_status()
                result = response.json()
                print(f"Accepted {result['accepted']} events | stored: {result['total_stored']}")
                if args.duration and time.monotonic() - started >= args.duration:
                    break
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\nSimulator stopped.")
        except httpx.HTTPError as exc:
            raise SystemExit(f"Could not send telemetry. Is the API running? Details: {exc}") from exc


if __name__ == "__main__":
    main()
