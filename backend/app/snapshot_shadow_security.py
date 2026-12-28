"""Task 82 security controls for the cross-service shadow API.

The controls are intentionally scoped to /api/v1/shadow/snapshots so the
existing telemetry ingestion, production inference, and alerting paths remain
unchanged. Development remains convenient by default; production fails closed.
"""
from __future__ import annotations

import hmac
import json
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque

from fastapi import HTTPException, Request

SNAPSHOT_PREFIX = "/api/v1/shadow/snapshots"
API_KEY_HEADER = "x-traceguard-shadow-key"


@dataclass(frozen=True)
class SnapshotSecurityConfig:
    environment: str
    api_key: str | None
    max_request_bytes: int
    rate_limit_per_minute: int

    @property
    def authentication_required(self) -> bool:
        return self.environment in {"production", "prod", "staging"} or bool(self.api_key)


def _bounded_int(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer") from exc
    if not minimum <= value <= maximum:
        raise RuntimeError(f"{name} must be between {minimum} and {maximum}")
    return value


def get_snapshot_security_config() -> SnapshotSecurityConfig:
    environment = os.getenv("TRACEGUARD_ENV", "development").strip().lower() or "development"
    raw_key = os.getenv("TRACEGUARD_SHADOW_API_KEY", "")
    api_key = raw_key.strip() or None
    if api_key is not None and len(api_key) < 32:
        raise RuntimeError("TRACEGUARD_SHADOW_API_KEY must contain at least 32 characters")
    return SnapshotSecurityConfig(
        environment=environment,
        api_key=api_key,
        max_request_bytes=_bounded_int(
            "TRACEGUARD_SHADOW_MAX_REQUEST_BYTES", 65_536, 1_024, 1_048_576
        ),
        rate_limit_per_minute=_bounded_int(
            "TRACEGUARD_SHADOW_RATE_LIMIT_PER_MINUTE", 120, 1, 10_000
        ),
    )


def validate_security_configuration() -> None:
    """Fail closed when deployed in production/staging without a strong key."""
    config = get_snapshot_security_config()
    if config.environment in {"production", "prod", "staging"} and not config.api_key:
        raise RuntimeError(
            "TRACEGUARD_SHADOW_API_KEY is required when TRACEGUARD_ENV is production/staging"
        )


def snapshot_security_status() -> dict[str, Any]:
    """Safe, non-secret operational security metadata for the status endpoint."""
    config = get_snapshot_security_config()
    return {
        "environment": config.environment,
        "authentication_required": config.authentication_required,
        "api_key_configured": config.api_key is not None,
        "api_key_value_exposed": False,
        "max_request_bytes": config.max_request_bytes,
        "rate_limit_per_minute_per_client": config.rate_limit_per_minute,
        "security_headers_enabled": True,
        "production_shadow_decisions_enabled": False,
    }


def require_snapshot_api_access(request: Request) -> None:
    """Protect snapshot API access while allowing read-only demo browsing."""

    demo_read_only = (
        os.getenv("TRACEGUARD_DEMO_READ_ONLY", "false")
        .strip()
        .lower()
        in {"1", "true", "yes", "on"}
    )

    # The public demo permits GET/HEAD/OPTIONS without exposing its API key.
    # All write operations are independently blocked by DemoReadOnlyMiddleware.
    method = getattr(request, "method", "POST").upper()

    if demo_read_only and method in {"GET", "HEAD", "OPTIONS"}:
        return

    config = get_snapshot_security_config()

    if not config.authentication_required:
        return

    if not config.api_key:
        raise HTTPException(
            status_code=503,
            detail="Shadow API authentication is not configured.",
        )

    supplied = request.headers.get(API_KEY_HEADER, "")

    if not supplied or not hmac.compare_digest(supplied, config.api_key):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing shadow API key.",
        )


class SnapshotShadowSecurityMiddleware:
    """Apply request-size/rate limits and security headers to shadow snapshot API.

    The body is buffered only up to the configured hard limit (default 64 KiB),
    then replayed to FastAPI. Non-snapshot endpoints are passed through untouched.
    """

    SECURITY_HEADERS = (
        (b"x-content-type-options", b"nosniff"),
        (b"x-frame-options", b"DENY"),
        (b"referrer-policy", b"no-referrer"),
        (b"cache-control", b"no-store"),
    )

    def __init__(self, app):
        self.app = app
        config = get_snapshot_security_config()
        self.max_request_bytes = config.max_request_bytes
        self.rate_limit_per_minute = config.rate_limit_per_minute
        self._lock = threading.Lock()
        self._requests: dict[str, Deque[float]] = {}
        self._max_clients = 4096

    async def _json_response(self, send, status: int, detail: str, extra_headers=()) -> None:
        body = json.dumps({"detail": detail}, separators=(",", ":")).encode("utf-8")
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
            *extra_headers,
        ]
        headers.extend(self.SECURITY_HEADERS)
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body, "more_body": False})

    def _allow_request(self, client_key: str, now: float) -> tuple[bool, int]:
        cutoff = now - 60.0
        with self._lock:
            bucket = self._requests.get(client_key)
            if bucket is None:
                if len(self._requests) >= self._max_clients:
                    stale = [key for key, values in self._requests.items() if not values or values[-1] <= cutoff]
                    for key in stale[: max(1, len(stale))]:
                        self._requests.pop(key, None)
                if len(self._requests) >= self._max_clients:
                    return False, 60
                bucket = deque()
                self._requests[client_key] = bucket
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.rate_limit_per_minute:
                retry_after = max(1, int(60 - (now - bucket[0])))
                return False, retry_after
            bucket.append(now)
            return True, self.rate_limit_per_minute - len(bucket)

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        if not (path == SNAPSHOT_PREFIX or path.startswith(SNAPSHOT_PREFIX + "/")):
            await self.app(scope, receive, send)
            return

        async def secure_send(message):
            if message.get("type") == "http.response.start":
                existing = {key.lower() for key, _ in message.get("headers", [])}
                headers = list(message.get("headers", []))
                for key, value in self.SECURITY_HEADERS:
                    if key not in existing:
                        headers.append((key, value))
                message = {**message, "headers": headers}
            await send(message)

        client = scope.get("client")
        client_key = str(client[0]) if isinstance(client, (tuple, list)) and client else "unknown"
        allowed, remaining = self._allow_request(client_key, time.monotonic())
        if not allowed:
            await self._json_response(
                secure_send,
                429,
                "Snapshot API rate limit exceeded.",
                ((b"retry-after", str(remaining).encode("ascii")),),
            )
            return

        if scope.get("method", "GET").upper() in {"POST", "PUT", "PATCH"}:
            headers = {key.lower(): value for key, value in scope.get("headers", [])}
            raw_length = headers.get(b"content-length")
            if raw_length:
                try:
                    content_length = int(raw_length)
                except ValueError:
                    await self._json_response(secure_send, 400, "Invalid Content-Length header.")
                    return
                if content_length < 0 or content_length > self.max_request_bytes:
                    await self._json_response(secure_send, 413, "Snapshot request body exceeds the configured size limit.")
                    return

            chunks: list[bytes] = []
            total = 0
            while True:
                message = await receive()
                if message.get("type") == "http.disconnect":
                    return
                if message.get("type") != "http.request":
                    continue
                chunk = message.get("body", b"")
                total += len(chunk)
                if total > self.max_request_bytes:
                    await self._json_response(secure_send, 413, "Snapshot request body exceeds the configured size limit.")
                    return
                if chunk:
                    chunks.append(chunk)
                if not message.get("more_body", False):
                    break

            buffered_body = b"".join(chunks)
            sent = False

            async def replay_receive():
                nonlocal sent
                if sent:
                    return {"type": "http.disconnect"}
                sent = True
                return {"type": "http.request", "body": buffered_body, "more_body": False}

            await self.app(scope, replay_receive, secure_send)
            return

        await self.app(scope, receive, secure_send)
