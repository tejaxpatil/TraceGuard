from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Depends
from fastapi.testclient import TestClient
from starlette.requests import Request

from backend.app.snapshot_shadow_security import (
    SnapshotShadowSecurityMiddleware,
    get_snapshot_security_config,
    require_snapshot_api_access,
    validate_security_configuration,
)


class DummyRequest:
    def __init__(self, headers=None, method="POST"):
        self.headers = headers or {}
        self.method = method


def test_development_without_key_allows_local_api(monkeypatch):
    monkeypatch.setenv("TRACEGUARD_ENV", "development")
    monkeypatch.delenv("TRACEGUARD_SHADOW_API_KEY", raising=False)
    assert require_snapshot_api_access(DummyRequest()) is None


def test_configured_key_requires_matching_header(monkeypatch):
    key = "a" * 40
    monkeypatch.setenv("TRACEGUARD_ENV", "development")
    monkeypatch.setenv("TRACEGUARD_SHADOW_API_KEY", key)
    with pytest.raises(Exception) as exc:
        require_snapshot_api_access(DummyRequest())
    assert getattr(exc.value, "status_code", None) == 401
    assert require_snapshot_api_access(DummyRequest({"x-traceguard-shadow-key": key})) is None


def test_wrong_key_rejected(monkeypatch):
    monkeypatch.setenv("TRACEGUARD_SHADOW_API_KEY", "a" * 40)
    with pytest.raises(Exception) as exc:
        require_snapshot_api_access(DummyRequest({"x-traceguard-shadow-key": "b" * 40}))
    assert getattr(exc.value, "status_code", None) == 401


def test_production_requires_key(monkeypatch):
    monkeypatch.setenv("TRACEGUARD_ENV", "production")
    monkeypatch.delenv("TRACEGUARD_SHADOW_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="required"):
        validate_security_configuration()


def test_production_accepts_strong_key(monkeypatch):
    monkeypatch.setenv("TRACEGUARD_ENV", "production")
    monkeypatch.setenv("TRACEGUARD_SHADOW_API_KEY", "z" * 48)
    validate_security_configuration()


def test_short_key_rejected(monkeypatch):
    monkeypatch.setenv("TRACEGUARD_SHADOW_API_KEY", "short")
    with pytest.raises(RuntimeError, match="32 characters"):
        get_snapshot_security_config()


def test_invalid_rate_limit_rejected(monkeypatch):
    monkeypatch.setenv("TRACEGUARD_SHADOW_RATE_LIMIT_PER_MINUTE", "0")
    with pytest.raises(RuntimeError, match="between"):
        get_snapshot_security_config()


def test_config_defaults_are_bounded(monkeypatch):
    monkeypatch.delenv("TRACEGUARD_SHADOW_MAX_REQUEST_BYTES", raising=False)
    monkeypatch.delenv("TRACEGUARD_SHADOW_RATE_LIMIT_PER_MINUTE", raising=False)
    config = get_snapshot_security_config()
    assert config.max_request_bytes == 65_536
    assert config.rate_limit_per_minute == 120


def make_test_app(monkeypatch, *, max_bytes="65536", rate="120"):
    monkeypatch.setenv("TRACEGUARD_ENV", "development")
    monkeypatch.delenv("TRACEGUARD_SHADOW_API_KEY", raising=False)
    monkeypatch.setenv("TRACEGUARD_SHADOW_MAX_REQUEST_BYTES", max_bytes)
    monkeypatch.setenv("TRACEGUARD_SHADOW_RATE_LIMIT_PER_MINUTE", rate)
    app = FastAPI()
    app.add_middleware(SnapshotShadowSecurityMiddleware)

    @app.post("/api/v1/shadow/snapshots")
    async def snapshot(payload: dict):
        return {"ok": True, "received": len(payload)}

    @app.get("/api/v1/shadow/snapshots/status")
    async def status():
        return {"ok": True}

    @app.get("/health")
    async def health():
        return {"ok": True}

    return app


def test_middleware_adds_security_headers(monkeypatch):
    client = TestClient(make_test_app(monkeypatch))
    response = client.get("/api/v1/shadow/snapshots/status")
    assert response.status_code == 200
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["cache-control"] == "no-store"


def test_non_snapshot_routes_are_not_rate_limited_by_shadow_guard(monkeypatch):
    client = TestClient(make_test_app(monkeypatch, rate="1"))
    assert client.get("/health").status_code == 200
    assert client.get("/health").status_code == 200


def test_snapshot_rate_limit_returns_429(monkeypatch):
    client = TestClient(make_test_app(monkeypatch, rate="1"))
    assert client.get("/api/v1/shadow/snapshots/status").status_code == 200
    response = client.get("/api/v1/shadow/snapshots/status")
    assert response.status_code == 429
    assert "retry-after" in response.headers


def test_declared_oversize_request_returns_413(monkeypatch):
    client = TestClient(make_test_app(monkeypatch, max_bytes="1024"))
    response = client.post(
        "/api/v1/shadow/snapshots",
        content=b" " * 1100,
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 413


def test_oversize_body_payload_returns_413(monkeypatch):
    client = TestClient(make_test_app(monkeypatch, max_bytes="1024"))
    response = client.post("/api/v1/shadow/snapshots", json={"value": "x" * 1100})
    assert response.status_code == 413


def test_snapshot_rate_limit_does_not_increment_for_health(monkeypatch):
    client = TestClient(make_test_app(monkeypatch, rate="2"))
    assert client.get("/health").status_code == 200
    assert client.get("/api/v1/shadow/snapshots/status").status_code == 200
    assert client.get("/health").status_code == 200
    assert client.get("/api/v1/shadow/snapshots/status").status_code == 200


def test_validation_is_idempotent_and_safe_for_status(monkeypatch):
    monkeypatch.setenv("TRACEGUARD_ENV", "development")
    monkeypatch.delenv("TRACEGUARD_SHADOW_API_KEY", raising=False)
    validate_security_configuration()


def test_snapshot_router_applies_auth_dependency(monkeypatch):
    monkeypatch.setenv("TRACEGUARD_ENV", "development")
    monkeypatch.delenv("TRACEGUARD_SHADOW_API_KEY", raising=False)
    from backend.app.snapshot_shadow_routes import router
    assert any(
        getattr(dependency, "dependency", None) is require_snapshot_api_access
        for dependency in router.dependencies
    )


def test_streamed_body_without_content_length_is_capped(monkeypatch):
    import asyncio

    monkeypatch.setenv("TRACEGUARD_ENV", "development")
    monkeypatch.delenv("TRACEGUARD_SHADOW_API_KEY", raising=False)
    monkeypatch.setenv("TRACEGUARD_SHADOW_MAX_REQUEST_BYTES", "1024")
    middleware = SnapshotShadowSecurityMiddleware(lambda scope, receive, send: None)
    scope = {
        "type": "http", "method": "POST",
        "path": "/api/v1/shadow/snapshots",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 12345),
    }
    chunks = [
        {"type": "http.request", "body": b"x" * 700, "more_body": True},
        {"type": "http.request", "body": b"y" * 500, "more_body": False},
    ]
    sent = []

    async def receive():
        return chunks.pop(0)

    async def send(message):
        sent.append(message)

    asyncio.run(middleware(scope, receive, send))
    start = next(item for item in sent if item["type"] == "http.response.start")
    assert start["status"] == 413


def test_read_only_demo_allows_snapshot_get_without_api_key(monkeypatch):
    monkeypatch.setenv("TRACEGUARD_ENV", "production")
    monkeypatch.setenv("TRACEGUARD_DEMO_READ_ONLY", "true")
    monkeypatch.delenv("TRACEGUARD_SHADOW_API_KEY", raising=False)

    request = DummyRequest()
    request.method = "GET"

    assert require_snapshot_api_access(request) is None
