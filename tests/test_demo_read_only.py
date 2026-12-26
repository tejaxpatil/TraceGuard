from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.demo_read_only import DemoReadOnlyMiddleware


def create_app():
    app = FastAPI()
    app.add_middleware(DemoReadOnlyMiddleware)

    @app.get("/api/v1/data")
    def get_data():
        return {"status": "ok"}

    @app.post("/api/v1/data")
    def create_data():
        return {"created": True}

    @app.put("/api/v1/data")
    def update_data():
        return {"updated": True}

    @app.patch("/api/v1/data")
    def patch_data():
        return {"updated": True}

    @app.delete("/api/v1/data")
    def delete_data():
        return {"deleted": True}

    return app


def test_read_only_mode_allows_get(monkeypatch):
    monkeypatch.setenv("TRACEGUARD_DEMO_READ_ONLY", "true")
    client = TestClient(create_app())

    response = client.get("/api/v1/data")

    assert response.status_code == 200


def test_read_only_mode_blocks_write_methods(monkeypatch):
    monkeypatch.setenv("TRACEGUARD_DEMO_READ_ONLY", "true")
    client = TestClient(create_app())

    for method in ("POST", "PUT", "PATCH", "DELETE"):
        response = client.request(method, "/api/v1/data")
        assert response.status_code == 403
        assert response.json()["detail"].startswith("This public TraceGuard demo")


def test_read_only_mode_can_be_disabled(monkeypatch):
    monkeypatch.setenv("TRACEGUARD_DEMO_READ_ONLY", "false")
    client = TestClient(create_app())

    response = client.post("/api/v1/data")

    assert response.status_code == 200