"""API smoke, validation, ingestion, and query tests."""


def telemetry_payload(
    *,
    service_name="auth-service",
    cpu_percent=25,
    memory_percent=40,
    latency_ms=50,
    error_rate=0.01,
    request_rate=100,
    status="healthy",
):
    return {
        "service_name": service_name,
        "cpu_percent": cpu_percent,
        "memory_percent": memory_percent,
        "latency_ms": latency_ms,
        "error_rate": error_rate,
        "request_rate": request_rate,
        "status": status,
    }


def test_health_reports_database_connected(client):
    response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["database"] == "connected"
    assert payload["storage"]["telemetry_records"] == 0
    assert payload["storage"]["intelligence_records"] == 0


def test_ingest_telemetry_runs_real_intelligence_engine(client):
    """Exercise the real model pipeline with one event in the isolated test DB."""
    response = client.post(
        "/api/v1/telemetry",
        json=telemetry_payload(),
    )

    assert response.status_code == 202
    payload = response.json()
    assert payload["accepted"] == 1
    assert payload["analyzed"] == 1
    assert payload["total_stored"] == 1

    intelligence = payload["intelligence"]
    assert intelligence["service_name"] == "auth-service"
    assert isinstance(intelligence["is_anomaly"], bool)
    assert isinstance(intelligence["anomaly_score"], (int, float))
    assert 0 <= intelligence["classification_confidence"] <= 1
    assert intelligence["predicted_scenario"] in {
        "normal",
        "database_saturation",
        "database_failure",
        "payment_latency",
        "auth_cpu_spike",
        "network_degradation",
    }


def test_invalid_telemetry_is_rejected_without_storage(client):
    invalid_event = telemetry_payload(cpu_percent=125)

    response = client.post("/api/v1/telemetry", json=invalid_event)

    assert response.status_code == 422
    stats = client.get("/api/v1/telemetry/stats").json()
    assert stats["total_stored"] == 0


def test_unknown_telemetry_fields_are_rejected(client):
    event = telemetry_payload()
    event["unexpected_field"] = "not-allowed"

    response = client.post("/api/v1/telemetry", json=event)

    assert response.status_code == 422
    assert client.get("/api/v1/telemetry/stats").json()["total_stored"] == 0


def test_batch_ingestion_stores_all_events(client, stub_analysis):
    stub_analysis()
    batch = {
        "events": [
            telemetry_payload(service_name="auth-service"),
            telemetry_payload(service_name="payment-service", cpu_percent=35),
        ]
    }

    response = client.post("/api/v1/telemetry/batch", json=batch)

    assert response.status_code == 202
    payload = response.json()
    assert payload["accepted"] == 2
    assert payload["analyzed"] == 2
    assert payload["intelligence_results_stored"] == 2
    assert payload["alerts_triggered"] == 0
    assert client.get("/api/v1/telemetry/stats").json()["total_stored"] == 2


def test_telemetry_filters_by_service_and_status(client, stub_analysis):
    stub_analysis(is_anomaly=False, scenario="normal")
    client.post(
        "/api/v1/telemetry",
        json=telemetry_payload(service_name="auth-service", status="healthy"),
    )
    client.post(
        "/api/v1/telemetry",
        json=telemetry_payload(service_name="payment-service", status="degraded"),
    )

    by_service = client.get("/api/v1/telemetry?service_name=auth-service").json()
    by_status = client.get("/api/v1/telemetry?status=degraded").json()

    assert by_service["total"] == 1
    assert by_service["events"][0]["service_name"] == "auth-service"
    assert by_status["total"] == 1
    assert by_status["events"][0]["status"] == "degraded"
