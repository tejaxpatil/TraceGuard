"""Alert rules, incident correlation, evidence, and notification tests."""


def make_event(*, cpu_percent=92.5, service_name="auth-service"):
    return {
        "service_name": service_name,
        "host": "traceguard-test",
        "cpu_percent": cpu_percent,
        "memory_percent": 70.0,
        "latency_ms": 250.0,
        "error_rate": 0.08,
        "request_rate": 40.0,
        "status": "degraded",
    }


def create_cpu_rule(client, *, cooldown_seconds=0, threshold=80.0):
    response = client.post(
        "/api/v1/alerts/rules",
        json={
            "name": "Test auth CPU rule",
            "metric": "cpu_percent",
            "operator": ">",
            "threshold": threshold,
            "service_name": "auth-service",
            "cooldown_seconds": cooldown_seconds,
        },
    )
    assert response.status_code == 201
    return response.json()["rule"]


def trigger_event(client, *, cpu_percent=92.5):
    return client.post(
        "/api/v1/telemetry",
        json=make_event(cpu_percent=cpu_percent),
    )


def test_alert_rule_create_and_validation(client):
    created = create_cpu_rule(client, cooldown_seconds=30)
    assert created["enabled"] is True
    assert created["threshold"] == 80.0
    assert created["cooldown_seconds"] == 30

    invalid = client.post(
        "/api/v1/alerts/rules",
        json={
            "name": "Bad rule",
            "metric": "not_a_metric",
            "operator": ">",
            "threshold": 80,
        },
    )
    assert invalid.status_code == 422


def test_alert_creates_incident_evidence_and_notification(client, stub_analysis):
    stub_analysis()
    rule = create_cpu_rule(client)

    response = trigger_event(client)
    assert response.status_code == 202
    result = response.json()
    assert result["alerts_triggered"] == 1
    assert result["alerts"][0]["rule_id"] == rule["id"]
    incident_id = result["alerts"][0]["incident_id"]

    detail_response = client.get(f"/api/v1/alerts/incidents/{incident_id}")
    assert detail_response.status_code == 200
    detail = detail_response.json()
    assert detail["incident"]["status"] == "open"
    assert detail["incident"]["event_count"] == 1
    assert detail["total_events"] == 1
    assert detail["evidence_available_count"] == 1

    evidence = detail["events"][0]["evidence"]
    assert evidence["telemetry"]["cpu_percent"] == 92.5
    assert evidence["intelligence"]["predicted_scenario"] == "auth_cpu_spike"
    assert evidence["intelligence"]["classification_confidence"] == 0.88

    unread = client.get("/api/v1/notifications/unread-count").json()
    assert unread["unread_count"] == 1

    notifications = client.get("/api/v1/notifications").json()
    assert notifications["total"] == 1
    notification = notifications["notifications"][0]
    assert notification["incident_id"] == incident_id
    assert notification["event_id"] == result["alerts"][0]["id"]


def test_cooldown_suppresses_repeated_alerts(client, stub_analysis):
    stub_analysis()
    create_cpu_rule(client, cooldown_seconds=3600)

    first = trigger_event(client).json()
    second = trigger_event(client).json()

    assert first["alerts_triggered"] == 1
    assert second["alerts_triggered"] == 0
    assert client.get("/api/v1/alerts/events").json()["total"] == 1
    assert client.get("/api/v1/alerts/incidents").json()["total"] == 1


def test_repeated_events_correlate_and_escalate_severity(client, stub_analysis):
    stub_analysis()
    create_cpu_rule(client, cooldown_seconds=0)

    for cpu in (90.0, 91.0, 92.0):
        result = trigger_event(client, cpu_percent=cpu).json()
        assert result["alerts_triggered"] == 1

    incidents = client.get("/api/v1/alerts/incidents").json()
    assert incidents["total"] == 1
    incident = incidents["incidents"][0]
    assert incident["event_count"] == 3
    assert incident["severity"] == "high"

    detail = client.get(f"/api/v1/alerts/incidents/{incident['id']}").json()
    assert detail["total_events"] == 3
    assert detail["evidence_available_count"] == 3


def test_disabled_rule_does_not_trigger_then_can_be_enabled(client, stub_analysis):
    stub_analysis()
    rule = create_cpu_rule(client)

    disabled = client.patch(
        f"/api/v1/alerts/rules/{rule['id']}/enabled",
        json={"enabled": False},
    )
    assert disabled.status_code == 200
    assert disabled.json()["rule"]["enabled"] is False
    assert trigger_event(client).json()["alerts_triggered"] == 0

    enabled = client.patch(
        f"/api/v1/alerts/rules/{rule['id']}/enabled",
        json={"enabled": True},
    )
    assert enabled.status_code == 200
    assert trigger_event(client).json()["alerts_triggered"] == 1


def test_incident_acknowledge_resolve_and_reopen(client, stub_analysis):
    stub_analysis()
    create_cpu_rule(client)
    alert = trigger_event(client).json()["alerts"][0]
    incident_id = alert["incident_id"]
    url = f"/api/v1/alerts/incidents/{incident_id}/status"

    acknowledged = client.patch(url, json={"status": "acknowledged"})
    assert acknowledged.status_code == 200
    assert acknowledged.json()["incident"]["acknowledged_at"] is not None

    resolved = client.patch(url, json={"status": "resolved"})
    assert resolved.status_code == 200
    assert resolved.json()["incident"]["resolved_at"] is not None

    reopened = client.patch(url, json={"status": "open"})
    assert reopened.status_code == 200
    assert reopened.json()["incident"]["status"] == "open"
    assert reopened.json()["incident"]["acknowledged_at"] is None
    assert reopened.json()["incident"]["resolved_at"] is None


def test_notification_mark_read_and_mark_all_read(client, stub_analysis):
    stub_analysis()
    create_cpu_rule(client, cooldown_seconds=0)
    trigger_event(client, cpu_percent=90.0)
    trigger_event(client, cpu_percent=91.0)

    notifications = client.get("/api/v1/notifications").json()["notifications"]
    assert len(notifications) == 2
    assert client.get("/api/v1/notifications/unread-count").json()["unread_count"] == 2

    notification_id = notifications[0]["id"]
    marked = client.patch(f"/api/v1/notifications/{notification_id}/read")
    assert marked.status_code == 200
    assert marked.json()["notification"]["read_at"] is not None
    assert marked.json()["unread_count"] == 1

    marked_all = client.post("/api/v1/notifications/read-all")
    assert marked_all.status_code == 200
    assert marked_all.json()["unread_count"] == 0


def test_delete_rule_preserves_alert_history(client, stub_analysis):
    stub_analysis()
    rule = create_cpu_rule(client)
    trigger_event(client)

    deleted = client.delete(f"/api/v1/alerts/rules/{rule['id']}")
    assert deleted.status_code == 200
    assert client.get("/api/v1/alerts/rules").json()["count"] == 0
    assert client.get("/api/v1/alerts/events").json()["total"] == 1
    assert client.get("/api/v1/alerts/incidents").json()["total"] == 1
