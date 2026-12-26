from simulator.run import generate_event, SERVICES


def test_none_scenario_keeps_all_services_healthy():
    for service in SERVICES:
        event = generate_event(service, "none")
        assert event["status"] == "healthy"


def test_auth_cpu_spike_only_degrades_auth_service():
    affected = generate_event("auth-service", "auth_cpu_spike")
    unaffected = generate_event("payment-service", "auth_cpu_spike")
    assert affected["status"] == "degraded"
    assert 90 <= affected["cpu_percent"] <= 100
    assert 400 <= affected["latency_ms"] <= 1200
    assert unaffected["status"] == "healthy"


def test_payment_latency_only_degrades_payment_service():
    affected = generate_event("payment-service", "payment_latency")
    unaffected = generate_event("auth-service", "payment_latency")
    assert affected["status"] == "degraded"
    assert 900 <= affected["latency_ms"] <= 2200
    assert 0.10 <= affected["error_rate"] <= 0.35
    assert unaffected["status"] == "healthy"


def test_network_degradation_affects_all_services():
    for service in SERVICES:
        event = generate_event(service, "network_degradation")
        assert event["status"] == "degraded"
        assert 500 <= event["latency_ms"] <= 1500
        assert 0.05 <= event["error_rate"] <= 0.20


def test_database_failure_affects_database_and_downstream_services():
    database = generate_event("database-service", "database_failure")
    order = generate_event("order-service", "database_failure")
    payment = generate_event("payment-service", "database_failure")
    auth = generate_event("auth-service", "database_failure")
    assert database["status"] == "degraded"
    assert 80 <= database["memory_percent"] <= 95
    assert order["status"] == "degraded"
    assert payment["status"] == "degraded"
    assert auth["status"] == "healthy"


def test_database_saturation_affects_database_and_downstream_services():
    database = generate_event("database-service", "database_saturation")
    order = generate_event("order-service", "database_saturation")
    payment = generate_event("payment-service", "database_saturation")
    auth = generate_event("auth-service", "database_saturation")
    assert database["status"] == "degraded"
    assert 88 <= database["cpu_percent"] <= 99
    assert 88 <= database["memory_percent"] <= 98
    assert order["status"] == "degraded"
    assert payment["status"] == "degraded"
    assert auth["status"] == "healthy"
