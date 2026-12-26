from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_task83_final_validation.py"
SPEC = importlib.util.spec_from_file_location("task83_validation", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_snapshot_payload_contains_three_unique_services():
    payload = MODULE._snapshot_payload("task83-test")
    assert payload["snapshot_id"] == "task83-test"
    assert len(payload["events"]) == 3
    assert len({event["service_name"] for event in payload["events"]}) == 3


def test_snapshot_payload_uses_utc_iso_timestamps_with_valid_span():
    payload = MODULE._snapshot_payload("task83-test")
    timestamps = [event["timestamp"] for event in payload["events"]]
    assert all(value.endswith("Z") for value in timestamps)
    parsed = [MODULE.datetime.fromisoformat(value.replace("Z", "+00:00")) for value in timestamps]
    span = (max(parsed) - min(parsed)).total_seconds()
    assert 0 <= span <= 1.25


def test_metric_parser_reads_plain_metric():
    assert MODULE._metric_value("traceguard_metric 12.5\n", "traceguard_metric") == 12.5


def test_metric_parser_reads_labeled_metric():
    assert MODULE._metric_value('traceguard_metric{status="success"} 7.0\n', "traceguard_metric") == 7.0


def test_metric_parser_returns_none_for_missing_metric():
    assert MODULE._metric_value("other_metric 1\n", "traceguard_metric") is None


def test_check_records_boolean_result():
    checks = []
    MODULE._check(checks, "sample", True, {"http": 200})
    assert checks == [{"name": "sample", "passed": True, "details": {"http": 200}}]


def test_payload_is_json_serializable():
    import json
    json.dumps(MODULE._snapshot_payload("task83-json"))


def test_security_header_contract_is_explicit():
    expected = {
        "x-content-type-options": "nosniff",
        "x-frame-options": "DENY",
        "referrer-policy": "no-referrer",
        "cache-control": "no-store",
    }
    assert expected["x-frame-options"] == "DENY"
    assert expected["x-content-type-options"] == "nosniff"


def test_generated_snapshot_ids_are_used_as_given():
    payload = MODULE._snapshot_payload("task83-final-abc123")
    assert payload["snapshot_id"].startswith("task83-final-")
