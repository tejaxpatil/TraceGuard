from __future__ import annotations

import pandas as pd

from ml_engine.evaluation.evaluate_task69_resilient_snapshots import _rejection_summary


def test_rejection_summary_accepts_mixed_iso8601_timestamp_formats():
    rows = []
    # Accepted snapshot: all timestamps represent the same instant despite
    # different ISO-8601 spellings.
    for service, timestamp in zip(
        ("auth-service", "order-service", "payment-service"),
        (
            "2026-01-06T00:00:00.000000Z",
            "2026-01-06T00:00:00Z",
            "2026-01-06 00:00:00+00:00",
        ),
    ):
        rows.append({"run_id": "run-a", "step_index": 0, "service_name": service, "timestamp": timestamp})

    # Rejected snapshot: valid mixed formats, but span exceeds the policy.
    for service, timestamp in zip(
        ("auth-service", "order-service", "payment-service"),
        (
            "2026-01-06T00:00:00.000000Z",
            "2026-01-06T00:00:00Z",
            "2026-01-06 00:00:03+00:00",
        ),
    ):
        rows.append({"run_id": "run-b", "step_index": 0, "service_name": service, "timestamp": timestamp})

    result = _rejection_summary(pd.DataFrame(rows), "mixed_iso_formats")

    assert result["snapshots_total"] == 2
    assert result["snapshots_accepted"] == 1
    assert result["snapshots_rejected"] == 1
    assert result["rejection_reasons"] == {
        "accepted": 1,
        "timestamp_skew_exceeded": 1,
    }
