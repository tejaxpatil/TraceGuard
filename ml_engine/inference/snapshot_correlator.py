"""Task 71: explicit snapshot-correlation contract for cross-service telemetry.

This module is deliberately independent of FastAPI and production inference.
It validates a group of service telemetry records that share an explicit
snapshot_id, rejects ambiguous/unsafe groups, and never fabricates missing rows.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

EXPECTED_SERVICES: tuple[str, ...] = (
    "auth-service",
    "order-service",
    "payment-service",
    "database-service",
)
DEFAULT_MIN_SERVICES = 3
DEFAULT_MAX_TIMESTAMP_SKEW_SECONDS = 1.25


@dataclass(frozen=True)
class SnapshotAssembly:
    accepted: bool
    status: str
    reason: str | None
    snapshot_id: str | None
    service_count: int
    missing_services: tuple[str, ...]
    timestamp_span_seconds: float | None
    records: tuple[dict[str, Any], ...]

    def to_dict(self, include_records: bool = False) -> dict[str, Any]:
        result = asdict(self)
        result["missing_services"] = list(self.missing_services)
        if not include_records:
            result.pop("records", None)
        else:
            result["records"] = [dict(row) for row in self.records]
        return result


def _parse_timestamp(value: Any) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        raw = value.strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        parsed = datetime.fromisoformat(raw)
    else:
        raise ValueError("timestamp_missing_or_invalid")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("timestamp_must_include_timezone")
    return parsed.astimezone(timezone.utc)


def _rejected(
    reason: str,
    *,
    snapshot_id: str | None = None,
    service_count: int = 0,
    missing_services: Iterable[str] = EXPECTED_SERVICES,
    span: float | None = None,
) -> SnapshotAssembly:
    return SnapshotAssembly(
        accepted=False,
        status="rejected",
        reason=reason,
        snapshot_id=snapshot_id,
        service_count=service_count,
        missing_services=tuple(sorted(missing_services)),
        timestamp_span_seconds=span,
        records=(),
    )


def assemble_snapshot(
    events: Iterable[Mapping[str, Any]],
    *,
    min_services: int = DEFAULT_MIN_SERVICES,
    max_timestamp_skew_seconds: float = DEFAULT_MAX_TIMESTAMP_SKEW_SECONDS,
    expected_services: Iterable[str] = EXPECTED_SERVICES,
) -> SnapshotAssembly:
    """Validate one explicitly correlated cross-service snapshot.

    The caller must supply `snapshot_id` on every event. The correlator does
    not infer correlation from timestamps alone: nearby timestamps cannot
    prove that events belong to the same logical snapshot.
    """
    rows = [dict(event) for event in events]
    expected = tuple(expected_services)

    if not rows:
        return _rejected("empty_snapshot")
    if not 1 <= min_services <= len(expected):
        raise ValueError("min_services must be between 1 and expected service count")
    if max_timestamp_skew_seconds < 0:
        raise ValueError("max_timestamp_skew_seconds must be non-negative")

    raw_ids = [row.get("snapshot_id") for row in rows]
    if any(value is None or not str(value).strip() for value in raw_ids):
        return _rejected("snapshot_id_missing")
    ids = {str(value).strip() for value in raw_ids}
    if len(ids) != 1:
        return _rejected("mixed_snapshot_ids")
    snapshot_id = next(iter(ids))

    services = [str(row.get("service_name", "")).strip() for row in rows]
    if any(not service for service in services):
        return _rejected("service_name_missing", snapshot_id=snapshot_id)
    unknown = sorted(set(services) - set(expected))
    if unknown:
        return _rejected("unknown_service", snapshot_id=snapshot_id)
    if len(set(services)) != len(services):
        return _rejected(
            "duplicate_service_event",
            snapshot_id=snapshot_id,
            service_count=len(set(services)),
            missing_services=set(expected) - set(services),
        )

    try:
        timestamps = [_parse_timestamp(row.get("timestamp")) for row in rows]
    except (TypeError, ValueError, OverflowError) as exc:
        reason = str(exc) if str(exc) else "timestamp_invalid"
        return _rejected(reason, snapshot_id=snapshot_id, service_count=len(set(services)),
                         missing_services=set(expected) - set(services))

    span = (max(timestamps) - min(timestamps)).total_seconds()
    service_set = set(services)
    missing = set(expected) - service_set
    if span > max_timestamp_skew_seconds:
        return _rejected(
            "timestamp_skew_exceeded",
            snapshot_id=snapshot_id,
            service_count=len(service_set),
            missing_services=missing,
            span=span,
        )
    if len(service_set) < min_services:
        return _rejected(
            "insufficient_services",
            snapshot_id=snapshot_id,
            service_count=len(service_set),
            missing_services=missing,
            span=span,
        )

    # Stable ordering simplifies downstream frame construction and audit logs.
    order = {service: index for index, service in enumerate(expected)}
    ordered_rows = tuple(
        row for _, row in sorted(zip(services, rows), key=lambda pair: order[pair[0]])
    )
    return SnapshotAssembly(
        accepted=True,
        status="ready",
        reason=None,
        snapshot_id=snapshot_id,
        service_count=len(service_set),
        missing_services=tuple(sorted(missing)),
        timestamp_span_seconds=float(span),
        records=ordered_rows,
    )
