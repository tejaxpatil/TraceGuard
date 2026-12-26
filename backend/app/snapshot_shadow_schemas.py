"""Strict input schemas for the bounded cross-service shadow endpoint.

These models are intentionally narrower than the general telemetry ingestion
schema: a correlated snapshot must contain 3-4 known services, explicit
 timezone-aware timestamps, finite metric values, and no unknown fields.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import ConfigDict, Field, field_validator, model_validator

from backend.app.schemas import TelemetryEvent

ServiceName = Literal[
    "auth-service",
    "order-service",
    "payment-service",
    "database-service",
]


class CrossServiceSnapshotEvent(TelemetryEvent):
    """A strictly validated event used only by cross-service snapshots."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    timestamp: datetime
    service_name: ServiceName
    host: str = Field(min_length=1, max_length=120)
    cpu_percent: float = Field(ge=0, le=100, allow_inf_nan=False)
    memory_percent: float = Field(ge=0, le=100, allow_inf_nan=False)
    latency_ms: float = Field(ge=0, le=600_000, allow_inf_nan=False)
    error_rate: float = Field(ge=0, le=1, allow_inf_nan=False)
    request_rate: float = Field(ge=0, le=10_000_000, allow_inf_nan=False)

    @field_validator("timestamp")
    @classmethod
    def timestamp_must_be_timezone_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timestamp must include a timezone or UTC offset")
        return value

    @field_validator("host")
    @classmethod
    def host_must_not_be_blank(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("host must not be blank")
        return normalized


from pydantic import BaseModel


class SnapshotShadowRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    snapshot_id: str = Field(
        min_length=1,
        max_length=120,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,119}$",
    )
    events: list[CrossServiceSnapshotEvent] = Field(min_length=3, max_length=4)

    @field_validator("snapshot_id", mode="before")
    @classmethod
    def normalize_snapshot_id(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @model_validator(mode="after")
    def require_unique_services(self) -> "SnapshotShadowRequest":
        names = [event.service_name for event in self.events]
        if len(set(names)) != len(names):
            raise ValueError("snapshot events must contain each service at most once")
        return self
