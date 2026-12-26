from datetime import datetime, timezone
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class TelemetryEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    service_name: str = Field(min_length=1, max_length=80)
    host: str = Field(default="traceguard-local", max_length=120)
    cpu_percent: float = Field(ge=0, le=100)
    memory_percent: float = Field(ge=0, le=100)
    latency_ms: float = Field(ge=0)
    error_rate: float = Field(ge=0, le=1)
    request_rate: float = Field(ge=0)
    status: Literal["healthy", "degraded", "down"] = "healthy"


class TelemetryBatch(BaseModel):
    events: list[TelemetryEvent] = Field(min_length=1, max_length=500)
