"""Consistent response metadata for idempotent snapshot submissions."""
from __future__ import annotations
from typing import Any, Mapping


def attach_persistence_metadata(
    result: Mapping[str, Any], persisted: Mapping[str, Any]
) -> dict[str, Any]:
    """Return a public response with the durable row identity on first insert and replay."""
    response = dict(result)
    response.pop("_request_hash", None)
    response["id"] = int(persisted["id"])
    response["created_at"] = str(persisted["created_at"])
    response["idempotent_replay"] = bool(persisted.get("duplicate", False))
    return response
