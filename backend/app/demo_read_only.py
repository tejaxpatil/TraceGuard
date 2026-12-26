"""Read-only protection for the public TraceGuard recruiter demo."""

from __future__ import annotations

import os

from starlette.responses import JSONResponse


class DemoReadOnlyMiddleware:
    SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}

    def __init__(self, app):
        self.app = app
        self.enabled = (
            os.getenv("TRACEGUARD_DEMO_READ_ONLY", "false")
            .strip()
            .lower()
            in {"1", "true", "yes", "on"}
        )

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "http" and self.enabled:
            path = scope.get("path", "")
            method = scope.get("method", "GET").upper()

            if path == "/api" or path.startswith("/api/"):
                if method not in self.SAFE_METHODS:
                    response = JSONResponse(
                        status_code=403,
                        content={
                            "detail": (
                                "This public TraceGuard demo is read-only. "
                                "Write operations are disabled."
                            )
                        },
                        headers={"Cache-Control": "no-store"},
                    )
                    await response(scope, receive, send)
                    return

        await self.app(scope, receive, send)