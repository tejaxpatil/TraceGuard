# Phase 1 acceptance criteria

- [ ] API starts locally and `/health` returns `{"status":"ok", ...}`.
- [ ] Swagger UI is available at `/docs`.
- [ ] Simulator sends four service events per interval.
- [ ] Events can be retrieved through `GET /api/v1/telemetry`.
- [ ] Each failure scenario produces visibly different telemetry.
- [ ] API tests pass.
- [ ] Docker image builds and API health check passes.

## Important design boundary

The simulator creates synthetic metrics; it does not yet instrument real applications.
The in-memory store is a development placeholder, not durable production storage.
