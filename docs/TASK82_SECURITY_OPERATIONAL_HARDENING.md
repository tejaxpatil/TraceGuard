# Task 82 — Snapshot API Security & Operational Hardening

## Scope

This patch hardens only `/api/v1/shadow/snapshots` and its subroutes. It does not
change production telemetry ingestion, production ML inference, alert rules,
Task 60/67/69 model artifacts, or existing SQLite records.

## Controls

- Optional `X-TraceGuard-Shadow-Key` authentication. When a key is configured,
  all snapshot and monitoring routes require a constant-time key comparison.
- `TRACEGUARD_ENV=production` (or `staging`) fails closed unless a 32+ character
  `TRACEGUARD_SHADOW_API_KEY` is configured.
- Default request body limit: 65,536 bytes; configurable from 1 KiB to 1 MiB.
- Default per-client snapshot API rate limit: 120 requests/minute; configurable
  from 1 to 10,000. The in-memory limiter is process-local and is not a
  distributed rate limiter.
- Security response headers on snapshot routes: `X-Content-Type-Options`,
  `X-Frame-Options`, `Referrer-Policy`, and `Cache-Control: no-store`.
- Non-snapshot routes are passed through without the Task 82 limiter/body cap.
- Health and Prometheus scrape endpoints remain reachable for Docker health
  checks and monitoring. Restrict network exposure with firewall/reverse-proxy
  configuration in any deployment beyond local development.

## Apply

Extract the patch at the TraceGuard project root, merging the `backend/`,
`scripts/`, `tests/`, and `docs/` folders.

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_task82_shadow_api_security.py tests/test_task82_security_installer.py -q
.\.venv\Scripts\python.exe .\scripts\apply_task82_security.py
.\.venv\Scripts\python.exe -m py_compile backend/app/main.py backend/app/snapshot_shadow_security.py backend/app/snapshot_shadow_routes.py
```

## Local development

The Compose override defaults to `TRACEGUARD_ENV=development` and no API key.
That keeps the local browser dashboard working as before. The body cap,
rate-limit and security headers still apply.

Rebuild using all current overrides:

```powershell
docker compose -f .\docker-compose.yml -f .\docker-compose.task72.override.yml -f .\docker-compose.task82.override.yml config --quiet
docker compose -f .\docker-compose.yml -f .\docker-compose.task72.override.yml -f .\docker-compose.task82.override.yml up -d --build traceguard-api
```

## Enable authenticated mode

Generate a random key of at least 32 characters and keep it outside source control.
For PowerShell, set it in the current terminal before running Compose:

```powershell
$env:TRACEGUARD_ENV = "production"
$env:TRACEGUARD_SHADOW_API_KEY = "REPLACE_WITH_A_RANDOM_SECRET_OF_AT_LEAST_32_CHARACTERS"
```

Then rebuild with the Task 72 and Task 82 overrides. Requests to all snapshot
API routes must include the `X-TraceGuard-Shadow-Key` header. Do not embed this
secret in the React bundle. For a browser dashboard in authenticated mode,
terminate authentication in a trusted same-origin reverse proxy or implement
an authenticated server-side session bridge first.

To return to local development, use a new terminal or clear the variables:

```powershell
Remove-Item Env:TRACEGUARD_ENV -ErrorAction SilentlyContinue
Remove-Item Env:TRACEGUARD_SHADOW_API_KEY -ErrorAction SilentlyContinue
```

## Runtime verification

```powershell
Invoke-RestMethod http://localhost:8000/api/v1/shadow/snapshots/status | ConvertTo-Json -Depth 5
Invoke-WebRequest -UseBasicParsing http://localhost:8000/api/v1/shadow/snapshots/status | Select-Object -ExpandProperty Headers
```

Expected local status metadata includes `authentication_required=false`,
`max_request_bytes=65536`, and `rate_limit_per_minute_per_client=120`.

## Limitations

The rate limiter is process-local; a multi-worker or multi-instance deployment
needs a shared limiter (e.g. Redis or gateway rate limiting). The API key is a
simple service credential, not user identity or role-based authorization.
This patch is security hardening for a local/research prototype, not a
production security certification.
