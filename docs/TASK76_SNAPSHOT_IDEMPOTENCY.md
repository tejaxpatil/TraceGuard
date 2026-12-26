# Task 76 — Snapshot API idempotency and duplicate protection

## Goal
Ensure a retry of the same cross-service snapshot does not create another history row or repeat inference, while preventing a caller from reusing a `snapshot_id` for changed telemetry.

## API behaviour
- First valid request: normal success/rejection flow; one persisted row.
- Same `snapshot_id` + same canonical event payload: return the previously stored result with `idempotent_replay: true`; do not increment snapshot counters or rerun inference.
- Same `snapshot_id` + different event payload: HTTP 409 Conflict.
- Existing Task 72 rows without a fingerprint cannot be replay-verified and are treated as conflicts if reused.
- Event order does not affect the request fingerprint; service and timestamp fields establish canonical ordering.

## Storage change
Adds nullable `request_hash` to `cross_service_shadow_results` and a unique index on `snapshot_id`. The migration preserves existing Task 72 records. Startup fails with an explicit error if duplicate legacy snapshot IDs already exist, rather than deleting history silently.

## Scope and safety
This patch changes only cross-service shadow persistence/orchestration/routes. It does not call or change production telemetry, production intelligence, alerting, deployed models, Task 60/67/69 artifacts, or unrelated tables. Rejected requests are also fingerprinted and replayed consistently.

## Validation
Run `python -m pytest tests/test_task76_snapshot_idempotency.py -q`, then rebuild only `traceguard-api` using the existing Task 72 Compose override. Test first-send, exact replay, and changed-payload conflict against a dedicated set of test snapshot IDs.
