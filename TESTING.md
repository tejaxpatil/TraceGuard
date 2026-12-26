# TraceGuard Testing Guide

Run all commands from the TraceGuard project root.

## Full Python regression suite

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The project owner supplied a full-suite result of **221 passed, 0 failed**. The run emitted one `StarletteDeprecationWarning` stating that using `httpx` with `starlette.testclient` is deprecated and suggesting `httpx2`. This warning did not cause test failures.

## Focused cross-service tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_task71_snapshot_correlator.py -q
.\.venv\Scripts\python.exe -m pytest tests/test_task72_snapshot_shadow.py -q
.\.venv\Scripts\python.exe -m pytest tests/test_task76_snapshot_idempotency.py -q
.\.venv\Scripts\python.exe -m pytest tests/test_task77_snapshot_validation.py -q
.\.venv\Scripts\python.exe -m pytest tests/test_task79_shadow_monitoring.py -q
.\.venv\Scripts\python.exe -m pytest tests/test_task81_shadow_correlation.py -q
.\.venv\Scripts\python.exe -m pytest tests/test_task82_shadow_api_security.py tests/test_task82_security_installer.py -q
.\.venv\Scripts\python.exe -m pytest tests/test_task83_final_validation.py -q
```

## Live integrated validation

Backend and Compose prerequisites are documented in `docs/DEMO_RUNBOOK.md`.

```powershell
.\.venv\Scripts\python.exe .\scripts\run_task83_final_validation.py
```

The default validation writes exactly one unique shadow snapshot to verify idempotency. It checks that the first request and identical retry return the same ID and that a changed payload returns HTTP 409. It verifies production telemetry counts are unchanged.

Read-only smoke mode:

```powershell
.\.venv\Scripts\python.exe .\scripts\run_task83_final_validation.py --read-only
```

The supplied Task 83 evidence reports 29/29 checks passed for the live idempotency run and 24/24 checks passed for read-only smoke validation.

## Frontend production build

```powershell
cd .\frontend
npm run build
```

A successful Vite build is required for final sign-off. The current project archive includes the frontend source and prior build output; rerun the build after applying the Task 84 cleanup and any institution-specific edits.

## Model-evaluation interpretation

- Use the task reports in `reports/task56/` through `reports/task70/` for the exact experimental design and metrics.
- The Task 60/65 event-level comparisons use a run-separated synthetic holdout.
- Task 67/69/70 cross-service metrics use simulator-generated labels and the same simulator family, even when seeds are held out.
- Agreement between production and shadow models is not accuracy.
- A candidate artifact is not promoted unless a separate human review and governance decision is recorded.

## Test-isolation notes

Use `python -m pytest` (or the explicit `.venv` Python executable) rather than a stale launcher. Old Task patch extraction folders can create duplicate pytest module names; use the Task 84 cleanup script to remove those known wrappers after verifying canonical files are present.
