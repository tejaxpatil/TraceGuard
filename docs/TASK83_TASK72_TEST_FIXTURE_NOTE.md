# Task 83 — Task 72 test fixture compatibility fix

The full regression run collected successfully but four older Task 72 tests failed because their mocked `snapshot_shadow_store.add_result` implementations returned only `{"id": N}`. The current response contract also consumes `created_at`, which the real persistence layer returns.

The helper script updates only those four test mocks to include a deterministic `created_at` value. It creates a `.task83.bak` backup and refuses to edit the test file unless each expected old fixture appears exactly once.

Run from the TraceGuard project root:

```powershell
.\.venv\Scripts\python.exe .\scripts\fix_task72_test_persistence_fixtures.py
```

Then rerun the full suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

This is a test-only change. It does not modify application code, runtime data, models, Docker configuration, or SQLite.
