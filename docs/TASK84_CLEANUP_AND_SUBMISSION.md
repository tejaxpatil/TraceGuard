# Task 84 — Duplicate Cleanup and Submission Handover

## Duplicate cleanup audit from supplied project archive

The uploaded reference archive contained the following stale patch-extraction directories:

- `TraceGuard_Task65_Matched_Benchmark_Patch/`
- `TraceGuard_Task66_Classifier_Error_Analysis_Patch/`
- `TraceGuard_Task67_Cross_Service_Context_Patch/`
- `TraceGuard_Task68_Cross_Service_Robustness_Patch/`
- `TraceGuard_Task69_Prediction_Fix/`
- `TraceGuard_Task69_Resilient_Snapshots_Patch/`
- `TraceGuard_Task69_Timestamp_Fix/`
- `TraceGuard_Task70_External_Seed_Validation_Patch/`
- `TraceGuard_Task71_Snapshot_Correlation_Patch/`
- `TraceGuard_Task74_Snapshot_Load_Patch/`
- `task70_work/`

Their substantive source and documentation files were already present in canonical project locations. The cleanup script checks every canonical target before removing a wrapper. Byte-identical files are treated as duplicates; the two non-identical historical Task 69 evaluator revisions are preserved under `backups/legacy_patch_versions/` before their extraction folders are removed.

The archive also contained obsolete root-level APPLY/README task instructions. Their current operational information is consolidated in `README.md`, `TESTING.md` and `docs/`.

### Byte-identical raw export groups

The following raw telemetry exports were identical by SHA-256 and had no code references in the supplied project:

1. `data/raw/auth_cpu_spike/telemetry_events.csv` was byte-identical to the copies under `network_degradation/` and `payment_latency/`.
2. The corresponding `.jsonl` files were byte-identical.
3. `data/raw/auth_cpu_spike_unverified/telemetry_events.csv` was byte-identical to `network_degradation_unverified/`.
4. The corresponding `.jsonl` files were byte-identical.

The cleanup retains the `auth_cpu_spike` and `auth_cpu_spike_unverified` paths as canonical copies and removes six duplicate aliases (three CSV copies and three JSONL copies). The duplicate hashes and removed original paths are recorded in `reports/task84/duplicate_cleanup_manifest.json`. The separate `data/raw/phase2a/` scenario exports and processed datasets are not modified.

### Backups preserved

`backend/app/main.py.task72.bak` and `main.py.task82.bak` are not duplicate active source files; they are rollback backups. The cleanup moves them to `backups/backend/` rather than deleting them. The two historical Task 69 evaluator variants are preserved separately under `backups/legacy_patch_versions/` because their bytes differ from the current canonical evaluator.

## Safe cleanup procedure

From the project root:

```powershell
.\.venv\Scripts\python.exe .\scripts\cleanup_traceguard_project.py --dry-run
```

Review the plan. If the canonical file checks pass and the listed duplicate directories/data aliases match this document:

```powershell
.\.venv\Scripts\python.exe .\scripts\cleanup_traceguard_project.py --apply
```

The archive audit identified 11 stale patch-extraction/working directories, 15 obsolete root-level patch instructions, six byte-identical raw telemetry aliases, two rollback backups to relocate, and two non-identical historical Task 69 evaluator revisions to preserve. The cleanup does not modify `.venv`, `frontend/node_modules`, `frontend/dist`, `data/traceguard.db`, `models/`, existing evaluation reports, or active application source files. It removes only the audited stale wrappers, obsolete patch instructions, verified byte-identical raw export aliases and disposable Python/pytest caches.

## Task 83 evidence

The supplied Task 83 live report records 29/29 checks passed, including backend health, SQLite connectivity, both shadow model paths, monitoring and episode endpoints, metrics, security headers, same-ID idempotent replay, HTTP 409 changed-payload handling and unchanged production telemetry counts. The read-only smoke report records 24/24 checks passed. The full pytest suite supplied separately reports 221 passed.

## Final submission contents

This Task 84 package contains a project report draft, research-paper draft, architecture documentation, demo runbook, test guide, presentation deck and checklist. Institution-specific title-page metadata, certificate/declaration pages and formatting still need to be aligned with the institution's prescribed template before formal submission. The project-owner must run the cleanup script on the local working copy, then rerun the full Python suite and frontend production build for final local sign-off.
