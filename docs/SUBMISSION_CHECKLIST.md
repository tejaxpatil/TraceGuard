# TraceGuard Final Submission Checklist

## Project and source

- [ ] Run `scripts/cleanup_traceguard_project.py --dry-run` and inspect the planned removals.
- [ ] Run `scripts/cleanup_traceguard_project.py --apply` and retain `reports/task84/duplicate_cleanup_manifest.json`.
- [ ] Confirm the active source tree, `data/`, `models/` and `reports/` remain present.
- [ ] Confirm the two historical `main.py` backups are preserved under `backups/backend/`.
- [ ] Run `python -m pytest -q` and keep the terminal summary.
- [ ] Run `npm run build` in `frontend/` and keep the terminal summary.
- [ ] Verify Docker Compose configuration and `/health`.
- [ ] Verify snapshot status and production/shadow separation.

## Research evidence

- [ ] Preserve Task 83 live report (29/29 checks) and read-only report (24/24 checks).
- [ ] Preserve complete test result (221 passed) and note the Starlette/httpx deprecation warning.
- [ ] Keep model results explicitly labelled simulator-generated.
- [ ] Do not describe the Task 69 candidate as production-promoted.
- [ ] Do not describe simulator-holdout accuracy as real-world accuracy.
- [ ] Add any independently obtained screenshots or demonstration logs required by the institution.

## Institution-specific completion

- [ ] Replace student, guide and institution placeholders.
- [ ] Add required certificate, declaration, plagiarism/ethics statement and acknowledgement pages using the institution's template.
- [ ] Verify programme nomenclature, academic year, page count and citation style.
- [ ] Confirm whether the institution requires a specific report template or paper format.
- [ ] Confirm that all source-code and model artefacts included in the submission are permitted by the institution.

## Presentation

- [ ] Rehearse the 8–10 minute demonstration.
- [ ] Show one normal snapshot, one fault snapshot and a correlated trace.
- [ ] Explain the shadow-only boundary and model limitations.
- [ ] Show the final test and validation results.
