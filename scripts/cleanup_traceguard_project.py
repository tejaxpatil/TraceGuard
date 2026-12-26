#!/usr/bin/env python3
"""Safely remove known duplicate Task patch extractions from TraceGuard.

Default mode is dry-run. Use --apply to remove only explicitly audited paths.
The script preserves active source files, data/models, SQLite, venv and node_modules.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PATCH_DIRS = [
    "TraceGuard_Task65_Matched_Benchmark_Patch",
    "TraceGuard_Task66_Classifier_Error_Analysis_Patch",
    "TraceGuard_Task67_Cross_Service_Context_Patch",
    "TraceGuard_Task68_Cross_Service_Robustness_Patch",
    "TraceGuard_Task69_Prediction_Fix",
    "TraceGuard_Task69_Resilient_Snapshots_Patch",
    "TraceGuard_Task69_Timestamp_Fix",
    "TraceGuard_Task70_External_Seed_Validation_Patch",
    "TraceGuard_Task71_Snapshot_Correlation_Patch",
    "TraceGuard_Task74_Snapshot_Load_Patch",
    "task70_work",
]

# These are old installation notes, not project runtime/documentation sources.
LEGACY_NOTES = [
    "APPLY_FIX.txt",
    "APPLY_TASK63.txt",
    "APPLY_TASK64.txt",
    "APPLY_TASK75.txt",
    "APPLY_TASK76.txt",
    "APPLY_TASK77.txt",
    "APPLY_TASK78.txt",
    "APPLY_TASK79.txt",
    "APPLY_TASK80.txt",
    "APPLY_TASK81.txt",
    "README.txt",
    "README_TASK58.txt",
    "README_TASK72.txt",
    "README_TASK79.txt",
    "README_TASK82.txt",
]

# Exact duplicate exports found in the supplied archive. Keep one canonical copy
# and remove aliases only if their current SHA-256 values still match.
DUPLICATE_DATA_GROUPS = [
    {
        "canonical": "data/raw/auth_cpu_spike/telemetry_events.csv",
        "duplicates": [
            "data/raw/network_degradation/telemetry_events.csv",
            "data/raw/payment_latency/telemetry_events.csv",
        ],
    },
    {
        "canonical": "data/raw/auth_cpu_spike/telemetry_events.jsonl",
        "duplicates": [
            "data/raw/network_degradation/telemetry_events.jsonl",
            "data/raw/payment_latency/telemetry_events.jsonl",
        ],
    },
    {
        "canonical": "data/raw/auth_cpu_spike_unverified/telemetry_events.csv",
        "duplicates": ["data/raw/network_degradation_unverified/telemetry_events.csv"],
    },
    {
        "canonical": "data/raw/auth_cpu_spike_unverified/telemetry_events.jsonl",
        "duplicates": ["data/raw/network_degradation_unverified/telemetry_events.jsonl"],
    },
]

# Every non-note source/document in the historical patch folders must already
# exist in the project's canonical location before its wrapper is removable.
REQUIRED_CANONICAL = [
    "backend/app/main.py",
    "frontend/src/App.tsx",
    "tests/test_api.py",
    "tests/test_task65_matched_benchmark.py",
    "tests/test_task66_classifier_error_analysis.py",
    "tests/test_task67_cross_service_context.py",
    "tests/test_task68_cross_service_robustness.py",
    "tests/test_task69_resilient_snapshots.py",
    "tests/test_task70_external_seed_validation.py",
    "tests/test_task71_snapshot_correlator.py",
    "tests/test_task74_snapshot_load.py",
    "docs/TASK65_MATCHED_BENCHMARK.md",
    "docs/TASK66_CLASSIFIER_ERROR_ANALYSIS.md",
    "docs/TASK67_CROSS_SERVICE_CONTEXT.md",
    "docs/TASK68_CROSS_SERVICE_ROBUSTNESS.md",
    "docs/TASK69_RESILIENT_SNAPSHOTS.md",
    "docs/TASK70_EXTERNAL_SEED_VALIDATION.md",
    "docs/TASK71_SNAPSHOT_CORRELATION.md",
    "docs/TASK74_SNAPSHOT_LOAD_AND_RETENTION.md",
    "ml_engine/evaluation/evaluate_task65_matched_benchmark.py",
    "ml_engine/evaluation/analyze_task66_classifier_errors.py",
    "ml_engine/evaluation/evaluate_task67_cross_service_context.py",
    "ml_engine/evaluation/evaluate_task68_cross_service_robustness.py",
    "ml_engine/evaluation/evaluate_task69_resilient_snapshots.py",
    "ml_engine/evaluation/evaluate_task70_external_seed_validation.py",
    "ml_engine/preprocessing/cross_service_features.py",
    "ml_engine/preprocessing/resilient_cross_service_features.py",
    "ml_engine/inference/snapshot_correlator.py",
    "scripts/run_task74_snapshot_load.py",
]

BACKUPS = [
    ("backend/app/main.py.task72.bak", "backups/backend/main.py.task72.bak"),
    ("backend/app/main.py.task82.bak", "backups/backend/main.py.task82.bak"),
]

EXCLUDE_SCAN_DIRS = {
    ".venv", "venv", "node_modules", "dist", ".git", "__pycache__",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", "backups",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def find_root(start: Path) -> Path:
    for candidate in [start, *start.parents]:
        if (candidate / "backend/app/main.py").is_file() and (candidate / "frontend/src/App.tsx").is_file():
            return candidate
    raise RuntimeError("Run this script from inside the TraceGuard project; backend/app/main.py and frontend/src/App.tsx are required.")


def verify_patch_wrappers(root: Path) -> dict[str, list[dict[str, Any]]]:
    """Verify wrappers are safe to remove and preserve any non-identical revisions.

    Files identical to their canonical project path are true duplicates. A
    historical file with different bytes is archived under backups/ before
    its wrapper folder is removed. Any file lacking a canonical destination
    aborts the cleanup.
    """
    missing = [p for p in REQUIRED_CANONICAL if not (root / p).is_file()]
    if missing:
        raise RuntimeError("Refusing cleanup: canonical project files are missing:\n  - " + "\n  - ".join(missing))

    records: list[dict[str, Any]] = []
    unique_versions: list[dict[str, Any]] = []
    for dirname in PATCH_DIRS:
        folder = root / dirname
        if not folder.exists():
            continue
        if not folder.is_dir() or not is_within(folder, root):
            raise RuntimeError(f"Refusing unexpected path: {folder}")
        checked = 0
        identical = 0
        for item in folder.rglob("*"):
            if not item.is_file():
                continue
            rel = item.relative_to(folder)
            parts = rel.parts
            if "__pycache__" in parts or item.suffix == ".pyc":
                continue
            name = item.name.upper()
            if name.startswith("README") or name.startswith("APPLY_"):
                continue
            target = root / Path(*rel.parts)
            if not target.is_file():
                raise RuntimeError(
                    f"Refusing to remove {dirname}: file has no canonical destination: {rel}"
                )
            checked += 1
            source_hash = sha256(item)
            target_hash = sha256(target)
            if source_hash == target_hash:
                identical += 1
            else:
                destination = Path("backups/legacy_patch_versions") / dirname / Path(*rel.parts)
                unique_versions.append({
                    "source": str(item.relative_to(root)),
                    "destination": str(destination),
                    "sha256": source_hash,
                    "bytes": item.stat().st_size,
                    "canonical_path": str(target.relative_to(root)),
                    "canonical_sha256": target_hash,
                })
        records.append({
            "directory": dirname,
            "canonical_files_checked": checked,
            "byte_identical_duplicates": identical,
        })
    return {"directories": records, "unique_versions_to_preserve": unique_versions}


def plan_data_duplicates(root: Path) -> list[dict[str, Any]]:
    plan = []
    for group in DUPLICATE_DATA_GROUPS:
        canonical = root / group["canonical"]
        duplicate_paths = [root / p for p in group["duplicates"]]
        existing = [p for p in duplicate_paths if p.exists()]
        if not existing:
            continue
        if not canonical.is_file():
            raise RuntimeError(f"Refusing duplicate-data cleanup: canonical file missing: {group['canonical']}")
        canonical_hash = sha256(canonical)
        mismatches = [str(p.relative_to(root)) for p in existing if not p.is_file() or sha256(p) != canonical_hash]
        if mismatches:
            raise RuntimeError(
                f"Refusing to remove non-identical data copies for {group['canonical']}:\n  - "
                + "\n  - ".join(mismatches)
            )
        plan.append({
            "canonical": group["canonical"],
            "sha256": canonical_hash,
            "remove": [str(p.relative_to(root)) for p in existing],
        })
    return plan


def plan_backups(root: Path) -> list[dict[str, str]]:
    plan = []
    for src_rel, dst_rel in BACKUPS:
        src, dst = root / src_rel, root / dst_rel
        if not src.exists():
            continue
        if dst.exists():
            if not dst.is_file() or sha256(src) != sha256(dst):
                raise RuntimeError(f"Backup destination already exists with different content: {dst_rel}")
            plan.append({"source": src_rel, "destination": dst_rel, "action": "remove_identical_duplicate"})
        else:
            plan.append({"source": src_rel, "destination": dst_rel, "action": "move_preserve_backup"})
    return plan


def discover_caches(root: Path) -> list[str]:
    results = []
    for current, dirs, files in __import__("os").walk(root):
        current_path = Path(current)
        for d in list(dirs):
            if d in {".venv", "venv", "node_modules", "dist", ".git"}:
                dirs.remove(d)
            elif d in {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}:
                results.append(str((current_path / d).relative_to(root)))
                dirs.remove(d)
    return sorted(set(results))


def remaining_duplicate_groups(root: Path) -> list[dict[str, Any]]:
    by_hash: dict[str, list[str]] = {}
    for current, dirs, files in __import__("os").walk(root):
        current_path = Path(current)
        dirs[:] = [d for d in dirs if d not in EXCLUDE_SCAN_DIRS]
        for filename in files:
            p = current_path / filename
            if p.suffix == ".pyc" or p.name == "__init__.py":
                continue  # repeated empty package markers are intentional
            try:
                if p.is_file() and p.stat().st_size > 0:
                    by_hash.setdefault(sha256(p), []).append(str(p.relative_to(root)))
            except OSError:
                continue
    return [
        {"sha256": digest, "paths": sorted(paths)}
        for digest, paths in by_hash.items() if len(paths) > 1
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="apply the audited cleanup")
    mode.add_argument("--dry-run", action="store_true", help="show the cleanup plan (default)")
    parser.add_argument("--no-cache-clean", action="store_true", help="keep Python/pytest cache folders")
    args = parser.parse_args()

    root = find_root(Path.cwd())
    wrapper_audit = verify_patch_wrappers(root)
    wrappers = wrapper_audit["directories"]
    unique_versions = wrapper_audit["unique_versions_to_preserve"]
    data_plan = plan_data_duplicates(root)
    backup_plan = plan_backups(root)
    cache_plan = [] if args.no_cache_clean else discover_caches(root)
    notes = [p for p in LEGACY_NOTES if (root / p).is_file()]

    print(f"TraceGuard root: {root}")
    print(f"Patch extraction folders to remove: {len(wrappers)}")
    for record in wrappers:
        print(f"  - {record['directory']} ({record['canonical_files_checked']} canonical files checked; {record['byte_identical_duplicates']} byte-identical copies)")
    print(f"Non-identical historical patch versions to preserve under backups/: {len(unique_versions)}")
    for item in unique_versions:
        print(f"  - preserve {item['source']} -> {item['destination']} (different from canonical {item['canonical_path']})")
    print(f"Duplicate raw telemetry files to remove: {sum(len(x['remove']) for x in data_plan)}")
    for group in data_plan:
        print(f"  keep {group['canonical']} sha256={group['sha256'][:12]}")
        for rel in group["remove"]:
            print(f"  remove {rel}")
    print(f"Legacy patch/readme notes to remove: {len(notes)}")
    for rel in notes:
        print(f"  - {rel}")
    print(f"Backup files to preserve/move: {len(backup_plan)}")
    for item in backup_plan:
        print(f"  - {item['action']}: {item['source']} -> {item['destination']}")
    print(f"Cache directories to clean: {len(cache_plan)}")

    if not args.apply:
        print("\nDRY RUN ONLY. No files were changed. Re-run with --apply to perform this exact audited plan.")
        return 0

    removed_dirs, removed_files, moved_backups, removed_caches = [], [], [], []
    preserved_legacy_versions = []
    # Preserve any historical file whose bytes differ from the canonical copy.
    for item in unique_versions:
        src = root / item["source"]
        dst = root / item["destination"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            if not dst.is_file() or sha256(dst) != item["sha256"]:
                raise RuntimeError(f"Legacy-version backup already exists with different content: {item['destination']}")
        else:
            shutil.copy2(src, dst)
        preserved_legacy_versions.append({
            "from": item["source"], "to": item["destination"],
            "sha256": item["sha256"], "canonical_path": item["canonical_path"],
        })

    for record in wrappers:
        target = root / record["directory"]
        if target.exists():
            shutil.rmtree(target)
            removed_dirs.append(record["directory"])

    for group in data_plan:
        for rel in group["remove"]:
            p = root / rel
            if p.exists():
                p.unlink()
                removed_files.append(rel)

    for rel in notes:
        p = root / rel
        if p.exists():
            p.unlink()
            removed_files.append(rel)

    for item in backup_plan:
        src, dst = root / item["source"], root / item["destination"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if item["action"] == "move_preserve_backup":
            shutil.move(str(src), str(dst))
            moved_backups.append({"from": item["source"], "to": item["destination"]})
        elif src.exists():
            src.unlink()
            removed_files.append(item["source"])

    for rel in cache_plan:
        p = root / rel
        if p.exists():
            shutil.rmtree(p)
            removed_caches.append(rel)

    # Remove empty historical data folders only; never remove a non-empty folder.
    for rel in [
        "data/raw/network_degradation", "data/raw/payment_latency",
        "data/raw/network_degradation_unverified",
    ]:
        p = root / rel
        if p.is_dir() and not any(p.iterdir()):
            p.rmdir()
            removed_dirs.append(rel + " (empty directory)")

    manifest = {
        "task": 84,
        "title": "TraceGuard duplicate and patch-extraction cleanup",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(root),
        "removed_patch_extraction_directories": removed_dirs,
        "removed_duplicate_or_legacy_files": removed_files,
        "retained_canonical_data": data_plan,
        "preserved_backup_moves": moved_backups,
        "preserved_nonidentical_legacy_patch_versions": preserved_legacy_versions,
        "removed_cache_directories": removed_caches,
        "remaining_nonempty_duplicate_hash_groups": remaining_duplicate_groups(root),
        "preserved": [".venv", "frontend/node_modules", "frontend/dist", "data/traceguard.db", "models", "reports except this cleanup manifest"],
    }
    out = root / "reports/task84/duplicate_cleanup_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\nCLEANUP APPLIED")
    print(f"Removed {len(removed_dirs)} directories and {len(removed_files)} files; moved {len(moved_backups)} rollback backups; preserved {len(preserved_legacy_versions)} non-identical historical versions; removed {len(removed_caches)} cache directories.")
    print(f"Audit manifest: {out.relative_to(root)}")
    if manifest["remaining_nonempty_duplicate_hash_groups"]:
        print("WARNING: additional identical-content groups remain for manual review:")
        for group in manifest["remaining_nonempty_duplicate_hash_groups"]:
            print("  - " + " | ".join(group["paths"]))
    else:
        print("No remaining non-empty identical-content groups found outside excluded environments/caches.")
    print("No database, model, report, active source or dependency directory was intentionally modified.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"CLEANUP ABORTED: {exc}", file=sys.stderr)
        raise SystemExit(2)
