"""Idempotently register the Task 72 router in backend/app/main.py."""
from __future__ import annotations

import py_compile
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "backend" / "app" / "main.py"
IMPORT = "from backend.app.snapshot_shadow_routes import router as snapshot_shadow_router"
ANCHOR_IMPORT = "from backend.app.shadow_store import initialize_shadow_storage, shadow_store"
ANCHOR_INCLUDE = "app.include_router(intelligence_router)"
INCLUDE = "app.include_router(snapshot_shadow_router)"


def main() -> None:
    if not MAIN.is_file():
        raise SystemExit(f"Could not find {MAIN}")
    content = MAIN.read_text(encoding="utf-8")
    changed = False
    if IMPORT not in content:
        if ANCHOR_IMPORT not in content:
            raise SystemExit("Could not find the expected shadow_store import anchor; main.py was not changed.")
        content = content.replace(ANCHOR_IMPORT, ANCHOR_IMPORT + "\n" + IMPORT, 1)
        changed = True
    if INCLUDE not in content:
        if ANCHOR_INCLUDE not in content:
            raise SystemExit("Could not find app.include_router(intelligence_router); main.py was not changed.")
        content = content.replace(ANCHOR_INCLUDE, ANCHOR_INCLUDE + "\napp.include_router(snapshot_shadow_router)", 1)
        changed = True
    if changed:
        backup = MAIN.with_suffix(".py.task72.bak")
        if not backup.exists():
            shutil.copy2(MAIN, backup)
        MAIN.write_text(content, encoding="utf-8")
    py_compile.compile(str(MAIN), doraise=True)
    py_compile.compile(str(ROOT / "backend" / "app" / "snapshot_shadow_routes.py"), doraise=True)
    print("Task 72 route registration verified.")
    print("Updated backend/app/main.py" if changed else "Router was already registered; no changes needed.")
    print("Backup: backend/app/main.py.task72.bak" if changed else "No backup needed.")


if __name__ == "__main__":
    main()
