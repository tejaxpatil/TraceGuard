"""Idempotently attach Task 82 middleware to backend/app/main.py."""
from __future__ import annotations

import ast
import shutil
from pathlib import Path

MAIN = Path("backend/app/main.py")
IMPORT = (
    "from backend.app.snapshot_shadow_security import "
    "SnapshotShadowSecurityMiddleware, validate_security_configuration"
)
BLOCK = "validate_security_configuration()\napp.add_middleware(SnapshotShadowSecurityMiddleware)"


def main() -> None:
    if not MAIN.exists():
        raise SystemExit(f"Cannot find {MAIN}. Run this script from the TraceGuard project root.")
    source = MAIN.read_text(encoding="utf-8")
    already_imported = "SnapshotShadowSecurityMiddleware" in source
    already_installed = "app.add_middleware(SnapshotShadowSecurityMiddleware)" in source
    if already_imported and already_installed:
        print("Task 82 security middleware is already installed; no changes made.")
        return

    tree = ast.parse(source, filename=str(MAIN))
    app_node = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "app" for target in node.targets
        ) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == "FastAPI":
            app_node = node
            break
    if app_node is None:
        raise SystemExit("Could not safely locate the FastAPI app = FastAPI(...) declaration.")

    lines = source.splitlines(keepends=True)
    if not already_imported:
        lines.insert(app_node.lineno - 1, IMPORT + "\n")
        # The import was inserted before the app declaration, shifting its end line.
        app_end_index = app_node.end_lineno
    else:
        app_end_index = app_node.end_lineno - 1

    if not already_installed:
        lines.insert(app_end_index + 1, BLOCK + "\n")

    updated = "".join(lines)
    ast.parse(updated, filename=str(MAIN))
    backup = MAIN.with_suffix(MAIN.suffix + ".task82.bak")
    if not backup.exists():
        shutil.copy2(MAIN, backup)
    MAIN.write_text(updated, encoding="utf-8")
    print(f"Task 82 security middleware installed in {MAIN}.")
    print(f"Backup: {backup}")
    print("Next: run python -m py_compile backend/app/main.py backend/app/snapshot_shadow_security.py")


if __name__ == "__main__":
    main()
