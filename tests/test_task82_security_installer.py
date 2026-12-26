from __future__ import annotations

import importlib.util
from pathlib import Path


def load_installer():
    path = Path("scripts/apply_task82_security.py")
    spec = importlib.util.spec_from_file_location("task82_installer", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def test_installer_adds_middleware_and_is_idempotent(tmp_path, monkeypatch):
    module = load_installer()
    main_path = tmp_path / "main.py"
    main_path.write_text(
        "from fastapi import FastAPI\n"
        "app = FastAPI(\n"
        "    title='TraceGuard',\n"
        ")\n"
        "@app.get('/health')\n"
        "def health():\n"
        "    return {'status': 'ok'}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(module, "MAIN", main_path)
    module.main()
    first = main_path.read_text(encoding="utf-8")
    assert "SnapshotShadowSecurityMiddleware" in first
    assert "validate_security_configuration()" in first
    assert main_path.with_suffix(".py.task82.bak").exists()
    compile(first, str(main_path), "exec")
    module.main()
    second = main_path.read_text(encoding="utf-8")
    assert second == first


def test_installer_fails_safely_without_fastapi_app(tmp_path, monkeypatch):
    module = load_installer()
    main_path = tmp_path / "main.py"
    main_path.write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.setattr(module, "MAIN", main_path)
    try:
        module.main()
    except SystemExit as exc:
        assert "Could not safely locate" in str(exc)
    else:
        raise AssertionError("Installer should fail when FastAPI app declaration is absent")
    assert main_path.read_text(encoding="utf-8") == "VALUE = 1\n"
