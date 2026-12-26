"""Packaging and launcher sync tests for dual uv/pip support."""

from __future__ import annotations

import tomllib
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent


def _read_requirements_lines(path: Path) -> list[str]:
    lines: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        lines.append(line)
    return lines


def test_requirements_txt_matches_pyproject_runtime_dependencies() -> None:
    pyproject = tomllib.loads((BACKEND_DIR / "pyproject.toml").read_text(encoding="utf-8"))
    expected = list(pyproject["project"]["dependencies"])
    req_path = BACKEND_DIR / "requirements.txt"
    assert req_path.is_file(), "backend/requirements.txt is missing"

    actual = _read_requirements_lines(req_path)
    assert actual == expected
    assert not any(
        line.startswith(("--index-url", "--extra-index-url", "-i ", "-f "))
        for line in actual
    ), "requirements.txt must not hardcode index flags so CPU-only installs stay clean"


def test_requirements_dev_txt_matches_pyproject_dev_group() -> None:
    pyproject = tomllib.loads((BACKEND_DIR / "pyproject.toml").read_text(encoding="utf-8"))
    expected_dev = list(pyproject["dependency-groups"]["dev"])
    req_dev_path = BACKEND_DIR / "requirements-dev.txt"
    assert req_dev_path.is_file(), "backend/requirements-dev.txt is missing"

    actual = _read_requirements_lines(req_dev_path)
    assert actual[0] == "-r requirements.txt"
    assert actual[1:] == expected_dev


def test_windows_launchers_support_uv_and_standard_python() -> None:
    run_bat = (REPO_ROOT / "run.bat").read_text(encoding="utf-8")
    ps1 = (REPO_ROOT / "scripts" / "start-dev.ps1").read_text(encoding="utf-8")

    assert "where uv" in run_bat
    assert "where python" in run_bat
    assert "HAS_PY_RUNTIME" in run_bat

    assert 'Assert-Tool "uv"' not in ps1
    assert "& uv run uvicorn" not in ps1
    assert "-m uvicorn app.main:app" in ps1
    assert "--no-access-log" in ps1
    assert "JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE" in ps1
    assert "New-KillOnCloseJobObject" in ps1
    assert "importlib.util.find_spec" in ps1
    assert "Test-TcpPortBindable" in ps1
    assert "MERGESTUDIO_BACKEND_URL" in ps1
    assert "http://127.0.0.1:$FrontendPort" in ps1
    assert "[int]$FrontendPort = 7870" in ps1
    assert "[int]$BackendPort = 7871" in ps1
    vite_cfg = (REPO_ROOT / "frontend" / "vite.config.ts").read_text(encoding="utf-8")
    assert "port: 7870" in vite_cfg
    assert "http://127.0.0.1:7871" in vite_cfg
    for flag in ("$UsePip", "$Python", "$NoVenv", "$CpuOnly", "$TorchIndexUrl"):
        assert flag in ps1, f"scripts/start-dev.ps1 missing parameter {flag}"
    for key in ('"usepip"', '"python"', '"novenv"', '"cpuonly"', '"torchindexurl"'):
        assert key in ps1, f"scripts/start-dev.ps1 Parse-TokenList missing {key}"
