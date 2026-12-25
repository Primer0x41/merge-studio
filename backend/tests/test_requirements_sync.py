"""Packaging, launcher, and repo hygiene tests for dual uv/pip support."""

from __future__ import annotations

import tomllib
from pathlib import Path

import yaml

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


def test_env_example_documents_python_runtime_overrides() -> None:
    env_text = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    for var in (
        "MERGESTUDIO_USE_PIP",
        "MERGESTUDIO_PYTHON",
        "MERGESTUDIO_NO_VENV",
        "MERGESTUDIO_CPU_ONLY",
        "MERGESTUDIO_TORCH_INDEX_URL",
    ):
        assert var in env_text, f".env.example missing {var}"


def test_windows_launchers_support_uv_and_standard_python() -> None:
    run_bat = (REPO_ROOT / "run.bat").read_text(encoding="utf-8")
    ps1 = (REPO_ROOT / "scripts" / "start-dev.ps1").read_text(encoding="utf-8")

    assert "where uv" in run_bat
    assert "where python" in run_bat
    assert "HAS_PY_RUNTIME" in run_bat

    assert 'Assert-Tool "uv"' not in ps1
    assert "& uv run uvicorn" not in ps1
    assert "& $PythonExe -m uvicorn app.main:app" in ps1
    for flag in ("$UsePip", "$Python", "$NoVenv", "$CpuOnly", "$TorchIndexUrl"):
        assert flag in ps1, f"scripts/start-dev.ps1 missing parameter {flag}"
    for key in ('"usepip"', '"python"', '"novenv"', '"cpuonly"', '"torchindexurl"'):
        assert key in ps1, f"scripts/start-dev.ps1 Parse-TokenList missing {key}"


def test_github_templates_valid_yaml_and_no_removed_files() -> None:
    github_dir = REPO_ROOT / ".github"
    assert not (REPO_ROOT / "SECURITY.md").exists()
    assert not (github_dir / "FUNDING.yml").exists()
    assert not (github_dir / "funding.yml").exists()

    issue_dir = github_dir / "ISSUE_TEMPLATE"
    assert not (issue_dir / "feature_request.yml").exists()
    assert not (issue_dir / "architecture_request.yml").exists()
    for filename in ("bug_report.yml", "config.yml"):
        tpl = issue_dir / filename
        assert tpl.is_file(), f"Missing issue template: {filename}"
        parsed = yaml.safe_load(tpl.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict)
