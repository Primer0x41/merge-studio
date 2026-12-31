"""MergeStudio configuration and Windows storage safety invariants."""

from __future__ import annotations

import contextlib
import json
import tempfile
import uuid
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


def _is_within(child: Path, parent: Path) -> bool:
    child_resolved = child.resolve()
    parent_resolved = parent.resolve()
    return child_resolved == parent_resolved or parent_resolved in child_resolved.parents


def _is_os_temp(path: Path) -> bool:
    resolved = path.resolve()
    os_temp = Path(tempfile.gettempdir()).resolve()
    if resolved == os_temp or os_temp in resolved.parents:
        return True
    parts = [part.lower() for part in resolved.parts]
    return len(parts) >= 2 and parts[0].startswith("c:") and parts[1] == "temp"


def _verify_writable_dir(path: Path, label: str) -> None:
    path.mkdir(parents=True, exist_ok=True)
    probe = path / f".mergestudio_write_probe_{uuid.uuid4().hex}"
    try:
        probe.write_bytes(b"")
    except OSError as exc:
        raise ValueError(f"{label} directory is not writable: {path} ({exc})") from exc
    finally:
        with contextlib.suppress(OSError):
            probe.unlink(missing_ok=True)


class Settings(BaseSettings):
    """Application settings loaded from environment variables (`MERGESTUDIO_*`) or `.env`."""

    model_config = SettingsConfigDict(
        env_prefix="MERGESTUDIO_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    model_roots: Annotated[list[Path], NoDecode] = Field(default_factory=list)
    output_dir: Path = Path("./outputs")
    temp_dir: Path = Path("./.runtime/tmp")
    data_dir: Path = Path("./.runtime/data")
    default_device: Literal["auto", "cuda", "cpu"] = "auto"
    default_threads: int | None = None
    comfyui_url: str | None = None
    frontend_origin: str | None = None
    allow_external_paths: bool = False

    def allowed_input_roots(self) -> list[Path]:
        """Return directories permitted for API-supplied model, adapter, and VAE input paths."""
        return [*self.model_roots, self.output_dir]

    def is_input_path_allowed(self, raw_path: str | Path) -> bool:
        """Return True iff `raw_path` resides inside an allowed root (or external override)."""
        if self.allow_external_paths:
            return True
        try:
            candidate = Path(raw_path).expanduser().resolve()
        except OSError:
            return False
        return any(_is_within(candidate, root) for root in self.allowed_input_roots())

    @field_validator("model_roots", mode="before")
    @classmethod
    def parse_model_roots(cls, value: object) -> list[Path]:
        if value is None:
            return []
        if isinstance(value, Path):
            return [value]
        if isinstance(value, (list, tuple)):
            items: list[Path] = []
            for entry in value:
                text = str(entry).strip()
                if text:
                    items.append(Path(text))
            return items
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return []
            if raw.startswith("["):
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError:
                    parsed = None
                if isinstance(parsed, list):
                    return [Path(str(item).strip()) for item in parsed if str(item).strip()]
            return [Path(part.strip().strip('"')) for part in raw.split(";") if part.strip()]
        raise ValueError(f"Unsupported value type for model_roots: {type(value).__name__}")

    @model_validator(mode="after")
    def enforce_storage_invariants(self) -> Settings:
        # Validate read-only model roots exist without writing to them.
        resolved_roots: list[Path] = []
        for root in self.model_roots:
            resolved = root.expanduser().resolve()
            if not resolved.exists() or not resolved.is_dir():
                raise ValueError(f"model_roots entry does not exist or is not a directory: {root}")
            resolved_roots.append(resolved)
        self.model_roots = resolved_roots

        # Enforce runtime directories live outside OS temp and outside model_roots.
        for field_name in ("output_dir", "temp_dir", "data_dir"):
            raw_path: Path = getattr(self, field_name)
            resolved = raw_path.expanduser().resolve()
            if _is_os_temp(resolved):
                raise ValueError(f"{field_name} must not reside inside OS temp: {resolved}")
            for root in self.model_roots:
                if _is_within(resolved, root):
                    raise ValueError(
                        f"{field_name} must not reside inside read-only model root {root}: "
                        f"{resolved}"
                    )
            _verify_writable_dir(resolved, field_name)
            setattr(self, field_name, resolved)

        return self


def get_settings() -> Settings:
    """Return a newly loaded Settings instance honoring current environment variables."""
    return Settings()
