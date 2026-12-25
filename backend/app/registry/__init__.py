"""Architecture profile registry with cached YAML loading."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

from app.schemas.architecture import ArchProfile

PROFILES_DIR: Path = Path(__file__).resolve().parent / "profiles"


@lru_cache(maxsize=1)
def load_profiles() -> dict[str, ArchProfile]:
    """Load and cache all YAML architecture profiles from `registry/profiles/`."""
    profiles: dict[str, ArchProfile] = {}
    for path in sorted(PROFILES_DIR.glob("*.yaml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        profile = ArchProfile.model_validate(raw)
        profiles[profile.id] = profile
    return profiles


def get_profile(arch_id: str) -> ArchProfile:
    """Return the validated `ArchProfile` for `arch_id`, raising `KeyError` if unknown."""
    profiles = load_profiles()
    if arch_id not in profiles:
        known = ", ".join(sorted(profiles))
        raise KeyError(f"Unknown architecture_id {arch_id!r}. Known: {known}")
    return profiles[arch_id]


def maybe_profile(arch_id: str | None) -> ArchProfile | None:
    """Return the `ArchProfile` for `arch_id`, or `None` if missing/unknown."""
    if not arch_id:
        return None
    return load_profiles().get(arch_id)


def profiles_by_family(family: str) -> list[ArchProfile]:
    """Return all registered architecture profiles belonging to `family`."""
    return [p for p in load_profiles().values() if p.family == family]


__all__ = [
    "PROFILES_DIR",
    "get_profile",
    "load_profiles",
    "maybe_profile",
    "profiles_by_family",
]
