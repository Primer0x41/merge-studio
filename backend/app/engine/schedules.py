"""Deterministic hierarchical weight-schedule resolver.

Precedence (highest to lowest):
1. `protected_keys` (unless `override_protected_keys=True`)
2. `regex_overrides` (first matching pattern wins)
3. `block_weights`
4. `component_weights`
5. `default_alpha`
"""

from __future__ import annotations

import re
from typing import Literal

from app.schemas.architecture import ArchProfile, ProtectedKeyRule
from app.schemas.diagnostics import KeyPlanEntry
from app.schemas.recipe import WeightSchedule


def _find_component(profile: ArchProfile, key: str) -> str | None:
    for comp in profile.components:
        if re.search(comp.pattern, key):
            return comp.id
    return None


def _find_block(profile: ArchProfile, key: str) -> str | None:
    for block in profile.blocks:
        if re.search(block.pattern, key):
            return block.id
    return None


def _find_protected_rule(profile: ArchProfile, key: str) -> ProtectedKeyRule | None:
    for rule in profile.protected_keys:
        if re.search(rule.pattern, key):
            return rule
    return None


def resolve_key_alpha(
    key: str,
    profile: ArchProfile,
    schedule: WeightSchedule,
    *,
    override_protected_keys: bool = False,
    preserve_base_llm_adapter: bool = True,
) -> KeyPlanEntry:
    """Resolve the effective merge alpha and source for a single tensor key."""
    component_id = _find_component(profile, key)
    block_id = _find_block(profile, key)
    protected_rule = _find_protected_rule(profile, key)

    llm_unlocked = (
        protected_rule is not None
        and protected_rule.id == "llm_adapter_lock"
        and not preserve_base_llm_adapter
    )
    if protected_rule is not None and not override_protected_keys and not llm_unlocked:
        if protected_rule.policy == "pass_through":
            return KeyPlanEntry(
                key=key,
                component_id=component_id,
                block_id=block_id,
                alpha=0.0,
                source="protected",
                protected_rule_id=protected_rule.id,
                policy="pass_through",
            )
        # policy == "warn": keep rule noted while computing effective alpha below.
        effective = _resolve_non_protected_alpha(
            key, component_id, block_id, schedule
        )
        return KeyPlanEntry(
            key=key,
            component_id=component_id,
            block_id=block_id,
            alpha=effective[0],
            source="protected",
            protected_rule_id=protected_rule.id,
            policy="warn",
        )

    alpha, source = _resolve_non_protected_alpha(key, component_id, block_id, schedule)
    return KeyPlanEntry(
        key=key,
        component_id=component_id,
        block_id=block_id,
        alpha=alpha,
        source=source,
        protected_rule_id=protected_rule.id if protected_rule is not None else None,
        policy="merge",
    )


def _resolve_non_protected_alpha(
    key: str,
    component_id: str | None,
    block_id: str | None,
    schedule: WeightSchedule,
) -> tuple[float, Literal["regex_override", "block", "component", "default"]]:
    for override in schedule.regex_overrides:
        if re.search(override.pattern, key):
            return float(override.alpha), "regex_override"

    if block_id is not None and block_id in schedule.block_weights:
        return float(schedule.block_weights[block_id]), "block"

    if component_id is not None and component_id in schedule.component_weights:
        return float(schedule.component_weights[component_id]), "component"

    return float(schedule.default_alpha), "default"


def resolve_schedule_map(
    keys: list[str],
    profile: ArchProfile,
    schedule: WeightSchedule,
    *,
    override_protected_keys: bool = False,
    preserve_base_llm_adapter: bool = True,
) -> list[KeyPlanEntry]:
    """Resolve `KeyPlanEntry` decisions for a list of tensor keys."""
    return [
        resolve_key_alpha(
            key,
            profile,
            schedule,
            override_protected_keys=override_protected_keys,
            preserve_base_llm_adapter=preserve_base_llm_adapter,
        )
        for key in keys
    ]
