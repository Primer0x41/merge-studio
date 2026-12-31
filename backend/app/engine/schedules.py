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
from dataclasses import dataclass
from typing import Literal

from app.schemas.architecture import ArchProfile, ProtectedKeyRule
from app.schemas.diagnostics import KeyPlanEntry
from app.schemas.recipe import WeightSchedule


@dataclass(frozen=True)
class _CompiledProfileMatchers:
    components: tuple[tuple[str, re.Pattern[str]], ...]
    blocks: tuple[tuple[str, re.Pattern[str]], ...]
    protected: tuple[tuple[ProtectedKeyRule, re.Pattern[str]], ...]


_PROFILE_MATCHER_CACHE: dict[str, _CompiledProfileMatchers] = {}


def _get_profile_matchers(profile: ArchProfile) -> _CompiledProfileMatchers:
    cached = _PROFILE_MATCHER_CACHE.get(profile.id)
    if cached is not None:
        return cached
    compiled = _CompiledProfileMatchers(
        components=tuple((c.id, re.compile(c.pattern)) for c in profile.components),
        blocks=tuple((b.id, re.compile(b.pattern)) for b in profile.blocks),
        protected=tuple((r, re.compile(r.pattern)) for r in profile.protected_keys),
    )
    _PROFILE_MATCHER_CACHE[profile.id] = compiled
    return compiled


def _find_component(matchers: _CompiledProfileMatchers, key: str) -> str | None:
    for comp_id, rx in matchers.components:
        if rx.search(key):
            return comp_id
    return None


def _find_block(matchers: _CompiledProfileMatchers, key: str) -> str | None:
    for block_id, rx in matchers.blocks:
        if rx.search(key):
            return block_id
    return None


def _find_protected_rule(
    matchers: _CompiledProfileMatchers,
    key: str,
) -> ProtectedKeyRule | None:
    for rule, rx in matchers.protected:
        if rx.search(key):
            return rule
    return None


def _resolve_non_protected_alpha(
    key: str,
    component_id: str | None,
    block_id: str | None,
    schedule: WeightSchedule,
    compiled_overrides: list[tuple[re.Pattern[str], float]],
) -> tuple[float, Literal["regex_override", "block", "component", "default"]]:
    for rx, alpha in compiled_overrides:
        if rx.search(key):
            return alpha, "regex_override"

    if block_id is not None and block_id in schedule.block_weights:
        return float(schedule.block_weights[block_id]), "block"

    if component_id is not None and component_id in schedule.component_weights:
        return float(schedule.component_weights[component_id]), "component"

    return float(schedule.default_alpha), "default"


def _resolve_key_alpha_compiled(
    key: str,
    matchers: _CompiledProfileMatchers,
    schedule: WeightSchedule,
    compiled_overrides: list[tuple[re.Pattern[str], float]],
    *,
    override_protected_keys: bool = False,
    preserve_base_llm_adapter: bool = True,
) -> KeyPlanEntry:
    component_id = _find_component(matchers, key)
    block_id = _find_block(matchers, key)
    protected_rule = _find_protected_rule(matchers, key)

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
        effective = _resolve_non_protected_alpha(
            key, component_id, block_id, schedule, compiled_overrides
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

    alpha, source = _resolve_non_protected_alpha(
        key, component_id, block_id, schedule, compiled_overrides
    )
    return KeyPlanEntry(
        key=key,
        component_id=component_id,
        block_id=block_id,
        alpha=alpha,
        source=source,
        protected_rule_id=protected_rule.id if protected_rule is not None else None,
        policy="merge",
    )


def resolve_key_alpha(
    key: str,
    profile: ArchProfile,
    schedule: WeightSchedule,
    *,
    override_protected_keys: bool = False,
    preserve_base_llm_adapter: bool = True,
) -> KeyPlanEntry:
    """Resolve the effective merge alpha and source for a single tensor key."""
    matchers = _get_profile_matchers(profile)
    compiled_overrides = [
        (re.compile(ov.pattern), float(ov.alpha)) for ov in schedule.regex_overrides
    ]
    return _resolve_key_alpha_compiled(
        key,
        matchers,
        schedule,
        compiled_overrides,
        override_protected_keys=override_protected_keys,
        preserve_base_llm_adapter=preserve_base_llm_adapter,
    )


def resolve_schedule_map(
    keys: list[str],
    profile: ArchProfile,
    schedule: WeightSchedule,
    *,
    override_protected_keys: bool = False,
    preserve_base_llm_adapter: bool = True,
) -> list[KeyPlanEntry]:
    """Resolve `KeyPlanEntry` decisions for a list of tensor keys."""
    matchers = _get_profile_matchers(profile)
    compiled_overrides = [
        (re.compile(ov.pattern), float(ov.alpha)) for ov in schedule.regex_overrides
    ]
    return [
        _resolve_key_alpha_compiled(
            key,
            matchers,
            schedule,
            compiled_overrides,
            override_protected_keys=override_protected_keys,
            preserve_base_llm_adapter=preserve_base_llm_adapter,
        )
        for key in keys
    ]
