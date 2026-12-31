"""Dry-run schedule planner, RAM/VRAM estimator, and disk-space checker."""

from __future__ import annotations

import math
import re
import shutil
from pathlib import Path

from app.config import Settings, get_settings
from app.engine.prefix_remap import build_prefix_alignment
from app.engine.schedules import resolve_schedule_map
from app.registry import maybe_profile
from app.registry.detector import inspect_model, read_checkpoint_headers
from app.registry.validator import validate_recipe
from app.schemas.dag import collect_reachable_nodes_in_topo_order
from app.schemas.diagnostics import DryRunReport, KeyPlanEntry
from app.schemas.recipe import MergeNode, ModelNode, RecipeDocument, RecipeNode, WeightSchedule

_DTYPE_BYTES: dict[str, int] = {
    "fp32": 4,
    "bf16": 2,
    "fp16": 2,
    "fp8_e4m3fn": 1,
    "fp8_e5m2": 1,
}
_HEADER_OVERHEAD_BYTES = 64 * 1024
_BASE_RUNTIME_OVERHEAD_BYTES = 128 * 1024 * 1024
_DIT_COMPONENT_IDS: frozenset[str] = frozenset({"dit_blocks", "double_stream", "single_stream"})


def _reachable_nodes(recipe: RecipeDocument) -> list[RecipeNode]:
    ordered, _reachable, _cycles = collect_reachable_nodes_in_topo_order(
        recipe.nodes,
        recipe.output_node_id,
    )
    return ordered if ordered else list(recipe.nodes)


def _active_schedule(nodes: list[RecipeNode], output_node_id: str) -> WeightSchedule:
    for node in nodes:
        if isinstance(node, MergeNode) and node.id == output_node_id:
            return node.schedule
    for node in nodes:
        if isinstance(node, MergeNode):
            return node.schedule
    return WeightSchedule()


def run_dry_run(
    recipe: RecipeDocument,
    settings: Settings | None = None,
    *,
    enforce_path_roots: bool = False,
) -> DryRunReport:
    """Validate a recipe and produce its resolved key plan and resource/disk estimates."""
    cfg = settings or get_settings()
    allowed_roots = (
        None if (not enforce_path_roots or cfg.allow_external_paths) else cfg.allowed_input_roots()
    )
    compatibility = validate_recipe(recipe, allowed_roots=allowed_roots)
    profile = maybe_profile(recipe.architecture_id)

    active_nodes = _reachable_nodes(recipe)
    model_nodes = [n for n in active_nodes if isinstance(n, ModelNode)]
    key_sets: list[set[str]] = []
    max_tensor_elems = 0
    max_param_count = 0

    for mnode in model_nodes:
        if not mnode.path:
            continue
        if enforce_path_roots and not cfg.is_input_path_allowed(mnode.path):
            continue
        info = inspect_model(mnode.path)
        if not info.is_valid or info.file_format != "safetensors":
            continue
        try:
            tensors, _meta, _bytes = read_checkpoint_headers(Path(mnode.path))
        except Exception:
            continue
        if recipe.output.strip_ema:
            tensors = {
                k: v for k, v in tensors.items() if not k.startswith("model_ema.")
            }
        if recipe.output.dit_transformer_mode == "omit" and profile is not None:
            dit_rxs = [
                re.compile(c.pattern)
                for c in profile.components
                if c.id in _DIT_COMPONENT_IDS
            ]
            if dit_rxs:
                tensors = {
                    k: v
                    for k, v in tensors.items()
                    if not any(rx.search(k) for rx in dit_rxs)
                }
        raw_keys = set(tensors.keys())
        if key_sets:
            alignment = build_prefix_alignment(key_sets[0], raw_keys)
            if alignment.remapped:
                used = set(alignment.canonical_to_source.values())
                aligned = set(alignment.canonical_to_source.keys()) | (raw_keys - used)
                key_sets.append(aligned)
            else:
                key_sets.append(raw_keys)
        else:
            key_sets.append(raw_keys)
        param_sum = 0
        for meta in tensors.values():
            shape = meta.get("shape", [])
            elems = math.prod(int(d) for d in shape) if shape else 1
            param_sum += elems
            max_tensor_elems = max(max_tensor_elems, elems)
        max_param_count = max(max_param_count, param_sum)

    all_keys: set[str] = set().union(*key_sets) if key_sets else set()
    common_keys: set[str] = set.intersection(*key_sets) if key_sets else set()
    unmatched_keys = sorted(all_keys - common_keys)

    key_plan: list[KeyPlanEntry] = []
    protected_count = 0
    if profile is not None and common_keys:
        schedule = _active_schedule(active_nodes, recipe.output_node_id)
        key_plan = resolve_schedule_map(
            sorted(common_keys),
            profile,
            schedule,
            override_protected_keys=recipe.safety.override_protected_keys,
            preserve_base_llm_adapter=recipe.safety.preserve_base_llm_adapter,
        )
        protected_count = sum(
            1 for entry in key_plan if entry.protected_rule_id is not None
        )

    out_bytes_per_elem = _DTYPE_BYTES.get(recipe.output.dtype, 2)
    estimated_output_bytes = (
        max_param_count * out_bytes_per_elem + _HEADER_OVERHEAD_BYTES
        if max_param_count > 0
        else 0
    )

    working_buffers = max(2, len(key_sets) + 1)
    tensor_working_bytes = max_tensor_elems * 4 * working_buffers
    estimated_peak_ram_bytes = _BASE_RUNTIME_OVERHEAD_BYTES + tensor_working_bytes
    estimated_peak_vram_bytes = (
        0 if recipe.compute.device == "cpu" else tensor_working_bytes
    )

    output_free = shutil.disk_usage(cfg.output_dir).free
    temp_free = shutil.disk_usage(cfg.temp_dir).free
    has_sufficient_disk = (
        output_free >= estimated_output_bytes and temp_free >= estimated_output_bytes
    )

    return DryRunReport(
        compatibility=compatibility,
        total_keys=len(all_keys),
        matched_keys=len(common_keys),
        unmatched_keys=unmatched_keys,
        protected_keys_count=protected_count,
        estimated_peak_ram_bytes=estimated_peak_ram_bytes,
        estimated_peak_vram_bytes=estimated_peak_vram_bytes,
        estimated_output_bytes=estimated_output_bytes,
        output_disk_free_bytes=output_free,
        temp_disk_free_bytes=temp_free,
        has_sufficient_disk=has_sufficient_disk,
        key_plan=key_plan,
    )
