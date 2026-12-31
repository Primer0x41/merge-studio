"""Recipe compatibility, graph integrity, method arity, prefix alignment, and safety validator."""

from __future__ import annotations

import re
from pathlib import Path

from app.registry import maybe_profile
from app.registry.detector import inspect_model, read_checkpoint_headers
from app.schemas.architecture import (
    ArchProfile,
    CompatibilityIssue,
    CompatibilityReport,
    ModelInspectionResult,
)
from app.schemas.dag import collect_reachable_nodes_in_topo_order
from app.schemas.recipe import LoraNode, MergeNode, ModelNode, RecipeDocument, RecipeNode

_FP8_DTYPES: frozenset[str] = frozenset({"F8_E4M3", "F8_E5M2", "F8_E4M3FN", "F8_E5M2FNUZ"})


def _add_error(
    issues: list[CompatibilityIssue],
    errors: list[str],
    code: str,
    message: str,
    node_id: str | None = None,
) -> None:
    issues.append(CompatibilityIssue(code=code, message=message, node_id=node_id))
    errors.append(message)


def _add_warning(
    issues: list[CompatibilityIssue],
    warnings: list[str],
    code: str,
    message: str,
    node_id: str | None = None,
) -> None:
    issues.append(CompatibilityIssue(code=code, message=message, node_id=node_id))
    warnings.append(message)

def _node_display_name(node: ModelNode | LoraNode) -> str:
    if node.label and node.label.strip():
        return node.label.strip()
    if node.path and node.path.strip():
        return Path(node.path).name
    return node.id



def _read_shapes_for_checkpoint(inspection: ModelInspectionResult) -> dict[str, list[int]]:
    if inspection.file_format != "safetensors":
        return dict(inspection.sample_shapes)
    if not inspection.sharded and inspection.key_count <= len(inspection.sample_shapes):
        return dict(inspection.sample_shapes)
    try:
        tensors, _meta, _bytes = read_checkpoint_headers(Path(inspection.path))
        return {k: [int(d) for d in v["shape"]] for k, v in tensors.items()}
    except Exception:
        return dict(inspection.sample_shapes)




_TEXT_ENCODER_COMPONENT_IDS: frozenset[str] = frozenset({"clip_l", "clip_g", "text_encoder"})


def _are_text_encoders_isolated(
    profile: ArchProfile | None,
    merge_nodes: list[MergeNode],
) -> bool:
    """Return True iff every reachable checkpoint merge locks all profile text encoders to 0."""
    if profile is not None:
        te_ids = [c.id for c in profile.components if c.id in _TEXT_ENCODER_COMPONENT_IDS]
    else:
        te_ids = ["clip_l", "clip_g"]
    if not te_ids:
        return False
    ckpt_merges = [m for m in merge_nodes if m.method != "lora_merge"]
    if not ckpt_merges:
        return True
    for mnode in ckpt_merges:
        comp_w = mnode.schedule.component_weights
        for te_id in te_ids:
            eff_alpha = float(comp_w.get(te_id, mnode.schedule.default_alpha))
            if abs(eff_alpha) > 1e-6:
                return False
    return True


def _has_qkv_converter_mismatch(inspections: list[ModelInspectionResult]) -> bool:
    has_fused = any("fused_qkv" in info.variants for info in inspections)
    has_unfused = any("unfused_qkv" in info.variants for info in inspections)
    return has_fused and has_unfused


def _check_graph_integrity(
    recipe: RecipeDocument,
    issues: list[CompatibilityIssue],
    errors: list[str],
) -> tuple[list[ModelNode], list[LoraNode], list[MergeNode]]:
    by_id: dict[str, RecipeNode] = {}
    for node in recipe.nodes:
        if node.id in by_id:
            _add_error(
                issues,
                errors,
                "duplicate_node_id",
                f"Duplicate node ID: {node.id}",
                node.id,
            )
        by_id[node.id] = node

    if not recipe.nodes:
        _add_error(issues, errors, "empty_recipe", "Recipe has no nodes.")
        return [], [], []

    output_node = by_id.get(recipe.output_node_id)
    if output_node is None:
        _add_error(
            issues,
            errors,
            "missing_output_node",
            f"Output node '{recipe.output_node_id}' does not exist in recipe.",
            recipe.output_node_id,
        )
    elif not isinstance(output_node, MergeNode):
        _add_error(
            issues,
            errors,
            "invalid_output_node",
            (
                f"Output node '{recipe.output_node_id}' must be a Merge node, "
                f"got '{output_node.type}'."
            ),
            recipe.output_node_id,
        )

    ordered_reachable, _reachable_ids, cycle_nodes = collect_reachable_nodes_in_topo_order(
        recipe.nodes,
        recipe.output_node_id,
    )
    for cycle_id in cycle_nodes:
        _add_error(
            issues,
            errors,
            "cycle_detected",
            f"Cycle detected in recipe graph involving node '{cycle_id}'.",
            cycle_id,
        )

    active_nodes = ordered_reachable if ordered_reachable else list(recipe.nodes)

    model_nodes = [n for n in active_nodes if isinstance(n, ModelNode)]
    lora_nodes = [n for n in active_nodes if isinstance(n, LoraNode)]
    merge_nodes = [n for n in active_nodes if isinstance(n, MergeNode)]

    if not model_nodes:
        _add_error(
            issues,
            errors,
            "missing_model_inputs",
            "Recipe must include at least one checkpoint model input node.",
        )

    from app.engine.methods.registry import METHOD_REGISTRY

    for mnode in merge_nodes:
        if not mnode.inputs:
            _add_error(
                issues,
                errors,
                "empty_merge_inputs",
                f"Merge node '{mnode.id}' has no inputs.",
                mnode.id,
            )

        seen_inputs: set[str] = set()
        reported_dups: set[str] = set()
        for inp_id in mnode.inputs:
            if inp_id not in by_id:
                _add_error(
                    issues,
                    errors,
                    "dangling_input_ref",
                    f"Merge node '{mnode.id}' references missing input node '{inp_id}'.",
                    mnode.id,
                )
            if inp_id in seen_inputs and inp_id not in reported_dups:
                reported_dups.add(inp_id)
                _add_error(
                    issues,
                    errors,
                    "duplicate_merge_input",
                    f"Merge node '{mnode.id}' connects input '{inp_id}' more than once.",
                    mnode.id,
                )
            seen_inputs.add(inp_id)

        for ov in mnode.schedule.regex_overrides:
            try:
                re.compile(ov.pattern)
            except re.error as exc:
                _add_error(
                    issues,
                    errors,
                    "invalid_regex_override",
                    (
                        f"Merge node '{mnode.id}' has invalid regex override "
                        f"'{ov.pattern}': {exc}"
                    ),
                    mnode.id,
                )

        spec = METHOD_REGISTRY.get(mnode.method)
        if spec is None:
            _add_error(
                issues,
                errors,
                "unknown_method",
                f"Merge node '{mnode.id}' uses unknown merge method '{mnode.method}'.",
                mnode.id,
            )
            continue

        if len(mnode.inputs) < spec.min_inputs:
            _add_error(
                issues,
                errors,
                "insufficient_inputs",
                (
                    f"Merge node '{mnode.id}' ({spec.name}) requires at least "
                    f"{spec.min_inputs} inputs, got {len(mnode.inputs)}."
                ),
                mnode.id,
            )
        if spec.max_inputs is not None and len(mnode.inputs) > spec.max_inputs:
            _add_error(
                issues,
                errors,
                "too_many_inputs",
                (
                    f"Merge node '{mnode.id}' ({spec.name}) accepts at most "
                    f"{spec.max_inputs} inputs, got {len(mnode.inputs)}."
                ),
                mnode.id,
            )

        if mnode.method == "balance_attention":
            for inp_id in mnode.inputs:
                inp_node = by_id.get(inp_id)
                if isinstance(inp_node, MergeNode):
                    _add_error(
                        issues,
                        errors,
                        "balance_attention_requires_model_nodes",
                        (
                            f"Balance Attention node '{mnode.id}' requires direct checkpoint "
                            f"inputs for joint Q/K/V/O head alignment; upstream merge "
                            f"'{inp_id}' is not supported."
                        ),
                        mnode.id,
                    )

        if mnode.method == "lora_merge":
            if len(mnode.inputs) >= 1:
                first_node = by_id.get(mnode.inputs[0])
                if isinstance(first_node, LoraNode):
                    _add_error(
                        issues,
                        errors,
                        "invalid_lora_merge_inputs",
                        (
                            f"LoRA fold node '{mnode.id}' first input must be a base checkpoint "
                            "or merge node, not an adapter."
                        ),
                        mnode.id,
                    )
            for inp_id in mnode.inputs[1:]:
                adapter_node = by_id.get(inp_id)
                if adapter_node is not None and not isinstance(adapter_node, LoraNode):
                    _add_error(
                        issues,
                        errors,
                        "invalid_lora_merge_inputs",
                        (
                            f"LoRA fold node '{mnode.id}' input '{inp_id}' "
                            "must be a LoRA/LoHa/LoKr/DoRA adapter."
                        ),
                        mnode.id,
                    )
        else:
            for inp_id in mnode.inputs:
                inp_node = by_id.get(inp_id)
                if isinstance(inp_node, LoraNode):
                    _add_error(
                        issues,
                        errors,
                        "adapter_in_checkpoint_merge",
                        (
                            f"Adapter node '{inp_id}' cannot be fed directly into '{spec.name}'. "
                            "Switch to 'LoRA / Adapter Fold' or chain a LoRA fold node in DAG mode."
                        ),
                        mnode.id,
                    )

    return model_nodes, lora_nodes, merge_nodes


def _is_path_within_roots(raw_path: str, allowed_roots: list[Path] | None) -> bool:
    if allowed_roots is None:
        return True
    try:
        candidate = Path(raw_path).expanduser().resolve()
    except OSError:
        return False
    for root in allowed_roots:
        resolved_root = root.expanduser().resolve()
        if candidate == resolved_root or resolved_root in candidate.parents:
            return True
    return False


def validate_recipe(
    recipe: RecipeDocument,
    *,
    allowed_roots: list[Path] | None = None,
) -> CompatibilityReport:
    """Validate a `RecipeDocument` strictly via header inspection (zero payload loads)."""
    issues: list[CompatibilityIssue] = []
    errors: list[str] = []
    warnings: list[str] = []

    profile = maybe_profile(recipe.architecture_id)
    if profile is None:
        _add_error(
            issues,
            errors,
            "unknown_architecture",
            f"Unknown recipe architecture_id: '{recipe.architecture_id}'.",
        )

    model_nodes, lora_nodes, merge_nodes = _check_graph_integrity(recipe, issues, errors)

    if profile is not None and profile.family == "anima" and recipe.output.dtype == "fp16":
        _add_warning(
            issues,
            warnings,
            "anima_fp16_risk",
            (
                "Anima DiT checkpoints risk GELU overflow and NaNs in FP16; "
                "BF16 output precision is strongly recommended."
            ),
        )

    if recipe.safety.heal_nonfinite:
        _add_warning(
            issues,
            warnings,
            "heal_nonfinite_enabled",
            (
                "Non-finite (NaN/Inf) healing is enabled; invalid merged elements will be "
                "replaced with base values and clamped instead of aborting."
            ),
        )

    if recipe.safety.override_protected_keys:
        _add_warning(
            issues,
            warnings,
            "override_protected_keys",
            "Protected keys override is enabled; critical layers will be merged.",
        )

    if (
        profile is not None
        and profile.family == "anima"
        and not recipe.safety.preserve_base_llm_adapter
    ):
        _add_warning(
            issues,
            warnings,
            "llm_adapter_merge_enabled",
            "Preserve Base LLM Adapter is disabled; Anima llm_adapter weights will be merged.",
        )

    if (
        profile is not None
        and profile.family in {"anima", "flux", "moss_image"}
        and recipe.output.dit_transformer_mode == "omit"
    ):
        _add_warning(
            issues,
            warnings,
            "dit_transformer_omitted",
            (
                "DiT Transformer mode is set to 'omit'; transformer block tensors will be "
                "omitted from the output file."
            ),
        )

    if recipe.output.output_prefix_mode != "auto":
        _add_warning(
            issues,
            warnings,
            "output_prefix_override",
            f"Output key prefix override active: '{recipe.output.output_prefix_mode}'.",
        )

    checkpoint_inspections: list[tuple[ModelNode, ModelInspectionResult]] = []

    for node in model_nodes:
        if not node.path or not node.path.strip():
            _add_error(
                issues,
                errors,
                "empty_model_path",
                f"Model node '{node.id}' has an empty file path.",
                node.id,
            )
            continue
        if not _is_path_within_roots(node.path, allowed_roots):
            _add_error(
                issues,
                errors,
                "path_outside_allowed_roots",
                (
                    f"Model '{_node_display_name(node)}' path is outside configured "
                    "model roots and output directory."
                ),
                node.id,
            )
            continue
        info = inspect_model(node.path)
        checkpoint_inspections.append((node, info))

        if info.file_format == "pickle":
            _add_error(
                issues,
                errors,
                "pickle_blocked",
                f"Model '{_node_display_name(node)}' uses forbidden pickle format: {info.filename}",
                node.id,
            )
            continue

        if not info.is_valid:
            code = "corrupt_gguf" if info.file_format == "gguf" else "invalid_model"
            _add_error(
                issues,
                errors,
                code,
                f"Model '{_node_display_name(node)}' failed header validation: "
                f"{info.error or info.filename}",
                node.id,
            )
            continue

        if info.model_kind != "checkpoint":
            _add_error(
                issues,
                errors,
                "invalid_model_kind",
                (
                    f"Model '{_node_display_name(node)}' is classified as "
                    f"'{info.model_kind}', not a mergeable checkpoint."
                ),
                node.id,
            )
            continue

        if info.sharded and len(info.shard_paths) > 1:
            _add_error(
                issues,
                errors,
                "sharded_checkpoint_unsupported",
                (
                    f"Model '{_node_display_name(node)}' is split across "
                    f"{len(info.shard_paths)} shards; consolidate into a single .safetensors "
                    "file before streaming merge."
                ),
                node.id,
            )

        if info.file_format == "gguf":
            _add_error(
                issues,
                errors,
                "gguf_blocked",
                (
                    f"Model '{_node_display_name(node)}' is GGUF quantized; direct GGUF "
                    "streaming merge is not supported yet. Convert to .safetensors first."
                ),
                node.id,
            )

        if "rescaled_fp16" in info.variants:
            if not recipe.safety.allow_rescaled_fp16:
                _add_error(
                    issues,
                    errors,
                    "rescaled_fp16_blocked",
                    (
                        f"Model '{_node_display_name(node)}' is flagged as rescaled FP16; enable "
                        "Allow Rescaled FP16 in Safety Locks to proceed."
                    ),
                    node.id,
                )
            else:
                _add_warning(
                    issues,
                    warnings,
                    "rescaled_fp16_allowed",
                    (
                        f"Model '{_node_display_name(node)}' uses rescaled FP16 "
                        "(explicitly acknowledged)."
                    ),
                    node.id,
                )

        if "int8_convrot" in info.variants:
            _add_error(
                issues,
                errors,
                "int8_convrot_blocked",
                (
                    f"Model '{_node_display_name(node)}' uses INT8 ConvRot quantization; "
                    "INT8 ConvRot dequantization is not implemented in the streaming merger yet."
                ),
                node.id,
            )

        if "fp8_quantized" in info.variants or bool(set(info.dtypes) & _FP8_DTYPES):
            _add_warning(
                issues,
                warnings,
                "fp8_upcast",
                (
                    f"Model '{_node_display_name(node)}' contains FP8 tensors "
                    "that will be upcast to FP32."
                ),
                node.id,
            )

    valid_loras: list[tuple[LoraNode, ModelInspectionResult]] = []
    for lnode in lora_nodes:
        if not lnode.path or not lnode.path.strip():
            _add_error(
                issues,
                errors,
                "empty_lora_path",
                f"Adapter node '{lnode.id}' has an empty file path.",
                lnode.id,
            )
            continue
        if not _is_path_within_roots(lnode.path, allowed_roots):
            _add_error(
                issues,
                errors,
                "path_outside_allowed_roots",
                (
                    f"Adapter '{_node_display_name(lnode)}' path is outside configured "
                    "model roots and output directory."
                ),
                lnode.id,
            )
            continue
        linfo = inspect_model(lnode.path)
        if linfo.file_format == "pickle":
            _add_error(
                issues,
                errors,
                "pickle_blocked",
                (
                    f"Adapter '{_node_display_name(lnode)}' uses forbidden pickle "
                    f"format: {linfo.filename}"
                ),
                lnode.id,
            )
        elif not linfo.is_valid:
            _add_error(
                issues,
                errors,
                "invalid_adapter",
                f"Adapter '{_node_display_name(lnode)}' failed header validation: {linfo.error}",
                lnode.id,
            )
        elif linfo.model_kind != "adapter":
            _add_error(
                issues,
                errors,
                "not_an_adapter",
                (
                    f"Adapter '{_node_display_name(lnode)}' is not a recognized "
                    "LoRA/LoHa/LoKr/DoRA file."
                ),
                lnode.id,
            )
        else:
            valid_loras.append((lnode, linfo))
            if (
                profile is not None
                and linfo.architecture_id is not None
                and linfo.architecture_id != profile.id
            ):
                if profile.family == "anima" and linfo.family == "anima":
                    src_blocks = linfo.block_count or "?"
                    dst_blocks = profile.expected_block_count
                    _add_warning(
                        issues,
                        warnings,
                        "anima_depth_mapping",
                        (
                            f"Adapter '{_node_display_name(lnode)}' ({src_blocks} blocks) will be "
                            f"depth-mapped onto '{profile.id}' ({dst_blocks} blocks) using "
                            f"'{lnode.depth_strategy}' strategy."
                        ),
                        lnode.id,
                    )
                else:
                    _add_warning(
                        issues,
                        warnings,
                        "adapter_architecture_mismatch",
                        (
                            f"Adapter '{_node_display_name(lnode)}' appears targeted at "
                            f"'{linfo.architecture_id}' rather than '{profile.id}'."
                        ),
                        lnode.id,
                    )

    valid_ckpts = [
        (node, info)
        for node, info in checkpoint_inspections
        if info.is_valid and info.file_format == "safetensors" and info.model_kind == "checkpoint"
    ]

    for node, info in valid_ckpts:
        if profile is not None and info.family is not None and info.family != profile.family:
            _add_error(
                issues,
                errors,
                "cross_family_mismatch",
                (
                    f"Model '{_node_display_name(node)}' family '{info.family}' does not match "
                    f"recipe family '{profile.family}'."
                ),
                node.id,
            )
        elif (
            profile is not None
            and info.architecture_id is not None
            and info.architecture_id != profile.id
        ):
            code = (
                "cross_size_anima_mismatch"
                if profile.family == "anima" and info.family == "anima"
                else "architecture_mismatch"
            )
            _add_error(
                issues,
                errors,
                code,
                (
                    f"Model '{_node_display_name(node)}' architecture "
                    f"'{info.architecture_id}' does not match recipe "
                    f"architecture '{profile.id}'."
                ),
                node.id,
            )

    if len(valid_ckpts) >= 2:
        families = {info.family for _n, info in valid_ckpts if info.family is not None}
        if len(families) > 1:
            _add_error(
                issues,
                errors,
                "cross_family_mismatch",
                f"Checkpoints span incompatible architecture families: {sorted(families)}.",
            )

        arch_ids = {
            info.architecture_id for _n, info in valid_ckpts if info.architecture_id is not None
        }
        if len(arch_ids) > 1 and len(families) <= 1:
            code = "cross_size_anima_mismatch" if families == {"anima"} else "architecture_mismatch"
            _add_error(
                issues,
                errors,
                code,
                f"Checkpoints span incompatible architecture variants: {sorted(arch_ids)}.",
            )

        pred_types = {
            info.prediction_type
            for _n, info in valid_ckpts
            if info.prediction_type != "unknown"
        }
        if "epsilon" in pred_types and "v_prediction" in pred_types:
            _add_error(
                issues,
                errors,
                "prediction_type_mismatch",
                (
                    "Cannot mix epsilon-prediction and v-prediction checkpoints; "
                    "blending incompatible noise objectives produces corrupted outputs."
                ),
            )

        has_pony = any("Pony" in info.lineage_indicators for _n, info in valid_ckpts)
        has_illustrious = any("Illustrious" in info.lineage_indicators for _n, info in valid_ckpts)
        if (
            has_pony
            and has_illustrious
            and not _are_text_encoders_isolated(profile, merge_nodes)
        ):
            _add_warning(
                issues,
                warnings,
                "lineage_tag_interference",
                (
                    "Detected Pony + Illustrious checkpoints with blended text encoders; "
                    "consider setting CLIP-L and OpenCLIP-G Component Overrides to 0.00 "
                    "to preserve tag/prompt coherence."
                ),
            )

        inspections_only = [info for _n, info in valid_ckpts]
        qkv_mismatch = _has_qkv_converter_mismatch(inspections_only)
        if qkv_mismatch:
            _add_error(
                issues,
                errors,
                "qkv_layout_mismatch",
                (
                    "Cannot mix fused and unfused QKV checkpoints; automatic QKV layout "
                    "conversion is not implemented in the streaming engine yet."
                ),
            )

        from app.engine.prefix_remap import build_prefix_alignment, format_prefix_label

        raw_shape_maps = [(node, _read_shapes_for_checkpoint(info)) for node, info in valid_ckpts]
        anchor_node, anchor_shapes = raw_shape_maps[0]
        anchor_keys = set(anchor_shapes.keys())

        aligned_shape_maps: list[tuple[ModelNode, dict[str, list[int]]]] = [
            (anchor_node, anchor_shapes)
        ]
        for other_node, other_shapes in raw_shape_maps[1:]:
            alignment = build_prefix_alignment(anchor_keys, other_shapes.keys())
            if alignment.remapped:
                other_name = _node_display_name(other_node)
                _add_warning(
                    issues,
                    warnings,
                    "prefix_remap_active",
                    (
                        f"Auto-aligning key prefix for '{other_name}' "
                        f"({format_prefix_label(alignment.source_prefix)} -> "
                        f"{format_prefix_label(alignment.canonical_prefix)}, "
                        f"{alignment.mapped_overlap}/{len(anchor_keys)} keys aligned)."
                    ),
                    other_node.id,
                )
                remapped_shapes: dict[str, list[int]] = {}
                used_sources: set[str] = set()
                for ck, sk in alignment.canonical_to_source.items():
                    remapped_shapes[ck] = other_shapes[sk]
                    used_sources.add(sk)
                for sk, shp in other_shapes.items():
                    if sk not in used_sources:
                        remapped_shapes[sk] = shp
                aligned_shape_maps.append((other_node, remapped_shapes))
            else:
                aligned_shape_maps.append((other_node, other_shapes))

        all_keys: set[str] = set()
        for _n, smap in aligned_shape_maps:
            all_keys.update(smap.keys())

        common_keys = set(aligned_shape_maps[0][1].keys())
        for _n, smap in aligned_shape_maps[1:]:
            common_keys &= set(smap.keys())

        if not common_keys and not qkv_mismatch:
            _add_error(
                issues,
                errors,
                "zero_overlapping_keys",
                "Selected checkpoints share 0 overlapping tensor keys even after prefix alignment.",
            )
        else:
            unmatched = sorted(all_keys - common_keys)
            if unmatched and not qkv_mismatch:
                sample = ", ".join(unmatched[:3])
                _add_warning(
                    issues,
                    warnings,
                    "unmatched_keys",
                    f"{len(unmatched)} key(s) are not shared by all checkpoints (e.g. {sample}).",
                )

        mismatched_shapes: list[str] = []
        for key in sorted(common_keys):
            first_shape = aligned_shape_maps[0][1][key]
            for _node, smap in aligned_shape_maps[1:]:
                if smap[key] != first_shape:
                    mismatched_shapes.append(f"{key} ({first_shape} vs {smap[key]})")
                    break
        if mismatched_shapes:
            sample = "; ".join(mismatched_shapes[:3])
            _add_error(
                issues,
                errors,
                "tensor_shape_mismatch",
                f"Tensor shape mismatch across checkpoints: {sample}.",
            )

    if profile is not None and valid_ckpts:
        known_patterns = (
            [re.compile(c.pattern) for c in profile.components]
            + [re.compile(b.pattern) for b in profile.blocks]
            + [re.compile(r.pattern) for r in profile.protected_keys]
        )
        has_unmatched_warn = any(i.code == "unmatched_keys" for i in issues)
        if not has_unmatched_warn:
            first_shapes = _read_shapes_for_checkpoint(valid_ckpts[0][1])
            orphan = [k for k in first_shapes if not any(rx.search(k) for rx in known_patterns)]
            if orphan:
                _add_warning(
                    issues,
                    warnings,
                    "unmatched_keys",
                    f"{len(orphan)} key(s) do not match profile '{profile.id}' definitions.",
                )


    if valid_loras and valid_ckpts:
        from app.engine.methods.tier1_adapters import validate_adapter_compatibility

        anchor_shapes = _read_shapes_for_checkpoint(valid_ckpts[0][1])
        for lnode, _linfo in valid_loras:
            matched_cnt, shape_err = validate_adapter_compatibility(
                lnode.path,
                anchor_shapes,
                depth_strategy=lnode.depth_strategy,
                target_components=lnode.target_components,
                profile=profile,
            )
            if shape_err is not None:
                _add_error(
                    issues,
                    errors,
                    "adapter_shape_mismatch",
                    f"Adapter '{_node_display_name(lnode)}' shape mismatch: {shape_err}.",
                    lnode.id,
                )
            elif matched_cnt == 0:
                _add_warning(
                    issues,
                    warnings,
                    "adapter_no_matching_keys",
                    (
                        f"Adapter '{_node_display_name(lnode)}' matched 0 keys against "
                        f"'{_node_display_name(valid_ckpts[0][0])}' "
                        "(check target architecture and Target Components)."
                    ),
                    lnode.id,
                )

    if (
        recipe.output.replacement_vae_path
        and recipe.output.replacement_vae_path.strip()
        and valid_ckpts
    ):
        if not _is_path_within_roots(recipe.output.replacement_vae_path, allowed_roots):
            _add_error(
                issues,
                errors,
                "path_outside_allowed_roots",
                "Replacement VAE path is outside configured model roots and output directory.",
            )
        else:
            from app.engine.vae import validate_replacement_vae

            vae_res = validate_replacement_vae(
                recipe.output.replacement_vae_path,
                valid_ckpts[0][0].path,
                architecture_id=recipe.architecture_id,
                allow_cosine_override=recipe.output.allow_vae_cosine_override,
            )
            if not vae_res.valid:
                _add_error(
                    issues,
                    errors,
                    vae_res.error_code or "vae_invalid",
                    vae_res.message,
                )
            elif vae_res.warning:
                _add_warning(
                    issues,
                    warnings,
                    vae_res.warning_code or "vae_warning",
                    vae_res.warning,
                )

    if recipe.output.output_prefix_mode != "auto" and valid_ckpts:
        from app.engine.prefix_remap import rewrite_output_key

        anchor_shapes_for_prefix = _read_shapes_for_checkpoint(valid_ckpts[0][1])
        seen_rewritten: dict[str, str] = {}
        for orig_k in anchor_shapes_for_prefix:
            if recipe.output.strip_ema and orig_k.startswith("model_ema."):
                continue
            rewritten = rewrite_output_key(orig_k, recipe.output.output_prefix_mode)
            prev_k = seen_rewritten.get(rewritten)
            if prev_k is not None and prev_k != orig_k:
                _add_error(
                    issues,
                    errors,
                    "output_prefix_collision",
                    (
                        f"Output prefix mode '{recipe.output.output_prefix_mode}' causes "
                        f"duplicate key collision '{rewritten}' (from '{prev_k}' and '{orig_k}')."
                    ),
                )
                break
            seen_rewritten[rewritten] = orig_k

    status = "blocked" if errors else ("warning" if warnings else "ok")
    return CompatibilityReport(
        status=status,
        architecture_id=recipe.architecture_id,
        errors=errors,
        warnings=warnings,
        issues=issues,
    )
