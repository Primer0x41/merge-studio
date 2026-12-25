"""DAG recipe compiler converting `RecipeDocument` <-> `sd_mecha` graph and `.mecha` text."""

from __future__ import annotations

import base64
import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import sd_mecha
from sd_mecha.extensions import model_configs

from app.engine.methods import get_mecha_method, get_method_spec, tier1_core
from app.engine.methods.tier1_adapters import (
    LazyAdapterDeltaMapping,
    register_adapter_reader,
    unregister_adapter_reader,
)
from app.engine.methods.tier2_spectral import (
    LazyAttentionAlignmentCache,
    register_attention_alignment,
    unregister_attention_alignment,
)
from app.engine.prefix_remap import (
    LazyPrefixRemappedReader,
    build_prefix_alignment,
    ms_prefix_remap,
    register_prefix_reader,
    unregister_prefix_reader,
)
from app.engine.schedules import resolve_schedule_map
from app.registry import get_profile
from app.registry.detector import read_checkpoint_headers
from app.registry.mecha_bridge import (
    ensure_mecha_config,
    mecha_config_id,
    unregister_header_config,
)
from app.schemas.diagnostics import KeyPlanEntry
from app.schemas.recipe import LoraNode, MergeNode, ModelNode, RecipeDocument, RecipeNode

_MERGESTUDIO_COMMENT_PREFIX = "# mergestudio_recipe: "


@dataclass
class CompiledRecipe:
    """Executable `sd_mecha` recipe graph with resolved key schedules and cleanup handles."""

    graph: sd_mecha.RecipeNode
    model_config: model_configs.ModelConfig
    target_keys: list[str]
    target_shapes: dict[str, tuple[int, ...]]
    target_dtypes: dict[str, str]
    key_plans: dict[str, list[KeyPlanEntry]]
    mecha_text: str
    adapter_handles: list[tuple[str, LazyAdapterDeltaMapping]] = field(default_factory=list)
    alignment_handles: list[tuple[str, LazyAttentionAlignmentCache]] = field(default_factory=list)
    prefix_handles: list[tuple[str, LazyPrefixRemappedReader]] = field(default_factory=list)
    ephemeral_config_id: str | None = None
    anchor_path: str | None = None
    anchor_metadata: dict[str, str] = field(default_factory=dict)

    def close(self) -> None:
        for reader_id, handle in self.adapter_handles:
            unregister_adapter_reader(reader_id)
            handle.close()
        self.adapter_handles.clear()
        for alignment_id, cache in self.alignment_handles:
            unregister_attention_alignment(alignment_id)
            cache.close()
        self.alignment_handles.clear()
        for prefix_id, preader in self.prefix_handles:
            unregister_prefix_reader(prefix_id)
            preader.close()
        self.prefix_handles.clear()
        if self.ephemeral_config_id is not None:
            unregister_header_config(self.ephemeral_config_id)
            self.ephemeral_config_id = None


def _reachable_topological_sort(nodes: list[RecipeNode], output_node_id: str) -> list[RecipeNode]:
    by_id: dict[str, RecipeNode] = {n.id: n for n in nodes}
    if output_node_id not in by_id:
        raise ValueError(f"Output node '{output_node_id}' not found in recipe.")

    visiting: set[str] = set()
    visited: set[str] = set()
    ordered: list[RecipeNode] = []

    def _visit(node_id: str) -> None:
        if node_id in visited:
            return
        if node_id in visiting:
            raise ValueError(f"Cycle detected in recipe graph involving node '{node_id}'.")
        visiting.add(node_id)
        node = by_id[node_id]
        if isinstance(node, MergeNode):
            for inp_id in node.inputs:
                if inp_id not in by_id:
                    raise ValueError(
                        f"Merge node '{node.id}' references missing input node '{inp_id}'."
                    )
                _visit(inp_id)
        visiting.remove(node_id)
        visited.add(node_id)
        ordered.append(node)

    _visit(output_node_id)
    return ordered


def _collect_target_headers(
    nodes: list[RecipeNode],
) -> tuple[
    list[str],
    dict[str, tuple[int, ...]],
    dict[str, str],
    dict[str, dict[str, Any]],
    dict[str, dict[str, str]],
    str,
    dict[str, str],
]:
    """Read anchor headers and detect any secondary checkpoints needing prefix remapping."""
    model_nodes = [n for n in nodes if isinstance(n, ModelNode)]
    if not model_nodes:
        raise ValueError("Recipe must include at least one ModelNode.")

    anchor_node = model_nodes[0]
    anchor_tensors, anchor_meta, _bytes = read_checkpoint_headers(Path(anchor_node.path))
    merged_tensors: dict[str, dict[str, Any]] = dict(anchor_tensors)
    anchor_keys = list(anchor_tensors.keys())
    remap_tables: dict[str, dict[str, str]] = {}

    for mnode in model_nodes[1:]:
        tensors, _m, _b = read_checkpoint_headers(Path(mnode.path))
        alignment = build_prefix_alignment(anchor_keys, tensors.keys())
        if alignment.remapped:
            remap_tables[mnode.id] = alignment.canonical_to_source
        else:
            for k, v in tensors.items():
                if k not in merged_tensors:
                    merged_tensors[k] = v

    target_keys = list(merged_tensors.keys())
    target_shapes: dict[str, tuple[int, ...]] = {
        k: tuple(int(d) for d in v["shape"]) for k, v in merged_tensors.items()
    }
    target_dtypes: dict[str, str] = {k: str(v["dtype"]) for k, v in merged_tensors.items()}
    return (
        target_keys,
        target_shapes,
        target_dtypes,
        merged_tensors,
        remap_tables,
        anchor_node.path,
        anchor_meta,
    )


def _sanitize_params(method_id: str, raw_params: dict[str, Any]) -> dict[str, Any]:
    spec = get_method_spec(method_id)
    allowed = {p.name: p for p in spec.params}
    kwargs: dict[str, Any] = {}
    for key, val in raw_params.items():
        if key not in allowed:
            continue
        p = allowed[key]
        if p.type == "float":
            kwargs[key] = float(val)
        elif p.type == "int":
            kwargs[key] = int(val)
        elif p.type == "bool":
            kwargs[key] = bool(val)
        else:
            kwargs[key] = str(val)
    return kwargs


def _resolve_per_model_arrays(
    merge_node: MergeNode,
    node_defs: dict[str, RecipeNode],
) -> tuple[list[float], list[float | None]]:
    """Resolve per-task-model `(weights, densities)` for `merge_node.inputs[1:]`."""
    weights: list[float] = []
    densities: list[float | None] = []
    for inp_id in merge_node.inputs[1:]:
        inp_def = node_defs.get(inp_id)
        if inp_id in merge_node.input_weights:
            w = float(merge_node.input_weights[inp_id])
        elif isinstance(inp_def, ModelNode):
            w = float(inp_def.weight)
        else:
            w = 1.0
        weights.append(w)

        if inp_id in merge_node.input_densities:
            d: float | None = float(merge_node.input_densities[inp_id])
        elif isinstance(inp_def, ModelNode) and inp_def.density is not None:
            d = float(inp_def.density)
        else:
            d = None
        densities.append(d)
    return weights, densities


def _serialize_recipe_comment(recipe: RecipeDocument) -> str:
    payload = recipe.model_dump_json().encode("utf-8")
    encoded = base64.b64encode(payload).decode("ascii")
    return f"{_MERGESTUDIO_COMMENT_PREFIX}{encoded}"


def _build_mecha_text(
    recipe: RecipeDocument,
    ordered_nodes: list[RecipeNode],
    graph: sd_mecha.RecipeNode,
    has_ephemeral_handles: bool,
    *,
    ephemeral_config_id: str | None = None,
    canonical_config_id: str | None = None,
) -> str:
    base_text: str | None = None
    if not has_ephemeral_handles:
        try:
            base_text = sd_mecha.serialize(graph, finalize=False)
            if ephemeral_config_id and canonical_config_id:
                base_text = base_text.replace(ephemeral_config_id, canonical_config_id)
        except Exception:
            base_text = None

    if base_text is None:
        ver = sd_mecha.serialization.MECHA_FORMAT_VERSION
        lines = [sd_mecha.serialization.get_version_header(ver)]
        node_idx: dict[str, int] = {}
        for node in ordered_nodes:
            if isinstance(node, ModelNode):
                escaped = node.path.replace("\\", "\\\\").replace('"', '\\"')
                lines.append(f'model "{escaped}"')
                node_idx[node.id] = len(node_idx)
            elif isinstance(node, LoraNode):
                escaped = node.path.replace("\\", "\\\\").replace('"', '\\"')
                lines.append(f'model "{escaped}" merge_space="delta"')
                node_idx[node.id] = len(node_idx)
            elif isinstance(node, MergeNode):
                refs = " ".join(f"&{node_idx[i]}" for i in node.inputs)
                alpha_val = node.schedule.default_alpha
                lines.append(f'merge "ms_{node.method}" {refs} alpha={alpha_val}')
                node_idx[node.id] = len(node_idx)
        base_text = "\n".join(lines)

    header_comment = _serialize_recipe_comment(recipe)
    raw_lines = base_text.splitlines()
    return "\n".join([raw_lines[0], header_comment, *raw_lines[1:]])


def compile_recipe(recipe: RecipeDocument) -> CompiledRecipe:
    """Compile a `RecipeDocument` DAG into an executable `sd_mecha` graph."""
    profile = get_profile(recipe.architecture_id)
    ordered_nodes = _reachable_topological_sort(recipe.nodes, recipe.output_node_id)
    (
        target_keys,
        target_shapes,
        target_dtypes,
        merged_headers,
        remap_tables,
        anchor_path,
        anchor_metadata,
    ) = _collect_target_headers(ordered_nodes)

    canonical_id = mecha_config_id(recipe.architecture_id)
    ensure_mecha_config(
        recipe.architecture_id,
        header_tensors=merged_headers,
        identifier=canonical_id,
        use_builtin=False,
        force_replace=True,
    )
    ephemeral_id = f"{recipe.architecture_id}-ms{uuid.uuid4().hex[:10]}"
    model_cfg = ensure_mecha_config(
        recipe.architecture_id,
        header_tensors=merged_headers,
        identifier=ephemeral_id,
        use_builtin=False,
        force_replace=True,
    )

    compiled_nodes: dict[str, Any] = {}
    node_defs: dict[str, RecipeNode] = {n.id: n for n in ordered_nodes}
    key_plans: dict[str, list[KeyPlanEntry]] = {}
    adapter_handles: list[tuple[str, LazyAdapterDeltaMapping]] = []
    alignment_handles: list[tuple[str, LazyAttentionAlignmentCache]] = []
    prefix_handles: list[tuple[str, LazyPrefixRemappedReader]] = []
    adapter_refs: dict[str, tuple[str, LoraNode]] = {}
    anchor_compiled_node: Any = None

    def _cleanup_all() -> None:
        for reader_id, handle in adapter_handles:
            unregister_adapter_reader(reader_id)
            handle.close()
        for alignment_id, cache in alignment_handles:
            unregister_attention_alignment(alignment_id)
            cache.close()
        for prefix_id, preader in prefix_handles:
            unregister_prefix_reader(prefix_id)
            preader.close()
        unregister_header_config(ephemeral_id)

    try:
        for node in ordered_nodes:
            if isinstance(node, ModelNode):
                if node.id in remap_tables and anchor_compiled_node is not None:
                    prefix_id = f"prefix_{uuid.uuid4().hex}"
                    preader = LazyPrefixRemappedReader(node.path, remap_tables[node.id])
                    register_prefix_reader(prefix_id, preader)
                    prefix_handles.append((prefix_id, preader))
                    compiled_nodes[node.id] = ms_prefix_remap(
                        anchor_compiled_node,
                        reader_id=prefix_id,
                    )
                else:
                    m_node = sd_mecha.model(Path(node.path), config=model_cfg)
                    compiled_nodes[node.id] = m_node
                    if anchor_compiled_node is None:
                        anchor_compiled_node = m_node
            elif isinstance(node, LoraNode):
                reader_id = f"adapter_{uuid.uuid4().hex}"
                adapter_map = LazyAdapterDeltaMapping(
                    node.path,
                    target_keys,
                    target_shapes=target_shapes,
                    weight=node.weight,
                    depth_strategy=node.depth_strategy,
                    target_components=node.target_components,
                    profile=profile,
                )
                register_adapter_reader(reader_id, adapter_map)
                adapter_handles.append((reader_id, adapter_map))
                adapter_refs[node.id] = (reader_id, node)
                compiled_nodes[node.id] = None
            elif isinstance(node, MergeNode):
                spec = get_method_spec(node.method)
                if len(node.inputs) < spec.min_inputs:
                    raise ValueError(
                        f"Merge node '{node.id}' ({node.method}) requires at least "
                        f"{spec.min_inputs} inputs, got {len(node.inputs)}."
                    )
                if spec.max_inputs is not None and len(node.inputs) > spec.max_inputs:
                    raise ValueError(
                        f"Merge node '{node.id}' ({node.method}) accepts at most "
                        f"{spec.max_inputs} inputs, got {len(node.inputs)}."
                    )

                plan = resolve_schedule_map(
                    target_keys,
                    profile,
                    node.schedule,
                    override_protected_keys=recipe.safety.override_protected_keys,
                    preserve_base_llm_adapter=recipe.safety.preserve_base_llm_adapter,
                )
                key_plans[node.id] = plan
                alpha_map = {entry.key: float(entry.alpha) for entry in plan}
                alpha_node = sd_mecha.literal(
                    alpha_map,
                    config=model_cfg,
                    merge_space="param",
                )

                extra_kwargs = _sanitize_params(node.method, node.params)

                if node.method == "lora_merge":
                    base_inp_def = node_defs[node.inputs[0]]
                    if isinstance(base_inp_def, LoraNode):
                        raise ValueError(
                            f"lora_merge node '{node.id}' first input must be a checkpoint/merge."
                        )
                    mecha_fn = get_mecha_method("lora_merge")
                    current_node = compiled_nodes[node.inputs[0]]
                    for lora_inp_id in node.inputs[1:]:
                        lora_inp_def = node_defs[lora_inp_id]
                        if not isinstance(lora_inp_def, LoraNode):
                            raise ValueError(
                                f"lora_merge node '{node.id}' input '{lora_inp_id}' "
                                "must be a LoraNode."
                            )
                        reader_id, lora_node = adapter_refs[lora_inp_def.id]
                        current_node = mecha_fn(
                            current_node,
                            adapter_path=lora_node.path,
                            weight=float(lora_node.weight),
                            alpha=alpha_node,
                            reader_id=reader_id,
                        )
                    compiled_nodes[node.id] = current_node
                else:
                    for inp_id in node.inputs:
                        if isinstance(node_defs[inp_id], LoraNode):
                            raise ValueError(
                                f"Adapter node '{inp_id}' cannot be connected to '{node.method}'."
                            )

                    input_nodes = [compiled_nodes[inp_id] for inp_id in node.inputs]

                    if spec.supports_per_model_weights or spec.supports_per_model_density:
                        weights, densities = _resolve_per_model_arrays(node, node_defs)
                        if spec.supports_per_model_weights and any(w != 1.0 for w in weights):
                            extra_kwargs["weights_json"] = json.dumps(weights)
                        has_custom_d = any(d is not None for d in densities)
                        if spec.supports_per_model_density and has_custom_d:
                            extra_kwargs["densities_json"] = json.dumps(densities)

                    if node.method == "balance_attention":
                        ref_def = node_defs[node.inputs[0]]
                        cand_def = node_defs[node.inputs[1]]
                        if isinstance(ref_def, ModelNode) and isinstance(cand_def, ModelNode):
                            alignment_id = f"attn_{uuid.uuid4().hex}"
                            num_heads = int(extra_kwargs.get("num_heads", 4))
                            cache = LazyAttentionAlignmentCache(
                                ref_def.path,
                                cand_def.path,
                                num_heads=num_heads,
                            )
                            register_attention_alignment(alignment_id, cache)
                            alignment_handles.append((alignment_id, cache))
                            extra_kwargs["alignment_id"] = alignment_id
                        mecha_fn = get_mecha_method("balance_attention")
                        compiled_nodes[node.id] = mecha_fn(
                            *input_nodes,
                            alpha=alpha_node,
                            **extra_kwargs,
                        )
                    elif node.method == "nuslerp" and len(node.inputs) == 3:
                        compiled_nodes[node.id] = tier1_core.ms_nuslerp_task(
                            *input_nodes,
                            alpha=alpha_node,
                            **extra_kwargs,
                        )
                    else:
                        mecha_fn = get_mecha_method(node.method)
                        compiled_nodes[node.id] = mecha_fn(
                            *input_nodes,
                            alpha=alpha_node,
                            **extra_kwargs,
                        )
    except Exception:
        _cleanup_all()
        raise

    if recipe.output_node_id not in compiled_nodes:
        _cleanup_all()
        raise ValueError(f"Output node '{recipe.output_node_id}' not found in compiled graph.")

    root_graph = compiled_nodes[recipe.output_node_id]
    mecha_text = _build_mecha_text(
        recipe,
        ordered_nodes,
        root_graph,
        has_ephemeral_handles=bool(adapter_handles or alignment_handles or prefix_handles),
        ephemeral_config_id=ephemeral_id,
        canonical_config_id=canonical_id,
    )

    return CompiledRecipe(
        graph=root_graph,
        model_config=model_cfg,
        target_keys=target_keys,
        target_shapes=target_shapes,
        target_dtypes=target_dtypes,
        key_plans=key_plans,
        mecha_text=mecha_text,
        adapter_handles=adapter_handles,
        alignment_handles=alignment_handles,
        prefix_handles=prefix_handles,
        ephemeral_config_id=ephemeral_id,
        anchor_path=anchor_path,
        anchor_metadata=anchor_metadata,
    )


def recipe_to_mecha(recipe: RecipeDocument) -> str:
    """Serialize a `RecipeDocument` to lossless `.mecha` text (valid `sd_mecha` syntax)."""
    compiled = compile_recipe(recipe)
    try:
        return compiled.mecha_text
    finally:
        compiled.close()


def mecha_to_recipe(mecha_text: str, *, architecture_id: str | None = None) -> RecipeDocument:
    """Deserialize `.mecha` text back into a canonical `RecipeDocument`."""
    lines = [line.rstrip("\r\n") for line in mecha_text.splitlines()]
    if not lines or not lines[0].startswith("version"):
        raise ValueError("Invalid .mecha format: missing version header on line 1.")

    for line in lines[1:]:
        stripped = line.strip()
        if stripped.startswith(_MERGESTUDIO_COMMENT_PREFIX):
            encoded = stripped[len(_MERGESTUDIO_COMMENT_PREFIX) :].strip()
            raw_json = base64.b64decode(encoded.encode("ascii")).decode("utf-8")
            return RecipeDocument.model_validate(json.loads(raw_json))

    if not architecture_id:
        raise ValueError(
            "Plain .mecha file does not embed MergeStudio metadata; "
            "provide architecture_id explicitly."
        )
    ensure_mecha_config(architecture_id, use_builtin=False)
    _ = sd_mecha.deserialize(mecha_text)
    nodes: list[RecipeNode] = []
    idx_to_id: dict[int, str] = {}
    for line in lines[1:]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("model "):
            rest = stripped[len("model ") :]
            if '"' in rest:
                start = rest.index('"') + 1
                end = rest.index('"', start)
                path = rest[start:end].replace('\\"', '"').replace("\\\\", "\\")
            else:
                path = rest.split()[0]
            node_id = f"model_{len(nodes)}"
            if 'merge_space="delta"' in stripped:
                nodes.append(LoraNode(id=node_id, path=path, weight=1.0))
            else:
                nodes.append(ModelNode(id=node_id, path=path))
            idx_to_id[len(idx_to_id)] = node_id
        elif stripped.startswith("merge "):
            parts = stripped.split()
            method_token = parts[1].strip('"')
            method_id = method_token.removeprefix("ms_")
            inputs: list[str] = []
            alpha_val = 0.5
            for tok in parts[2:]:
                if tok.startswith("&"):
                    inputs.append(idx_to_id[int(tok[1:])])
                elif tok.startswith("alpha=") and not tok[6:].startswith("&"):
                    alpha_val = float(tok[6:])
            node_id = f"merge_{len(nodes)}"
            nodes.append(
                MergeNode(
                    id=node_id,
                    method=method_id,
                    inputs=inputs,
                    schedule={"default_alpha": alpha_val},
                )
            )
            idx_to_id[len(idx_to_id)] = node_id
        else:
            idx_to_id[len(idx_to_id)] = f"aux_{len(idx_to_id)}"

    if not nodes:
        raise ValueError("No recipe nodes found in .mecha text.")
    return RecipeDocument(
        architecture_id=architecture_id,
        nodes=nodes,
        output_node_id=nodes[-1].id,
    )
