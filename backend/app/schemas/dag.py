"""Shared DAG traversal, cycle detection, and anchor resolution for MergeStudio."""

from __future__ import annotations

from collections.abc import Sequence

from app.schemas.recipe import LoraNode, MergeNode, ModelNode, RecipeDocument, RecipeNode


def collect_reachable_nodes_in_topo_order(
    nodes: Sequence[RecipeNode],
    output_node_id: str,
) -> tuple[list[RecipeNode], set[str], list[str]]:
    """Return `(ordered_reachable, reachable_ids, cycle_node_ids)` via deterministic DFS.

    Traverses from `output_node_id` first in input order so `ordered_reachable` is in
    post-order topological execution order (matching `compiler.py`). Any disconnected
    components are also scanned for cycles without polluting `ordered_reachable`.
    """
    by_id: dict[str, RecipeNode] = {n.id: n for n in nodes}
    visiting: set[str] = set()
    visited: set[str] = set()
    reported_cycles: set[str] = set()
    cycle_nodes: list[str] = []
    ordered_reachable: list[RecipeNode] = []

    def _dfs(node_id: str, *, record_order: bool) -> None:
        if node_id in visited:
            return
        if node_id in visiting:
            if node_id not in reported_cycles:
                reported_cycles.add(node_id)
                cycle_nodes.append(node_id)
            return
        node = by_id.get(node_id)
        if node is None:
            return
        visiting.add(node_id)
        if isinstance(node, MergeNode):
            for inp_id in node.inputs:
                if inp_id in by_id:
                    _dfs(inp_id, record_order=record_order)
        visiting.remove(node_id)
        visited.add(node_id)
        if record_order:
            ordered_reachable.append(node)

    if output_node_id in by_id:
        _dfs(output_node_id, record_order=True)

    reachable_ids = {n.id for n in ordered_reachable}

    for node in nodes:
        if node.id not in visited:
            _dfs(node.id, record_order=False)

    return ordered_reachable, reachable_ids, cycle_nodes


def reachable_topological_sort(
    nodes: Sequence[RecipeNode],
    output_node_id: str,
) -> list[RecipeNode]:
    """Return reachable recipe nodes in strict topological post-order or raise `ValueError`."""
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


def resolve_anchor_model(ordered_nodes: Sequence[RecipeNode]) -> ModelNode | None:
    """Return the canonical anchor checkpoint (`ModelNode`) in topological execution order."""
    for node in ordered_nodes:
        if isinstance(node, ModelNode):
            return node
    return None


def reachable_lora_nodes(recipe: RecipeDocument) -> list[LoraNode]:
    """Return reachable `LoraNode`s in topological execution order."""
    ordered, _reachable, _cycles = collect_reachable_nodes_in_topo_order(
        recipe.nodes,
        recipe.output_node_id,
    )
    return [n for n in ordered if isinstance(n, LoraNode)]
