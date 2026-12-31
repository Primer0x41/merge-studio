"""Regression tests covering DAG integrity, anchor parity, math fixes, and API security."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient
from safetensors.numpy import save_file

from app.config import Settings
from app.diagnostics import run_dry_run
from app.engine.compiler import compile_recipe
from app.engine.methods.tier1_adapters import (
    AdapterGroup,
    _check_group_header_shape,
    resolve_adapter_key_groups,
)
from app.engine.methods.tier1_core import clamp_tensor
from app.engine.precision import is_tensor_finite
from app.engine.runner import _heal_nonfinite_tensor, run_merge
from app.main import create_app
from app.registry import get_profile
from app.registry.detector import read_safetensors_header
from app.registry.validator import validate_recipe
from app.schemas.dag import (
    collect_reachable_nodes_in_topo_order,
    reachable_lora_nodes,
    resolve_anchor_model,
)
from app.schemas.recipe import (
    ComputeConfig,
    LoraNode,
    MergeNode,
    ModelNode,
    OutputConfig,
    RecipeDocument,
    RegexOverride,
    WeightSchedule,
)
from tests.fixtures.synth_factory import (
    build_arch_tensors,
    create_adapter_fixtures,
    create_arch_fixture,
)


def _make_settings(tmp_path: Path, model_root: Path) -> Settings:
    return Settings(
        model_roots=[model_root],
        output_dir=tmp_path / "outputs",
        temp_dir=tmp_path / "tmp",
        data_dir=tmp_path / "data",
    )


def test_clamp_tensor_stiffness_contracts_toward_midpoint() -> None:
    a = torch.tensor([-5.0, 0.25, 5.0], dtype=torch.float32)
    b1 = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)
    b2 = torch.tensor([2.0, 2.0, 2.0], dtype=torch.float32)

    out_0 = clamp_tensor(a, b1, b2, alpha=1.0, stiffness=0.0)
    out_half = clamp_tensor(a, b1, b2, alpha=1.0, stiffness=0.5)
    out_full = clamp_tensor(a, b1, b2, alpha=1.0, stiffness=1.0)

    assert torch.allclose(out_0, torch.tensor([0.0, 0.25, 2.0]))
    assert torch.allclose(out_half, torch.tensor([0.5, 0.5, 1.5]))
    assert torch.allclose(out_full, torch.tensor([1.0, 1.0, 1.0]))


def test_dag_anchor_parity_and_reachable_baked_loras(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    net_tensors = build_arch_tensors("anima_2b", seed=10)
    comfy_tensors = {
        k.replace("net.", "model.diffusion_model.", 1): v for k, v in net_tensors.items()
    }
    p_net = models_dir / "task_net.safetensors"
    p_comfy = models_dir / "base_comfy.safetensors"
    models_dir.mkdir(parents=True, exist_ok=True)
    save_file(net_tensors, str(p_net), metadata={"format": "pt"})
    save_file(comfy_tensors, str(p_comfy), metadata={"format": "pt"})
    adapters = create_adapter_fixtures(models_dir)

    recipe = RecipeDocument(
        architecture_id="anima_2b",
        nodes=[
            ModelNode(id="task1", path=str(p_net)),
            ModelNode(id="base", path=str(p_comfy)),
            LoraNode(id="unwired_lora", path=str(adapters["anima_lora"]), weight=1.0),
            MergeNode(id="m", method="ties", inputs=["base", "task1"]),
        ],
        output_node_id="m",
        compute=ComputeConfig(device="cpu", threads=1),
        output=OutputConfig(filename="anchor_parity.safetensors", dtype="bf16"),
    )

    ordered, _reach, _cycles = collect_reachable_nodes_in_topo_order(
        recipe.nodes, recipe.output_node_id
    )
    anchor = resolve_anchor_model(ordered)
    assert anchor is not None and anchor.id == "base"
    assert reachable_lora_nodes(recipe) == []

    report = validate_recipe(recipe)
    assert report.status == "warning"
    remap_issues = [i for i in report.issues if i.code == "prefix_remap_active"]
    assert len(remap_issues) == 1
    assert remap_issues[0].node_id == "task1"

    compiled = compile_recipe(recipe)
    try:
        assert compiled.anchor_path == str(p_comfy)
    finally:
        compiled.close()

    settings = _make_settings(tmp_path, models_dir)
    res = run_merge(recipe, settings=settings)
    _tensors, meta, _bytes = read_safetensors_header(res.output_path)
    assert "modelspec.baked_loras" not in meta


def test_validator_rejects_invalid_output_duplicate_inputs_bad_regex_and_multistage_balance(
    tmp_path: Path,
) -> None:
    models_dir = tmp_path / "models"
    m_a = create_arch_fixture(models_dir, "sdxl", filename="a.safetensors", seed=1)
    m_b = create_arch_fixture(models_dir, "sdxl", filename="b.safetensors", seed=2)

    bad_out = RecipeDocument(
        architecture_id="sdxl",
        nodes=[ModelNode(id="a", path=str(m_a))],
        output_node_id="a",
    )
    assert any(i.code == "invalid_output_node" for i in validate_recipe(bad_out).issues)

    dup_and_regex = RecipeDocument(
        architecture_id="sdxl",
        nodes=[
            ModelNode(id="a", path=str(m_a)),
            ModelNode(id="b", path=str(m_b)),
            MergeNode(
                id="s1",
                method="weighted_sum",
                inputs=["a", "a"],
                schedule=WeightSchedule(
                    regex_overrides=[RegexOverride(pattern="[unclosed", alpha=0.5)]
                ),
            ),
            MergeNode(id="s2", method="balance_attention", inputs=["s1", "b"]),
        ],
        output_node_id="s2",
    )
    rep = validate_recipe(dup_and_regex)
    codes = {i.code for i in rep.issues}
    assert rep.status == "blocked"
    assert "duplicate_merge_input" in codes
    assert "invalid_regex_override" in codes
    assert "balance_attention_requires_model_nodes" in codes


def test_partial_block_anima_29b_lora_not_dropped_and_lycoris_shape_validated(
    tmp_path: Path,
) -> None:
    models_dir = tmp_path / "models"
    ckpt = create_arch_fixture(models_dir, "anima_29b", filename="a29.safetensors", seed=7)
    ckpt_tensors, _m, _b = read_safetensors_header(ckpt)

    rng = np.random.default_rng(123)
    partial_lora: dict[str, np.ndarray] = {}
    for blk in range(20, 40):
        stem = f"lora_unet_blocks_{blk}_self_attn_q_proj"
        partial_lora[f"{stem}.lora_down.weight"] = rng.standard_normal((4, 8)).astype(np.float32)
        partial_lora[f"{stem}.lora_up.weight"] = rng.standard_normal((8, 4)).astype(np.float32)
        partial_lora[f"{stem}.alpha"] = np.array(4.0, dtype=np.float32)
    lora_path = models_dir / "late_29b_lora.safetensors"
    save_file(partial_lora, str(lora_path), metadata={"format": "pt"})

    matched, depth_remapped, _lb, _tb = resolve_adapter_key_groups(
        lora_path,
        list(ckpt_tensors.keys()),
        depth_strategy="exact",
        profile=get_profile("anima_29b"),
    )
    assert depth_remapped is False
    assert len(matched) == 20
    assert "net.blocks.39.self_attn.q_proj.weight" in matched

    grp_loha = AdapterGroup(
        stem="s", adapter_type="loha", parts={"hada_w1_a": "a", "hada_w1_b": "b"}
    )
    err = _check_group_header_shape(
        "k", grp_loha, [16, 8], {"a": {"shape": [32, 4]}, "b": {"shape": [4, 8]}}
    )
    assert err is not None


def test_heal_nonfinite_clamps_fp8_ranges() -> None:
    val = torch.tensor([float("nan"), 1e6, -1e6], dtype=torch.float32)
    fb = torch.tensor([1e6, 0.5, -0.5], dtype=torch.float32)
    healed = _heal_nonfinite_tensor(val, fb, torch.float8_e4m3fn)
    assert is_tensor_finite(healed)


def test_api_enforces_input_path_containment_and_cors(tmp_path: Path) -> None:
    allowed_dir = tmp_path / "allowed_models"
    outside_dir = tmp_path / "outside_models"
    m_in = create_arch_fixture(allowed_dir, "sdxl", filename="in.safetensors", seed=1)
    m_out = create_arch_fixture(outside_dir, "sdxl", filename="out.safetensors", seed=2)

    settings = _make_settings(tmp_path, allowed_dir)
    app = create_app(settings)
    with TestClient(app) as client:
        outside_recipe = RecipeDocument(
            architecture_id="sdxl",
            nodes=[
                ModelNode(id="a", path=str(m_in)),
                ModelNode(id="b", path=str(m_out)),
                MergeNode(id="m", method="weighted_sum", inputs=["a", "b"]),
            ],
            output_node_id="m",
        )
        res = client.post("/api/recipes/validate", json=outside_recipe.model_dump())
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "blocked"
        assert any(i["code"] == "path_outside_allowed_roots" for i in body["issues"])

        dry = run_dry_run(outside_recipe, settings=settings, enforce_path_roots=True)
        assert dry.compatibility.status == "blocked"

        diag = client.post(
            "/api/diagnostics/analyze",
            json={
                "base_path": str(m_out),
                "model_a_path": str(m_in),
                "model_b_path": str(m_in),
                "architecture_id": "sdxl",
            },
        )
        assert diag.status_code == 404
