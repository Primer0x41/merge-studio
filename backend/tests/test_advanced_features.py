"""Phase 8 verification tests: OmniMerge feature ports & v8 engine guarantees."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors import safe_open

from app.config import Settings
from app.diagnostics import run_dry_run
from app.engine.methods import get_method_spec
from app.engine.methods.tier1_sparse import dare_ties_tensor
from app.engine.runner import run_merge
from app.registry.detector import read_safetensors_header
from app.registry.validator import validate_recipe
from app.schemas.recipe import (
    ComputeConfig,
    MergeNode,
    ModelNode,
    OutputConfig,
    RecipeDocument,
    SafetyConfig,
    WeightSchedule,
)
from tests.fixtures.synth_factory import create_arch_fixture


def _make_settings(tmp_path: Path, models_dir: Path) -> Settings:
    return Settings(
        model_roots=[models_dir],
        output_dir=tmp_path / "outputs",
        temp_dir=tmp_path / "tmp",
        data_dir=tmp_path / "data",
    )


def _read_tensor(path: Path, key: str) -> torch.Tensor:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return f.get_tensor(key).to(torch.float32)


def test_dare_ties_rescale_modes_and_registry() -> None:
    spec = get_method_spec("dare_ties")
    rescale_param = next(p for p in spec.params if p.name == "rescale_mode")
    assert rescale_param.default == "analytical"
    assert rescale_param.choices == ["analytical", "l1_norm"]

    gen = torch.Generator().manual_seed(7)
    base = torch.zeros(128, dtype=torch.float32)
    m1 = torch.randn(128, generator=gen, dtype=torch.float32)
    m2 = torch.randn(128, generator=gen, dtype=torch.float32)

    out_ana = dare_ties_tensor(
        base,
        m1,
        m2,
        alpha=1.0,
        density=0.5,
        ties_density=1.0,
        seed=42,
        rescale=True,
        rescale_mode="analytical",
    )
    out_l1 = dare_ties_tensor(
        base,
        m1,
        m2,
        alpha=1.0,
        density=0.5,
        ties_density=1.0,
        seed=42,
        rescale=True,
        rescale_mode="l1_norm",
    )
    assert torch.isfinite(out_ana).all()
    assert torch.isfinite(out_l1).all()
    assert not torch.allclose(out_ana, out_l1)

    out_l1_single = dare_ties_tensor(
        base,
        m1,
        alpha=1.0,
        density=0.5,
        ties_density=1.0,
        seed=42,
        rescale=True,
        rescale_mode="l1_norm",
    )
    assert abs(float(out_l1_single.abs().sum()) - float(m1.abs().sum())) < 1e-3

    out_neg = dare_ties_tensor(
        base,
        m1,
        alpha=1.0,
        density=1.0,
        ties_density=1.0,
        weights=[-0.5],
        normalize=False,
    )
    assert torch.allclose(out_neg, -0.5 * m1, atol=1e-5)


def test_anima_preserve_base_llm_adapter_selective_unlock(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    m_a = create_arch_fixture(models_dir, "anima_2b", filename="a.safetensors", seed=11)
    m_b = create_arch_fixture(models_dir, "anima_2b", filename="b.safetensors", seed=22)
    settings = _make_settings(tmp_path, models_dir)

    llm_key = "net.llm_adapter.proj.weight"
    embed_key = "net.x_embedder.proj.weight"

    recipe = RecipeDocument(
        architecture_id="anima_2b",
        nodes=[
            ModelNode(id="a", path=str(m_a)),
            ModelNode(id="b", path=str(m_b)),
            MergeNode(
                id="m",
                method="weighted_sum",
                inputs=["a", "b"],
                schedule=WeightSchedule(default_alpha=0.5),
            ),
        ],
        output_node_id="m",
        safety=SafetyConfig(override_protected_keys=False, preserve_base_llm_adapter=False),
        compute=ComputeConfig(device="cpu", threads=1),
        output=OutputConfig(filename="anima_llm_unlocked.safetensors", dtype="fp32"),
    )

    report = validate_recipe(recipe)
    assert report.status == "warning"
    assert any(i.code == "llm_adapter_merge_enabled" for i in report.issues)

    res = run_merge(recipe, settings=settings)
    expected_llm = 0.5 * _read_tensor(m_a, llm_key) + 0.5 * _read_tensor(m_b, llm_key)
    assert torch.allclose(_read_tensor(res.output_path, llm_key), expected_llm, atol=1e-6)
    # Other protected keys (embedders) remain locked to Base
    assert torch.equal(_read_tensor(res.output_path, embed_key), _read_tensor(m_a, embed_key))


def test_dit_transformer_omit_and_output_prefix_modes(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    m_a = create_arch_fixture(models_dir, "anima_2b", filename="a.safetensors", seed=31)
    m_b = create_arch_fixture(models_dir, "anima_2b", filename="b.safetensors", seed=32)
    settings = _make_settings(tmp_path, models_dir)

    omit_recipe = RecipeDocument(
        architecture_id="anima_2b",
        nodes=[
            ModelNode(id="a", path=str(m_a)),
            ModelNode(id="b", path=str(m_b)),
            MergeNode(
                id="m",
                method="weighted_sum",
                inputs=["a", "b"],
                schedule=WeightSchedule(default_alpha=0.5),
            ),
        ],
        output_node_id="m",
        compute=ComputeConfig(device="cpu", threads=1),
        output=OutputConfig(
            filename="anima_omit.safetensors",
            dtype="bf16",
            dit_transformer_mode="omit",
            output_prefix_mode="comfyui",
        ),
    )

    val = validate_recipe(omit_recipe)
    codes = {i.code for i in val.issues}
    assert val.status == "warning"
    assert "dit_transformer_omitted" in codes
    assert "output_prefix_override" in codes

    dry = run_dry_run(omit_recipe, settings=settings)
    assert dry.matched_keys > 0
    assert all(".blocks." not in entry.key for entry in dry.key_plan)

    res_comfy = run_merge(omit_recipe, settings=settings)
    comfy_tensors, _meta, _bytes = read_safetensors_header(res_comfy.output_path)
    assert len(comfy_tensors) > 0
    assert all(".blocks." not in k for k in comfy_tensors)
    assert all(k.startswith("model.diffusion_model.") for k in comfy_tensors)

    raw_recipe = omit_recipe.model_copy(
        update={
            "output": OutputConfig(
                filename="anima_raw.safetensors",
                dtype="bf16",
                dit_transformer_mode="merge",
                output_prefix_mode="raw",
            )
        }
    )
    res_raw = run_merge(raw_recipe, settings=settings)
    raw_tensors, _meta2, _bytes2 = read_safetensors_header(res_raw.output_path)
    assert any(k.startswith("blocks.") for k in raw_tensors)
    assert all(not k.startswith(("net.", "model.diffusion_model.")) for k in raw_tensors)
