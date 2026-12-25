"""Phase 2 comprehensive tests: registry, detector, validator, scanner, diagnostics & dry-run."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file
from sd_mecha.extensions import model_configs

from app.config import Settings
from app.diagnostics import analyze_models, run_dry_run
from app.engine.schedules import resolve_key_alpha
from app.registry import get_profile, load_profiles, maybe_profile, profiles_by_family
from app.registry.detector import capture_read_bytes, inspect_model
from app.registry.mecha_bridge import (
    ensure_mecha_config,
    get_builtin_config_id,
    mecha_config_id,
    register_header_config,
)
from app.registry.validator import validate_recipe
from app.scanner import ModelIndexer
from app.schemas.recipe import (
    LoraNode,
    MergeNode,
    ModelNode,
    OutputConfig,
    RecipeDocument,
    RegexOverride,
    SafetyConfig,
    WeightSchedule,
)
from tests.fixtures.synth_factory import (
    ALL_ARCH_IDS,
    build_arch_tensors,
    create_all_fixtures,
    create_arch_fixture,
    create_controlled_suite,
)

MAX_HEADER_BYTES = 64 * 1024


def _simple_recipe(
    arch_id: str,
    model_paths: list[Path],
    *,
    lora_paths: list[Path] | None = None,
    safety: SafetyConfig | None = None,
    schedule: WeightSchedule | None = None,
    output: OutputConfig | None = None,
) -> RecipeDocument:
    nodes: list[ModelNode | LoraNode | MergeNode] = [
        ModelNode(id=f"m{i}", path=str(p)) for i, p in enumerate(model_paths)
    ]
    input_ids = [f"m{i}" for i in range(len(model_paths))]
    for j, lp in enumerate(lora_paths or []):
        lid = f"l{j}"
        nodes.append(LoraNode(id=lid, path=str(lp), weight=0.75))
        input_ids.append(lid)
    nodes.append(
        MergeNode(
            id="out",
            method="weighted_sum",
            inputs=input_ids,
            params={"alpha": 0.5},
            schedule=schedule or WeightSchedule(),
        )
    )
    return RecipeDocument(
        architecture_id=arch_id,
        nodes=nodes,
        output_node_id="out",
        safety=safety or SafetyConfig(),
        output=output or OutputConfig(),
    )


# ---------------------------------------------------------------------------
# 1. Registry loader
# ---------------------------------------------------------------------------


def test_registry_loads_all_eight_profiles_and_families() -> None:
    profiles = load_profiles()
    assert set(profiles.keys()) == set(ALL_ARCH_IDS)
    for arch_id in ALL_ARCH_IDS:
        p = get_profile(arch_id)
        assert p.id == arch_id
        assert maybe_profile(arch_id) == p
    assert maybe_profile("nonexistent") is None
    assert maybe_profile(None) is None
    with pytest.raises(KeyError):
        get_profile("nonexistent")

    anima_family = profiles_by_family("anima")
    assert {p.id for p in anima_family} == {"anima_2b", "anima_29b", "anima_38b"}
    flux_family = profiles_by_family("flux")
    assert {p.id for p in flux_family} == {"flux1", "flux2"}


# ---------------------------------------------------------------------------
# 2. Header-only detector & read-byte spy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch_id", ALL_ARCH_IDS)
def test_detector_classifies_all_architectures_header_only(arch_id: str, tmp_path: Path) -> None:
    fixtures = create_all_fixtures(tmp_path)
    path = fixtures[arch_id]
    reads: list[tuple[Path, int]] = []

    with capture_read_bytes(lambda p, n: reads.append((p, n))):
        result = inspect_model(path)

    assert result.is_valid
    assert result.file_format == "safetensors"
    assert result.model_kind == "checkpoint"
    assert result.architecture_id == arch_id
    assert result.family == get_profile(arch_id).family
    assert result.block_count == get_profile(arch_id).expected_block_count
    assert result.param_count > 0
    assert result.key_count > 0
    assert len(reads) == 1
    assert reads[0][1] == result.header_bytes_read
    assert 0 < result.header_bytes_read < MAX_HEADER_BYTES
    assert result.header_bytes_read < path.stat().st_size


def test_detector_classifies_all_adapters(tmp_path: Path) -> None:
    fixtures = create_all_fixtures(tmp_path)

    for key, expected_fmt in (
        ("sdxl_lora", "lora"),
        ("sdxl_lokr", "lokr"),
        ("anima_lora", "lora"),
    ):
        info = inspect_model(fixtures[key])
        assert info.is_valid
        assert info.model_kind == "adapter"
        assert info.adapter_format == expected_fmt
        assert 0 < info.header_bytes_read < MAX_HEADER_BYTES


def test_detector_gguf_valid_corrupt_and_pickle_rejection(tmp_path: Path) -> None:
    fixtures = create_all_fixtures(tmp_path)

    reads: list[tuple[Path, int]] = []
    with capture_read_bytes(lambda p, n: reads.append((p, n))):
        valid_gguf = inspect_model(fixtures["valid_gguf"])
    assert valid_gguf.is_valid
    assert valid_gguf.file_format == "gguf"
    assert valid_gguf.family == "flux"
    assert "gguf" in valid_gguf.variants
    assert valid_gguf.key_count == 1
    assert valid_gguf.header_bytes_read < fixtures["valid_gguf"].stat().st_size
    assert valid_gguf.header_bytes_read < MAX_HEADER_BYTES
    assert len(reads) == 1

    corrupt_gguf = inspect_model(fixtures["corrupt_gguf"])
    assert not corrupt_gguf.is_valid
    assert corrupt_gguf.file_format == "gguf"
    assert corrupt_gguf.error

    with patch.object(torch, "load", side_effect=AssertionError("torch.load forbidden")):
        pkl = inspect_model(fixtures["pickle_ckpt"])
    assert not pkl.is_valid
    assert pkl.file_format == "pickle"
    assert pkl.header_bytes_read == 0


def test_detector_int8_convrot_no_false_positive_on_bf16_moss(tmp_path: Path) -> None:
    fixtures = create_all_fixtures(tmp_path)

    # Convert MOSS fixture tensors to BF16 to verify zero false positives.
    bf16_tensors = {
        k: torch.from_numpy(v).to(torch.bfloat16)
        for k, v in build_arch_tensors("moss_image_5b", seed=901).items()
    }
    from safetensors.torch import save_file as torch_save_file

    bf16_path = tmp_path / "moss_bf16.safetensors"
    torch_save_file(bf16_tensors, str(bf16_path), metadata={"format": "pt"})

    base_info = inspect_model(fixtures["moss_image_5b"])
    bf16_info = inspect_model(bf16_path)
    i8_info = inspect_model(fixtures["moss_int8_convrot"])
    unfused_info = inspect_model(fixtures["moss_unfused_qkv"])

    assert "int8_convrot" not in base_info.variants
    assert "int8_convrot" not in bf16_info.variants
    assert "fused_qkv" in bf16_info.variants
    assert "int8_convrot" in i8_info.variants
    assert "unfused_qkv" in unfused_info.variants
    assert "fused_qkv" not in unfused_info.variants


# ---------------------------------------------------------------------------
# 3. Safety validator (all hard blocks, overrides, LoRA exemption, warnings)
# ---------------------------------------------------------------------------


def test_validator_hard_blocks_and_overrides(tmp_path: Path) -> None:
    fixtures = create_all_fixtures(tmp_path)
    sdxl_b = create_arch_fixture(tmp_path, "sdxl", filename="sdxl_b.safetensors", seed=222)
    moss_b = create_arch_fixture(tmp_path, "moss_image_5b", filename="moss_b.safetensors", seed=223)

    # Valid baseline SDXL pair -> ok
    ok_report = validate_recipe(_simple_recipe("sdxl", [fixtures["sdxl"], sdxl_b]))
    assert ok_report.status == "ok"
    assert ok_report.errors == []

    # Empty recipe / missing model inputs
    empty_doc = RecipeDocument(architecture_id="sdxl", nodes=[], output_node_id="out")
    assert validate_recipe(empty_doc).status == "blocked"

    empty_merge = RecipeDocument(
        architecture_id="sdxl",
        nodes=[
            ModelNode(id="m0", path=str(fixtures["sdxl"])),
            MergeNode(id="out", method="weighted_sum", inputs=[]),
        ],
        output_node_id="out",
    )
    assert validate_recipe(empty_merge).status == "blocked"

    # Cross-family mismatch
    cross_fam = validate_recipe(_simple_recipe("sdxl", [fixtures["sdxl"], fixtures["flux1"]]))
    assert cross_fam.status == "blocked"
    assert any(i.code == "cross_family_mismatch" for i in cross_fam.issues)

    # Cross-size Anima mismatch
    cross_anima = validate_recipe(
        _simple_recipe("anima_2b", [fixtures["anima_2b"], fixtures["anima_29b"]])
    )
    assert cross_anima.status == "blocked"
    assert any(i.code == "cross_size_anima_mismatch" for i in cross_anima.issues)

    # Tensor shape mismatch (and LoRA exemption when base models match)
    mismatched_t = build_arch_tensors("sdxl", seed=333)
    mismatched_t["model.diffusion_model.input_blocks.0.0.weight"] = np.zeros(
        (12, 8), dtype=np.float32
    )
    bad_shape_path = tmp_path / "sdxl_bad_shape.safetensors"
    save_file(mismatched_t, str(bad_shape_path), metadata={"format": "pt"})

    shape_report = validate_recipe(_simple_recipe("sdxl", [fixtures["sdxl"], bad_shape_path]))
    assert shape_report.status == "blocked"
    assert any(i.code == "tensor_shape_mismatch" for i in shape_report.issues)

    # Wiring an adapter directly into weighted_sum is blocked; valid lora_merge passes
    lora_in_ckpt = validate_recipe(
        _simple_recipe("sdxl", [fixtures["sdxl"], sdxl_b], lora_paths=[fixtures["sdxl_lora"]])
    )
    assert lora_in_ckpt.status == "blocked"
    assert any(i.code == "adapter_in_checkpoint_merge" for i in lora_in_ckpt.issues)

    lora_exempt = validate_recipe(
        RecipeDocument(
            architecture_id="sdxl",
            nodes=[
                ModelNode(id="m0", path=str(fixtures["sdxl"])),
                LoraNode(id="l0", path=str(fixtures["sdxl_lora"]), weight=0.75),
                MergeNode(id="out", method="lora_merge", inputs=["m0", "l0"]),
            ],
            output_node_id="out",
        )
    )
    assert lora_exempt.status == "ok"

    # Pickle blocked
    pkl_report = validate_recipe(
        _simple_recipe("sdxl", [fixtures["sdxl"], fixtures["pickle_ckpt"]])
    )
    assert pkl_report.status == "blocked"
    assert any(i.code == "pickle_blocked" for i in pkl_report.issues)

    # Corrupt GGUF stays blocked even with allow_dequantize_inputs=True
    corrupt_report = validate_recipe(
        _simple_recipe(
            "flux1",
            [fixtures["corrupt_gguf"]],
            safety=SafetyConfig(allow_dequantize_inputs=True),
        )
    )
    assert corrupt_report.status == "blocked"
    assert any(i.code == "corrupt_gguf" for i in corrupt_report.issues)

    # Direct GGUF streaming merge stays hard-blocked even with allow_dequantize_inputs=True
    gguf_blocked = validate_recipe(
        _simple_recipe("flux1", [fixtures["valid_gguf"], fixtures["flux1"]])
    )
    assert gguf_blocked.status == "blocked"
    assert any(i.code == "gguf_blocked" for i in gguf_blocked.issues)
    gguf_still_blocked = validate_recipe(
        _simple_recipe(
            "flux1",
            [fixtures["valid_gguf"], fixtures["flux1"]],
            safety=SafetyConfig(allow_dequantize_inputs=True),
        )
    )
    assert gguf_still_blocked.status == "blocked"
    assert any(i.code == "gguf_blocked" for i in gguf_still_blocked.issues)

    # Rescaled FP16 blocked until allow_rescaled_fp16=True
    resc_blocked = validate_recipe(
        _simple_recipe("sdxl", [fixtures["sdxl"], fixtures["sdxl_rescaled_fp16"]])
    )
    assert resc_blocked.status == "blocked"
    assert any(i.code == "rescaled_fp16_blocked" for i in resc_blocked.issues)
    resc_allowed = validate_recipe(
        _simple_recipe(
            "sdxl",
            [fixtures["sdxl"], fixtures["sdxl_rescaled_fp16"]],
            safety=SafetyConfig(allow_rescaled_fp16=True),
        )
    )
    assert resc_allowed.status == "warning"

    # INT8 ConvRot stays hard-blocked until dequantization is implemented
    i8_blocked = validate_recipe(
        _simple_recipe("moss_image_5b", [moss_b, fixtures["moss_int8_convrot"]])
    )
    assert i8_blocked.status == "blocked"
    assert any(i.code == "int8_convrot_blocked" for i in i8_blocked.issues)
    i8_still_blocked = validate_recipe(
        _simple_recipe(
            "moss_image_5b",
            [moss_b, fixtures["moss_int8_convrot"]],
            safety=SafetyConfig(allow_dequantize_inputs=True),
        )
    )
    assert i8_still_blocked.status == "blocked"
    assert any(i.code == "int8_convrot_blocked" for i in i8_still_blocked.issues)

    # MOSS fused vs unfused QKV layout mismatch stays hard-blocked until converter is implemented
    qkv_blocked = validate_recipe(
        _simple_recipe("moss_image_5b", [moss_b, fixtures["moss_unfused_qkv"]])
    )
    assert qkv_blocked.status == "blocked"
    assert any(i.code == "qkv_layout_mismatch" for i in qkv_blocked.issues)
    qkv_still_blocked = validate_recipe(
        _simple_recipe(
            "moss_image_5b",
            [moss_b, fixtures["moss_unfused_qkv"]],
            safety=SafetyConfig(allow_qkv_converter=True),
        )
    )
    assert qkv_still_blocked.status == "blocked"
    assert any(i.code == "qkv_layout_mismatch" for i in qkv_still_blocked.issues)


def test_validator_warnings_unmatched_override_and_fp8(tmp_path: Path) -> None:
    fixtures = create_all_fixtures(tmp_path)

    # Extra unmatched key + override_protected_keys warning
    extra_t = build_arch_tensors("sdxl", seed=444)
    extra_t["unexpected.custom.weight"] = np.zeros((4, 4), dtype=np.float32)
    extra_path = tmp_path / "sdxl_extra.safetensors"
    save_file(extra_t, str(extra_path), metadata={"format": "pt"})

    warn_report = validate_recipe(
        _simple_recipe(
            "sdxl",
            [fixtures["sdxl"], extra_path],
            safety=SafetyConfig(override_protected_keys=True),
        )
    )
    assert warn_report.status == "warning"
    codes = {i.code for i in warn_report.issues}
    assert "unmatched_keys" in codes
    assert "override_protected_keys" in codes

    # FP8 upcast warning
    from safetensors.torch import save_file as torch_save_file

    fp8_t = {
        k: torch.from_numpy(v).to(torch.float8_e4m3fn)
        for k, v in build_arch_tensors("flux1", seed=445).items()
    }
    fp8_path = tmp_path / "flux1_fp8.safetensors"
    torch_save_file(fp8_t, str(fp8_path), metadata={"format": "pt"})

    fp8_report = validate_recipe(_simple_recipe("flux1", [fp8_path, fixtures["flux1"]]))
    assert fp8_report.status == "warning"
    assert any(i.code == "fp8_upcast" for i in fp8_report.issues)


# ---------------------------------------------------------------------------
# 4. Schedule precedence
# ---------------------------------------------------------------------------


def test_schedule_precedence_and_protected_override() -> None:
    profile = get_profile("sdxl")
    schedule = WeightSchedule(
        default_alpha=0.25,
        component_weights={"unet": 0.4, "vae": 0.9},
        block_weights={"IN03": 0.7},
        regex_overrides=[RegexOverride(pattern=r"input_blocks\.3\.0\.weight$", alpha=0.85)],
    )

    vae_key = "first_stage_model.decoder.conv_out.weight"
    e_prot = resolve_key_alpha(vae_key, profile, schedule, override_protected_keys=False)
    assert e_prot.source == "protected"
    assert e_prot.policy == "pass_through"
    assert e_prot.alpha == 0.0

    e_lifted = resolve_key_alpha(vae_key, profile, schedule, override_protected_keys=True)
    assert e_lifted.source == "component"
    assert e_lifted.alpha == pytest.approx(0.9)

    e_regex = resolve_key_alpha(
        "model.diffusion_model.input_blocks.3.0.weight", profile, schedule
    )
    assert e_regex.source == "regex_override"
    assert e_regex.alpha == pytest.approx(0.85)

    e_block = resolve_key_alpha(
        "model.diffusion_model.input_blocks.3.1.weight", profile, schedule
    )
    assert e_block.source == "block"
    assert e_block.alpha == pytest.approx(0.7)

    e_comp = resolve_key_alpha(
        "model.diffusion_model.input_blocks.1.0.weight", profile, schedule
    )
    assert e_comp.source == "component"
    assert e_comp.alpha == pytest.approx(0.4)

    e_default = resolve_key_alpha("unmapped.misc.weight", profile, schedule)
    assert e_default.source == "default"
    assert e_default.alpha == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# 5. Streaming diagnostics & Dry-Run
# ---------------------------------------------------------------------------


def test_diagnostics_exact_identities_on_controlled_suite(tmp_path: Path) -> None:
    suite = create_controlled_suite(tmp_path)
    report = analyze_models(
        suite.model_base,
        suite.model_a,
        suite.model_b,
        architecture_id="sdxl",
    )

    assert report.architecture_id == "sdxl"
    assert report.total_keys_analyzed > 0
    assert report.unmatched_keys == []

    by_block = {b.block_id: b for b in report.block_metrics}
    assert abs(by_block["IN00"].cosine_mean) < 1e-5
    assert abs(by_block["IN01"].cosine_mean - 1.0) < 1e-5
    assert by_block["IN01"].sign_conflict_ratio == pytest.approx(0.0, abs=1e-6)
    assert by_block["IN01"].norm_ratio_mean == pytest.approx(1.5, rel=1e-5)
    assert abs(by_block["IN02"].cosine_mean + 1.0) < 1e-5
    assert by_block["IN02"].sign_conflict_ratio == pytest.approx(1.0, abs=1e-6)
    assert report.overall_zero_delta_ratio > 0.0


def test_dry_run_plan_memory_and_disk(tmp_path: Path) -> None:
    sdxl_a = create_arch_fixture(tmp_path, "sdxl", filename="a.safetensors", seed=10)
    sdxl_b_tensors = build_arch_tensors("sdxl", seed=11)
    sdxl_b_tensors["extra.only_in_b.weight"] = np.zeros((4, 4), dtype=np.float32)
    sdxl_b = tmp_path / "b.safetensors"
    save_file(sdxl_b_tensors, str(sdxl_b), metadata={"format": "pt"})

    settings = Settings(
        output_dir=tmp_path / "out",
        temp_dir=tmp_path / "tmp",
        data_dir=tmp_path / "data",
    )
    recipe = _simple_recipe(
        "sdxl",
        [sdxl_a, sdxl_b],
        schedule=WeightSchedule(default_alpha=0.5, block_weights={"IN00": 0.8}),
        output=OutputConfig(dtype="bf16"),
    )
    report = run_dry_run(recipe, settings=settings)

    assert report.compatibility.status == "warning"
    assert report.total_keys == report.matched_keys + 1
    assert report.unmatched_keys == ["extra.only_in_b.weight"]
    assert report.protected_keys_count >= 1
    assert len(report.key_plan) == report.matched_keys
    assert report.estimated_output_bytes > 0
    assert report.estimated_peak_ram_bytes > 0
    assert report.output_disk_free_bytes > 0
    assert report.temp_disk_free_bytes > 0
    assert report.has_sufficient_disk

    plan_by_key = {entry.key: entry for entry in report.key_plan}
    assert plan_by_key["model.diffusion_model.input_blocks.0.0.weight"].alpha == pytest.approx(0.8)
    assert plan_by_key["first_stage_model.decoder.conv_out.weight"].alpha == 0.0
    assert plan_by_key["first_stage_model.decoder.conv_out.weight"].source == "protected"


# ---------------------------------------------------------------------------
# 6. Read-only scanner, shard grouping & SQLite cache
# ---------------------------------------------------------------------------


def test_scanner_shard_grouping_cache_and_readonly_roots(tmp_path: Path) -> None:
    root_a = tmp_path / "root_a"
    root_b = tmp_path / "root_b"
    cache_path = tmp_path / "runtime_data" / "index.sqlite3"
    root_a.mkdir()
    root_b.mkdir()

    # Reject cache inside a model root
    with pytest.raises(ValueError, match="model root"):
        ModelIndexer(model_roots=[root_a], cache_path=root_a / "bad.sqlite3")

    create_arch_fixture(root_a, "sd15", filename="sub/sd15_one.safetensors", seed=51)
    # Create a 2-shard SDXL checkpoint in root_b
    full_sdxl = build_arch_tensors("sdxl", seed=52)
    items = list(full_sdxl.items())
    mid = len(items) // 2
    save_file(dict(items[:mid]), str(root_b / "sdxl_big-00001-of-00002.safetensors"))
    save_file(dict(items[mid:]), str(root_b / "sdxl_big-00002-of-00002.safetensors"))

    before_a = sorted(str(p) for p in root_a.rglob("*"))
    before_b = sorted(str(p) for p in root_b.rglob("*"))

    indexer = ModelIndexer(model_roots=[root_a, root_b], cache_path=cache_path)
    first_scan = indexer.scan()
    assert len(first_scan) == 2
    assert indexer.last_stats.sharded_groups == 1
    assert indexer.last_stats.cache_misses == 2
    assert indexer.last_stats.cache_hits == 0

    by_arch = {item.architecture_id: item for item in first_scan}
    assert "sd15" in by_arch
    assert "sdxl" in by_arch
    assert by_arch["sdxl"].sharded is True
    assert len(by_arch["sdxl"].shard_paths) == 2
    assert by_arch["sdxl"].key_count == len(full_sdxl)

    # Second scan hits SQLite cache cleanly
    second_scan = indexer.scan()
    assert len(second_scan) == 2
    assert indexer.last_stats.cache_hits == 2
    assert indexer.last_stats.cache_misses == 0

    # Touching mtime invalidates cache entry for sd15
    sd15_file = root_a / "sub" / "sd15_one.safetensors"
    st = sd15_file.stat()
    os.utime(sd15_file, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    indexer.scan()
    assert indexer.last_stats.cache_hits == 1
    assert indexer.last_stats.cache_misses == 1

    # Model roots untouched
    assert sorted(str(p) for p in root_a.rglob("*")) == before_a
    assert sorted(str(p) for p in root_b.rglob("*")) == before_b


# ---------------------------------------------------------------------------
# 7. sd-mecha bridge registration
# ---------------------------------------------------------------------------


def test_mecha_bridge_builtin_and_header_registration(tmp_path: Path) -> None:
    fixtures = create_all_fixtures(tmp_path)

    assert get_builtin_config_id("sd15") == "sd1-ldm"
    assert get_builtin_config_id("sdxl") == "sdxl-sgm"
    assert get_builtin_config_id("flux1") == "flux-flux"

    sdxl_builtin = ensure_mecha_config("sdxl", use_builtin=True)
    assert sdxl_builtin.identifier == "sdxl-sgm"

    for arch_id in ALL_ARCH_IDS:
        cfg = ensure_mecha_config(arch_id, checkpoint_path=fixtures[arch_id], force_replace=True)
        expected_id = mecha_config_id(arch_id)
        assert cfg.identifier == expected_id
        resolved = model_configs.resolve(expected_id)
        assert resolved.identifier == expected_id
        assert len(resolved.keys()) > 0

    # Direct dict registration works without touching disk
    custom = register_header_config(
        "moss_image_5b",
        {"blocks.0.attn.qkv.weight": {"dtype": "BF16", "shape": [24, 8]}},
        force_replace=True,
    )
    assert "blocks.0.attn.qkv.weight" in set(custom.keys())
