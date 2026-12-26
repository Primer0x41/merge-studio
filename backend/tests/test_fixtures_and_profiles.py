"""Phase 1 pre-seeded contract & synthetic fixture verification tests.

Do NOT weaken or delete assertions in this file.
"""

from __future__ import annotations

import json
import re
import struct
import tempfile
from pathlib import Path

import numpy as np
import pytest
import yaml
from safetensors import safe_open

from tests.fixtures.synth_factory import (
    ALL_ARCH_IDS,
    GGUF_MAGIC,
    create_all_fixtures,
    create_controlled_suite,
)

PROFILES_DIR = Path(__file__).resolve().parent.parent / "app" / "registry" / "profiles"
MAX_FIXTURE_BYTES = 300 * 1024


def _read_safetensors_header(path: Path) -> dict:
    with path.open("rb") as fh:
        header_len = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(header_len).decode("utf-8"))


def _matches_profile(header: dict, profile: dict) -> bool:
    keys = [k for k in header if k != "__metadata__"]
    fp = profile["fingerprint"]
    for pat in fp.get("required_key_patterns", []):
        rx = re.compile(pat)
        if not any(rx.search(k) for k in keys):
            return False
    for pat in fp.get("forbidden_key_patterns", []):
        rx = re.compile(pat)
        if any(rx.search(k) for k in keys):
            return False
    for inv in fp.get("shape_invariants", []):
        rx = re.compile(inv["key_pattern"])
        matched = [k for k in keys if rx.search(k)]
        if not matched:
            return False
        if not any(list(header[k]["shape"]) == list(inv["expected_dims"]) for k in matched):
            return False
    return True


def test_all_fixtures_generated_within_size_limits(tmp_path: Path) -> None:
    fixtures = create_all_fixtures(tmp_path)
    assert len(fixtures) >= len(ALL_ARCH_IDS) + 6
    for name, path in fixtures.items():
        assert path.exists(), f"Missing fixture {name}"
        size = path.stat().st_size
        assert 0 < size < MAX_FIXTURE_BYTES, f"{name} size {size} exceeds {MAX_FIXTURE_BYTES}"


def test_corrupt_gguf_header_structure(tmp_path: Path) -> None:
    fixtures = create_all_fixtures(tmp_path)
    valid_bytes = fixtures["valid_gguf"].read_bytes()
    corrupt_bytes = fixtures["corrupt_gguf"].read_bytes()
    assert valid_bytes[:4] == GGUF_MAGIC
    assert corrupt_bytes[:4] != GGUF_MAGIC


def test_adapter_headers_contain_expected_lora_and_lokr_keys(tmp_path: Path) -> None:
    fixtures = create_all_fixtures(tmp_path)
    lora_hdr = _read_safetensors_header(fixtures["sdxl_lora"])
    lokr_hdr = _read_safetensors_header(fixtures["sdxl_lokr"])
    anima_hdr = _read_safetensors_header(fixtures["anima_lora"])

    assert any(".lora_down.weight" in k for k in lora_hdr)
    assert any(".lora_up.weight" in k for k in lora_hdr)
    assert any(".lokr_w1" in k for k in lokr_hdr)
    assert any(".lokr_w2" in k for k in lokr_hdr)
    assert any("blocks_0" in k and ".lora_down.weight" in k for k in anima_hdr)


@pytest.mark.parametrize("arch_id", ALL_ARCH_IDS)
def test_yaml_profiles_validate_against_arch_profile_schema(arch_id: str) -> None:
    from app.schemas.architecture import ArchProfile

    raw = yaml.safe_load((PROFILES_DIR / f"{arch_id}.yaml").read_text(encoding="utf-8"))
    profile = ArchProfile.model_validate(raw)
    assert profile.id == arch_id
    assert len(profile.blocks) == profile.expected_block_count
    assert len(profile.protected_keys) >= 1


@pytest.mark.parametrize("arch_id", ALL_ARCH_IDS)
def test_fixture_matches_only_its_own_yaml_profile(arch_id: str, tmp_path: Path) -> None:
    fixtures = create_all_fixtures(tmp_path)
    header = _read_safetensors_header(fixtures[arch_id])

    matched = []
    for candidate in ALL_ARCH_IDS:
        profile = yaml.safe_load((PROFILES_DIR / f"{candidate}.yaml").read_text(encoding="utf-8"))
        if _matches_profile(header, profile):
            matched.append(candidate)

    assert matched == [arch_id], f"Fixture {arch_id} matched {matched}, expected [{arch_id}]"


def test_variant_fixtures_expose_expected_header_signals(tmp_path: Path) -> None:
    fixtures = create_all_fixtures(tmp_path)

    rescaled_hdr = _read_safetensors_header(fixtures["sdxl_rescaled_fp16"])
    assert rescaled_hdr.get("__metadata__", {}).get("modelspec.fp16_rescaled") == "true"

    moss_base_hdr = _read_safetensors_header(fixtures["moss_image_5b"])
    moss_base_dtypes = {v["dtype"] for k, v in moss_base_hdr.items() if k != "__metadata__"}
    assert "I8" not in moss_base_dtypes

    moss_i8_hdr = _read_safetensors_header(fixtures["moss_int8_convrot"])
    moss_i8_dtypes = {v["dtype"] for k, v in moss_i8_hdr.items() if k != "__metadata__"}
    assert "I8" in moss_i8_dtypes

    moss_unfused_hdr = _read_safetensors_header(fixtures["moss_unfused_qkv"])
    assert any(k.endswith(".q_proj.weight") for k in moss_unfused_hdr)


def test_moss_profile_marks_skip_layer_band_and_rope_lock() -> None:
    raw = yaml.safe_load((PROFILES_DIR / "moss_image_5b.yaml").read_text(encoding="utf-8"))
    b22 = next(b for b in raw["blocks"] if b["id"] == "B22")
    assert b22["group"] == "skip_layer_band"
    assert any(
        "rope" in r["pattern"] and r["policy"] == "pass_through" for r in raw["protected_keys"]
    )


def test_controlled_suite_mathematical_guarantees(tmp_path: Path) -> None:
    suite = create_controlled_suite(tmp_path)

    def _load(p: Path, key: str) -> np.ndarray:
        with safe_open(str(p), framework="numpy") as f:
            return f.get_tensor(key)

    k_orth = "model.diffusion_model.input_blocks.0.0.weight"
    k_align = "model.diffusion_model.input_blocks.1.0.weight"
    k_opp = "model.diffusion_model.input_blocks.2.0.weight"
    k_rank4 = "model.diffusion_model.input_blocks.3.0.weight"

    b_orth = _load(suite.model_base, k_orth)
    da_orth = _load(suite.model_a, k_orth) - b_orth
    db_orth = _load(suite.model_b, k_orth) - b_orth
    cos_orth = float(
        np.sum(da_orth * db_orth) / (np.linalg.norm(da_orth) * np.linalg.norm(db_orth))
    )
    assert abs(cos_orth) < 1e-5

    b_align = _load(suite.model_base, k_align)
    da_align = _load(suite.model_a, k_align) - b_align
    db_align = _load(suite.model_b, k_align) - b_align
    cos_align = float(
        np.sum(da_align * db_align) / (np.linalg.norm(da_align) * np.linalg.norm(db_align))
    )
    assert abs(cos_align - 1.0) < 1e-5

    b_opp = _load(suite.model_base, k_opp)
    da_opp = _load(suite.model_a, k_opp) - b_opp
    db_opp = _load(suite.model_b, k_opp) - b_opp
    cos_opp = float(np.sum(da_opp * db_opp) / (np.linalg.norm(da_opp) * np.linalg.norm(db_opp)))
    assert abs(cos_opp + 1.0) < 1e-5

    delta_r4 = _load(suite.model_rank4, k_rank4) - _load(suite.model_base, k_rank4)
    sv = np.linalg.svd(delta_r4, compute_uv=False)
    assert sv[3] > 1e-3
    assert sv[4] < 1e-5

    nan_tensor = _load(suite.model_nan, "model.diffusion_model.middle_block.0.weight")
    assert np.isnan(nan_tensor).any()


def test_controlled_suite_attention_head_permutation(tmp_path: Path) -> None:
    suite = create_controlled_suite(tmp_path)
    k_q = "model.diffusion_model.middle_block.0.attn.to_q.weight"
    k_o = "model.diffusion_model.middle_block.0.attn.to_out.0.weight"

    with safe_open(str(suite.model_base), framework="numpy") as f:
        q_base = f.get_tensor(k_q)
        o_base = f.get_tensor(k_o)
    with safe_open(str(suite.model_permuted_attn), framework="numpy") as f:
        q_perm = f.get_tensor(k_q)
        o_perm = f.get_tensor(k_o)

    inv_perm = np.argsort(list(suite.permutation))
    q_restored = q_perm.reshape(suite.num_heads, suite.head_dim, 16)[inv_perm].reshape(16, 16)
    o_restored = o_perm.reshape(16, suite.num_heads, suite.head_dim)[:, inv_perm, :].reshape(16, 16)
    assert np.allclose(q_restored, q_base, atol=1e-6)
    assert np.allclose(o_restored, o_base, atol=1e-6)


def test_recipe_document_json_round_trip() -> None:
    from app.schemas.recipe import MergeNode, ModelNode, RecipeDocument

    doc = RecipeDocument(
        architecture_id="anima_29b",
        nodes=[
            ModelNode(id="base", path="D:/Models/base.safetensors"),
            ModelNode(id="a", path="D:/Models/a.safetensors"),
            MergeNode(
                id="out",
                method="weighted_sum",
                inputs=["base", "a"],
                params={"alpha": 0.5},
            ),
        ],
        output_node_id="out",
    )
    raw = doc.model_dump_json()
    restored = RecipeDocument.model_validate_json(raw)
    assert restored.architecture_id == doc.architecture_id
    assert restored.output_node_id == doc.output_node_id
    assert len(restored.nodes) == 3


def test_settings_creates_runtime_dirs_and_never_touches_model_roots(tmp_path: Path) -> None:
    from app.config import Settings

    model_root = tmp_path / "models_ro"
    model_root.mkdir()
    before = list(model_root.rglob("*"))

    settings = Settings(
        model_roots=[model_root],
        output_dir=tmp_path / "outputs",
        temp_dir=tmp_path / "runtime_tmp",
        data_dir=tmp_path / "runtime_data",
    )
    assert settings.output_dir.is_dir()
    assert settings.temp_dir.is_dir()
    assert settings.data_dir.is_dir()
    assert list(model_root.rglob("*")) == before


def test_settings_default_temp_dir_avoids_os_temp() -> None:
    from app.config import Settings

    settings = Settings()
    os_temp = Path(tempfile.gettempdir()).resolve()
    resolved_temp = settings.temp_dir.resolve()
    assert resolved_temp != os_temp
    assert os_temp not in resolved_temp.parents
    assert not str(resolved_temp).lower().startswith(r"c:\temp")
