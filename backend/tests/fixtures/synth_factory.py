"""Deterministic synthetic checkpoint, adapter, GGUF, and controlled math fixture factory.

All generated fixtures stay tiny (< 100 KB, strictly < 300 KB) so the entire test suite runs
in seconds with zero real multi-GB model files on disk.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

ALL_ARCH_IDS: tuple[str, ...] = (
    "sd15",
    "sdxl",
    "flux1",
    "flux2",
    "anima_2b",
    "anima_29b",
    "anima_38b",
    "moss_image_5b",
)

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_STRING = 8


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _w(rng: np.random.Generator, shape: tuple[int, ...], scale: float = 0.05) -> np.ndarray:
    return (rng.standard_normal(shape) * scale).astype(np.float32)


def _save_st(
    path: Path,
    tensors: dict[str, np.ndarray],
    metadata: dict[str, str] | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path), metadata=metadata or {"format": "pt"})
    return path


def build_arch_tensors(
    arch_id: str,
    seed: int = 100,
    *,
    unfused_qkv: bool = False,
) -> dict[str, np.ndarray]:
    """Return a minimal deterministic tensor dict matching ONLY `arch_id`."""
    rng = _rng(seed)
    t: dict[str, np.ndarray] = {}

    if arch_id == "sd15":
        t["model.diffusion_model.time_embed.0.weight"] = _w(rng, (8, 8))
        t["model.diffusion_model.out.2.weight"] = _w(rng, (4, 8))
        for i in range(12):
            t[f"model.diffusion_model.input_blocks.{i}.0.weight"] = _w(rng, (8, 8))
        t["model.diffusion_model.input_blocks.0.0.bias"] = _w(rng, (320,))
        t["model.diffusion_model.middle_block.0.weight"] = _w(rng, (8, 8))
        for i in range(12):
            t[f"model.diffusion_model.output_blocks.{i}.0.weight"] = _w(rng, (8, 8))
        t["cond_stage_model.transformer.text_model.final_layer_norm.weight"] = _w(rng, (8,))
        t["first_stage_model.decoder.conv_out.weight"] = _w(rng, (4, 8))

    elif arch_id == "sdxl":
        t["model.diffusion_model.time_embed.0.weight"] = _w(rng, (8, 8))
        t["model.diffusion_model.label_emb.0.0.weight"] = _w(rng, (8, 8))
        t["model.diffusion_model.label_emb.0.0.bias"] = _w(rng, (1280,))
        t["model.diffusion_model.out.2.weight"] = _w(rng, (4, 8))
        for i in range(9):
            t[f"model.diffusion_model.input_blocks.{i}.0.weight"] = _w(rng, (8, 8))
        t["model.diffusion_model.middle_block.0.weight"] = _w(rng, (8, 8))
        for i in range(9):
            t[f"model.diffusion_model.output_blocks.{i}.0.weight"] = _w(rng, (8, 8))
        t["conditioner.embedders.0.transformer.text_model.final_layer_norm.weight"] = _w(rng, (8,))
        t["conditioner.embedders.1.model.ln_final.weight"] = _w(rng, (8,))
        t["first_stage_model.decoder.conv_out.weight"] = _w(rng, (4, 8))

    elif arch_id == "flux1":
        t["img_in.weight"] = _w(rng, (8, 8))
        t["txt_in.weight"] = _w(rng, (8, 8))
        t["time_in.in_layer.weight"] = _w(rng, (8, 8))
        t["vector_in.in_layer.weight"] = _w(rng, (8, 8))
        t["guidance_in.in_layer.weight"] = _w(rng, (8, 8))
        t["final_layer.linear.weight"] = _w(rng, (8, 8))
        for i in range(19):
            t[f"double_blocks.{i}.img_attn.qkv.weight"] = _w(rng, (8, 8))
        for i in range(38):
            t[f"single_blocks.{i}.linear1.weight"] = _w(rng, (8, 8))

    elif arch_id == "flux2":
        t["img_in.weight"] = _w(rng, (8, 8))
        t["txt_in.weight"] = _w(rng, (8, 8))
        t["time_in.in_layer.weight"] = _w(rng, (8, 8))
        t["guidance_in.in_layer.weight"] = _w(rng, (8, 8))
        t["final_layer.linear.weight"] = _w(rng, (8, 8))
        for i in range(8):
            t[f"double_blocks.{i}.img_attn.qkv.weight"] = _w(rng, (8, 8))
        for i in range(48):
            t[f"single_blocks.{i}.linear1.weight"] = _w(rng, (8, 8))

    elif arch_id in ("anima_2b", "anima_29b", "anima_38b"):
        counts = {"anima_2b": 28, "anima_29b": 40, "anima_38b": 52}
        n_blocks = counts[arch_id]
        t["net.llm_adapter.proj.weight"] = _w(rng, (8, 8))
        t["net.x_embedder.proj.weight"] = _w(rng, (8, 8))
        t["net.t_embedder.mlp.0.weight"] = _w(rng, (8, 8))
        t["net.final_layer.linear.weight"] = _w(rng, (8, 8))
        for i in range(n_blocks):
            t[f"net.blocks.{i}.self_attn.q_proj.weight"] = _w(rng, (8, 8))
            t[f"net.blocks.{i}.adaln_modulation.weight"] = _w(rng, (8, 8))

    elif arch_id == "moss_image_5b":
        t["x_embedder.proj.weight"] = _w(rng, (8, 8))
        t["final_layer.linear.weight"] = _w(rng, (8, 8))
        t["rope.bands"] = np.linspace(0.01, 1.0, 16, dtype=np.float32)
        for i in range(42):
            if unfused_qkv:
                t[f"blocks.{i}.attn.q_proj.weight"] = _w(rng, (8, 8))
                t[f"blocks.{i}.attn.k_proj.weight"] = _w(rng, (8, 8))
                t[f"blocks.{i}.attn.v_proj.weight"] = _w(rng, (8, 8))
            else:
                t[f"blocks.{i}.attn.qkv.weight"] = _w(rng, (24, 8))
    else:
        raise ValueError(f"Unsupported arch_id: {arch_id}")

    return t


def create_arch_fixture(
    out_dir: Path,
    arch_id: str,
    *,
    filename: str | None = None,
    seed: int = 100,
    unfused_qkv: bool = False,
    metadata: dict[str, str] | None = None,
) -> Path:
    tensors = build_arch_tensors(arch_id, seed=seed, unfused_qkv=unfused_qkv)
    fname = filename or f"{arch_id}_synth.safetensors"
    return _save_st(out_dir / fname, tensors, metadata=metadata)


def create_adapter_fixtures(out_dir: Path) -> dict[str, Path]:
    """Create SDXL LoRA, SDXL LoKr, and Anima LoRA synthetic adapter files."""
    rng = _rng(701)
    paths: dict[str, Path] = {}

    sdxl_lora = {
        "lora_unet_input_blocks_0_0.lora_down.weight": _w(rng, (4, 8)),
        "lora_unet_input_blocks_0_0.lora_up.weight": _w(rng, (8, 4)),
        "lora_unet_input_blocks_0_0.alpha": np.array(4.0, dtype=np.float32),
        "lora_unet_middle_block_0.lora_down.weight": _w(rng, (4, 8)),
        "lora_unet_middle_block_0.lora_up.weight": _w(rng, (8, 4)),
        "lora_unet_middle_block_0.alpha": np.array(4.0, dtype=np.float32),
    }
    paths["sdxl_lora"] = _save_st(out_dir / "sdxl_lora_synth.safetensors", sdxl_lora)

    sdxl_lokr = {
        "lycoris_input_blocks_0_0.lokr_w1": _w(rng, (2, 2)),
        "lycoris_input_blocks_0_0.lokr_w2": _w(rng, (4, 4)),
        "lycoris_input_blocks_0_0.alpha": np.array(4.0, dtype=np.float32),
    }
    paths["sdxl_lokr"] = _save_st(out_dir / "sdxl_lokr_synth.safetensors", sdxl_lokr)

    anima_lora = {
        "lora_unet_blocks_0_self_attn_q_proj.lora_down.weight": _w(rng, (4, 8)),
        "lora_unet_blocks_0_self_attn_q_proj.lora_up.weight": _w(rng, (8, 4)),
        "lora_unet_blocks_0_self_attn_q_proj.alpha": np.array(4.0, dtype=np.float32),
    }
    paths["anima_lora"] = _save_st(out_dir / "anima_lora_synth.safetensors", anima_lora)
    return paths


def create_variant_fixtures(out_dir: Path) -> dict[str, Path]:
    """Create variant checkpoints: rescaled FP16, INT8 ConvRot, unfused QKV, GGUF, pickle."""
    rng = _rng(801)
    paths: dict[str, Path] = {}

    sdxl_t = {k: v.astype(np.float16) for k, v in build_arch_tensors("sdxl", seed=802).items()}
    paths["sdxl_rescaled_fp16"] = _save_st(
        out_dir / "sdxl_rescaled_fp16.safetensors",
        sdxl_t,
        metadata={"format": "pt", "modelspec.fp16_rescaled": "true"},
    )

    moss_i8: dict[str, np.ndarray] = {
        "x_embedder.proj.weight": _w(rng, (8, 8)).astype(np.float16),
        "final_layer.linear.weight": _w(rng, (8, 8)).astype(np.float16),
        "rope.bands": np.linspace(0.01, 1.0, 16, dtype=np.float32),
    }
    for i in range(42):
        moss_i8[f"blocks.{i}.attn.qkv.weight"] = rng.integers(-127, 127, size=(24, 8), dtype=np.int8)
        moss_i8[f"blocks.{i}.attn.qkv.weight_scale"] = np.ones((24, 1), dtype=np.float16)
    paths["moss_int8_convrot"] = _save_st(
        out_dir / "moss_int8_convrot.safetensors",
        moss_i8,
        metadata={"format": "pt", "quantization.int8_convrot": "true"},
    )

    paths["moss_unfused_qkv"] = create_arch_fixture(
        out_dir,
        "moss_image_5b",
        filename="moss_unfused_qkv.safetensors",
        seed=803,
        unfused_qkv=True,
    )

    paths["valid_gguf"] = write_valid_gguf(out_dir / "valid_mini.gguf")
    paths["corrupt_gguf"] = write_corrupt_gguf(out_dir / "corrupt_bad.gguf")

    pkl_path = out_dir / "forbidden_legacy.ckpt"
    pkl_path.parent.mkdir(parents=True, exist_ok=True)
    pkl_path.write_bytes(b"\x80\x02}q\x00.")
    paths["pickle_ckpt"] = pkl_path

    return paths


def _gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def write_valid_gguf(path: Path) -> Path:
    """Write a minimal structurally valid GGUF v3 file (< 1 KB)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray()
    buf += GGUF_MAGIC
    buf += struct.pack("<IQQ", GGUF_VERSION, 1, 2)
    buf += _gguf_str("general.architecture") + struct.pack("<I", GGUF_TYPE_STRING) + _gguf_str("flux")
    buf += _gguf_str("general.quantization_version") + struct.pack("<II", GGUF_TYPE_UINT32, 2)
    buf += _gguf_str("double_blocks.0.img_attn.qkv.weight")
    buf += struct.pack("<IQQIQ", 2, 8, 8, 0, 0)
    pad = (32 - (len(buf) % 32)) % 32
    buf += b"\x00" * pad
    buf += np.zeros((8, 8), dtype=np.float32).tobytes()
    path.write_bytes(bytes(buf))
    return path


def write_corrupt_gguf(path: Path) -> Path:
    """Write a deliberately corrupt GGUF file (bad magic + bogus counts)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = b"BAD!" + struct.pack("<IQQ", 99, 1_000_000, 1_000_000) + b"\xff" * 16
    path.write_bytes(payload)
    return path


@dataclass(frozen=True)
class ControlledSuite:
    """Mathematically controlled SDXL checkpoints for exact algorithm & diagnostic proofs."""

    model_base: Path
    model_a: Path
    model_b: Path
    model_rank4: Path
    model_permuted_attn: Path
    model_nan: Path
    permutation: tuple[int, ...]
    num_heads: int = 4
    head_dim: int = 4


def create_controlled_suite(out_dir: Path) -> ControlledSuite:
    """Create SDXL checkpoints with orthogonal/aligned/opposite, rank-4, permuted-head, and NaN tensors."""
    rng = _rng(4242)
    base = build_arch_tensors("sdxl", seed=4242)

    k_orth = "model.diffusion_model.input_blocks.0.0.weight"
    k_align = "model.diffusion_model.input_blocks.1.0.weight"
    k_opp = "model.diffusion_model.input_blocks.2.0.weight"
    k_rank4 = "model.diffusion_model.input_blocks.3.0.weight"
    k_attn_q = "model.diffusion_model.middle_block.0.attn.to_q.weight"
    k_attn_k = "model.diffusion_model.middle_block.0.attn.to_k.weight"
    k_attn_v = "model.diffusion_model.middle_block.0.attn.to_v.weight"
    k_attn_o = "model.diffusion_model.middle_block.0.attn.to_out.0.weight"

    for k in (k_orth, k_align, k_opp, k_rank4, k_attn_q, k_attn_k, k_attn_v, k_attn_o):
        base[k] = _w(rng, (16, 16), scale=0.2)

    da_orth = _w(rng, (16, 16), scale=0.2)
    db_orth = _w(rng, (16, 16), scale=0.2)
    dot = float(np.sum(da_orth * db_orth))
    denom = float(np.sum(da_orth * da_orth))
    db_orth = (db_orth - (dot / denom) * da_orth).astype(np.float32)

    da_align = _w(rng, (16, 16), scale=0.2)
    db_align = (1.5 * da_align).astype(np.float32)

    da_opp = _w(rng, (16, 16), scale=0.2)
    db_opp = (-1.0 * da_opp).astype(np.float32)

    t_a = {k: v.copy() for k, v in base.items()}
    t_b = {k: v.copy() for k, v in base.items()}
    t_a[k_orth] = (base[k_orth] + da_orth).astype(np.float32)
    t_b[k_orth] = (base[k_orth] + db_orth).astype(np.float32)
    t_a[k_align] = (base[k_align] + da_align).astype(np.float32)
    t_b[k_align] = (base[k_align] + db_align).astype(np.float32)
    t_a[k_opp] = (base[k_opp] + da_opp).astype(np.float32)
    t_b[k_opp] = (base[k_opp] + db_opp).astype(np.float32)

    u_mat = _w(rng, (16, 4), scale=0.5)
    v_mat = _w(rng, (4, 16), scale=0.5)
    t_rank4 = {k: v.copy() for k, v in base.items()}
    t_rank4[k_rank4] = (base[k_rank4] + (u_mat @ v_mat)).astype(np.float32)

    perm = (2, 0, 3, 1)
    num_heads = 4
    head_dim = 4
    t_perm = {k: v.copy() for k, v in base.items()}
    for k_proj in (k_attn_q, k_attn_k, k_attn_v):
        reshaped = base[k_proj].reshape(num_heads, head_dim, 16)
        t_perm[k_proj] = reshaped[list(perm)].reshape(16, 16).astype(np.float32)
    out_reshaped = base[k_attn_o].reshape(16, num_heads, head_dim)
    t_perm[k_attn_o] = out_reshaped[:, list(perm), :].reshape(16, 16).astype(np.float32)

    t_nan = {k: v.copy() for k, v in base.items()}
    t_nan["model.diffusion_model.middle_block.0.weight"][0, 0] = np.nan

    suite_dir = out_dir / "controlled"
    return ControlledSuite(
        model_base=_save_st(suite_dir / "model_base.safetensors", base),
        model_a=_save_st(suite_dir / "model_a.safetensors", t_a),
        model_b=_save_st(suite_dir / "model_b.safetensors", t_b),
        model_rank4=_save_st(suite_dir / "model_rank4.safetensors", t_rank4),
        model_permuted_attn=_save_st(suite_dir / "model_permuted_attn.safetensors", t_perm),
        model_nan=_save_st(suite_dir / "model_nan.safetensors", t_nan),
        permutation=perm,
        num_heads=num_heads,
        head_dim=head_dim,
    )


def create_all_fixtures(out_dir: Path) -> dict[str, Path]:
    """Generate all 8 architecture fixtures + adapters + variants in `out_dir`."""
    out: dict[str, Path] = {}
    for idx, arch_id in enumerate(ALL_ARCH_IDS):
        out[arch_id] = create_arch_fixture(out_dir, arch_id, seed=100 + idx)
    out.update(create_adapter_fixtures(out_dir))
    out.update(create_variant_fixtures(out_dir))
    return out
