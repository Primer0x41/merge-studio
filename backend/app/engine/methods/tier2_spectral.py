"""Tier-2 spectral, frequency-domain, and attention head-alignment methods (FP32).

Methods:
- `extract_lora`: Truncated SVD low-rank adapter extraction and streaming checkpoint export.
- `crossover`: Frequency-domain (DCT/FFT) low/high-band tensor crossover with strict boundaries.
- `balance_attention`: Joint Q/K/V/O Hungarian attention head-permutation alignment.
"""

from __future__ import annotations

import contextlib
import gc
import math
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from scipy.fft import dctn, idctn
from scipy.optimize import linear_sum_assignment
from sd_mecha.extensions.merge_methods import Parameter, Return, merge_method
from torch import Tensor

from app.engine.precision import (
    canonical_dtype_name,
    is_tensor_finite,
    resolve_output_dtype,
    to_math_tensor,
)
from app.engine.prefix_remap import build_prefix_alignment

_ZERO_EPS = 1e-12

_ATTN_KEY_PATTERNS: tuple[tuple[re.Pattern[str], str, bool], ...] = (
    (re.compile(r"^(?P<prefix>.+\.(?:attn1|attn2|attn))\.to_q\.weight$"), "diffusers_to", False),
    (re.compile(r"^(?P<prefix>.+\.(?:attn1|attn2|attn))\.to_k\.weight$"), "diffusers_to", False),
    (re.compile(r"^(?P<prefix>.+\.(?:attn1|attn2|attn))\.to_v\.weight$"), "diffusers_to", False),
    (
        re.compile(r"^(?P<prefix>.+\.(?:attn1|attn2|attn))\.to_out\.0\.weight$"),
        "diffusers_to",
        True,
    ),
    (
        re.compile(
            r"^(?P<prefix>.+\.(?:self_attn|cross_attn|attn|img_attn|txt_attn))\.q_proj\.weight$"
        ),
        "proj",
        False,
    ),
    (
        re.compile(
            r"^(?P<prefix>.+\.(?:self_attn|cross_attn|attn|img_attn|txt_attn))\.k_proj\.weight$"
        ),
        "proj",
        False,
    ),
    (
        re.compile(
            r"^(?P<prefix>.+\.(?:self_attn|cross_attn|attn|img_attn|txt_attn))\.v_proj\.weight$"
        ),
        "proj",
        False,
    ),
    (
        re.compile(
            r"^(?P<prefix>.+\.(?:self_attn|cross_attn|attn|img_attn|txt_attn))"
            r"\.(?:o_proj|output_proj|proj)\.weight$"
        ),
        "proj",
        True,
    ),
)


def _alpha_scalar(alpha: Tensor | float) -> float:
    if isinstance(alpha, Tensor):
        return float(alpha.detach().reshape(-1)[0].item())
    return float(alpha)


def _cleanup_tmp(path: Path, retries: int = 10, delay_s: float = 0.05) -> None:
    for attempt in range(retries):
        gc.collect()
        try:
            if path.exists():
                path.unlink(missing_ok=True)
            return
        except OSError:
            if attempt == retries - 1:
                return
            time.sleep(delay_s)


def _parse_attention_key(key: str) -> tuple[str, str, bool] | None:
    """Return `(group_prefix, kind, is_output_proj)` if `key` is a Q/K/V/O attention weight."""
    for rx, kind, is_out in _ATTN_KEY_PATTERNS:
        match = rx.match(key)
        if match is not None:
            return match.group("prefix"), kind, is_out
    return None


def _group_member_keys(
    prefix: str, kind: str, available_keys: set[str]
) -> tuple[list[str], set[str]]:
    if kind == "diffusers_to":
        candidates = [
            f"{prefix}.to_q.weight",
            f"{prefix}.to_k.weight",
            f"{prefix}.to_v.weight",
            f"{prefix}.to_out.0.weight",
        ]
        out_keys = {f"{prefix}.to_out.0.weight"}
    else:
        out_candidates = [
            f"{prefix}.o_proj.weight",
            f"{prefix}.output_proj.weight",
            f"{prefix}.proj.weight",
        ]
        candidates = [
            f"{prefix}.q_proj.weight",
            f"{prefix}.k_proj.weight",
            f"{prefix}.v_proj.weight",
            *out_candidates,
        ]
        out_keys = set(out_candidates)
    present = [k for k in candidates if k in available_keys]
    return present, out_keys


def extract_lora_factors(
    delta: Tensor,
    rank: int = 16,
    *,
    svd_eps: float = 1e-8,
) -> tuple[Tensor, Tensor, float]:
    """Factorize a 2D+ weight delta into `(lora_down, lora_up, alpha)` via FP32 SVD."""
    if rank < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")
    df = to_math_tensor(delta)
    if df.ndim < 2:
        raise ValueError(
            f"extract_lora_factors requires at least a 2D tensor, got shape {tuple(df.shape)}"
        )

    out_features = df.shape[0]
    mat = df.reshape(out_features, -1)
    if mat.shape[0] == 0 or mat.shape[1] == 0:
        raise ValueError(f"Cannot factorize empty tensor with shape {tuple(df.shape)}")

    u, s, vh = torch.linalg.svd(mat, full_matrices=False)
    eff_rank = max(1, min(int(rank), int(s.shape[0])))

    s_top = s[:eff_rank].clamp_min(0.0)
    if float(s_top[0].item()) < svd_eps:
        lora_up = torch.zeros((out_features, eff_rank), dtype=torch.float32, device=df.device)
        lora_down = torch.zeros((eff_rank, mat.shape[1]), dtype=torch.float32, device=df.device)
        return lora_down, lora_up, float(eff_rank)

    sqrt_s = torch.sqrt(s_top)
    lora_up = (u[:, :eff_rank] * sqrt_s.unsqueeze(0)).contiguous()
    lora_down = (vh[:eff_rank, :] * sqrt_s.unsqueeze(1)).contiguous()
    return lora_down, lora_up, float(eff_rank)


def extract_lora_tensor(
    base: Tensor,
    tuned: Tensor,
    alpha: float = 1.0,
    *,
    rank: int = 16,
    svd_eps: float = 1e-8,
    skip_1d: bool = False,
) -> Tensor:
    """Apply rank-`rank` SVD projection of `(tuned - base)` onto `base` in FP32."""
    if rank < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")
    basef = to_math_tensor(base)
    if math.isclose(alpha, 0.0, abs_tol=1e-12):
        return basef.clone()

    tunedf = to_math_tensor(tuned, device=basef.device)
    delta = tunedf - basef
    if delta.ndim < 2:
        return basef.clone() if skip_1d else basef + alpha * delta

    if float(torch.linalg.vector_norm(delta).item()) < svd_eps:
        return basef.clone()

    lora_down, lora_up, lora_alpha = extract_lora_factors(delta, rank=rank, svd_eps=svd_eps)
    scale = lora_alpha / float(lora_down.shape[0])
    recon = (lora_up @ lora_down).reshape_as(delta) * scale
    return basef + alpha * recon


def extract_lora_checkpoint(
    base_path: str | Path,
    tuned_path: str | Path,
    output_path: str | Path,
    *,
    rank: int = 16,
    key_prefix: str = "lora_unet_",
    min_delta_norm: float = 1e-8,
    dtype: str = "fp32",
) -> dict[str, Any]:
    """Stream key-by-key SVD LoRA extraction from `(base, tuned)` to an atomic `.safetensors`."""
    if rank < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")
    out_dtype = resolve_output_dtype(dtype)
    out_path = Path(output_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f".{out_path.name}.{uuid.uuid4().hex[:12]}.tmp"

    lora_tensors: dict[str, Tensor] = {}
    keys_extracted = 0

    try:
        with (
            safe_open(str(base_path), framework="pt", device="cpu") as f_base,
            safe_open(str(tuned_path), framework="pt", device="cpu") as f_tuned,
        ):
            common_keys = sorted(set(f_base.keys()) & set(f_tuned.keys()))
            for key in common_keys:
                base_t = f_base.get_tensor(key)
                tuned_t = f_tuned.get_tensor(key)
                if base_t.ndim < 2 or base_t.shape != tuned_t.shape:
                    continue
                delta = tuned_t.to(torch.float32) - base_t.to(torch.float32)
                if float(torch.linalg.vector_norm(delta).item()) < min_delta_norm:
                    continue
                lora_down, lora_up, lora_alpha = extract_lora_factors(
                    delta, rank=rank, svd_eps=min_delta_norm
                )
                if not (is_tensor_finite(lora_down) and is_tensor_finite(lora_up)):
                    raise RuntimeError(f"Non-finite SVD factor encountered for key '{key}'.")
                stem = key.removesuffix(".weight").replace(".", "_")
                if key_prefix and not stem.startswith(key_prefix):
                    stem = f"{key_prefix}{stem}"
                lora_tensors[f"{stem}.lora_down.weight"] = lora_down.to(out_dtype).contiguous()
                lora_tensors[f"{stem}.lora_up.weight"] = lora_up.to(out_dtype).contiguous()
                lora_tensors[f"{stem}.alpha"] = torch.tensor(lora_alpha, dtype=torch.float32)
                keys_extracted += 1
                del base_t, tuned_t, delta

        metadata = {
            "format": "pt",
            "mergestudio_op": "extract_lora",
            "rank": str(rank),
            "dtype": canonical_dtype_name(out_dtype),
            "keys_extracted": str(keys_extracted),
        }
        save_file(lora_tensors, str(tmp_path), metadata=metadata)
        os.replace(tmp_path, out_path)
        return {
            "output_path": str(out_path),
            "keys_extracted": keys_extracted,
            "rank": rank,
            "dtype": canonical_dtype_name(out_dtype),
        }
    except BaseException:
        with contextlib.suppress(Exception):
            _cleanup_tmp(tmp_path)
        raise


def _normalized_radius_grid(shape: tuple[int, ...], *, centered: bool) -> np.ndarray:
    axes: list[np.ndarray] = []
    for size in shape:
        if size <= 1:
            axes.append(np.zeros(size, dtype=np.float64))
            continue
        if centered:
            freqs = np.abs(np.fft.fftshift(np.fft.fftfreq(size)))
            max_f = float(freqs.max())
            axes.append(freqs / max_f if max_f > 0.0 else np.zeros(size, dtype=np.float64))
        else:
            axes.append(np.linspace(0.0, 1.0, size, dtype=np.float64))

    grids = np.meshgrid(*axes, indexing="ij")
    sq_sum = np.zeros(shape, dtype=np.float64)
    active_dims = 0
    for size, g in zip(shape, grids, strict=True):
        if size > 1:
            sq_sum += g * g
            active_dims += 1
    if active_dims == 0:
        return np.zeros(shape, dtype=np.float64)
    return np.clip(np.sqrt(sq_sum / float(active_dims)), 0.0, 1.0)


def _low_pass_mask(
    shape: tuple[int, ...],
    cutoff: float,
    tilt: float,
    *,
    centered: bool,
) -> np.ndarray:
    if cutoff <= 0.0:
        return np.zeros(shape, dtype=np.float32)
    if cutoff >= 1.0:
        return np.ones(shape, dtype=np.float32)

    radius = _normalized_radius_grid(shape, centered=centered)
    if tilt <= 0.0:
        return (radius <= cutoff).astype(np.float32)

    half = 0.5 * tilt
    lo = max(0.0, cutoff - half)
    hi = min(1.0, cutoff + half)
    if hi <= lo:
        return (radius <= cutoff).astype(np.float32)

    t = np.clip((radius - lo) / (hi - lo), 0.0, 1.0)
    return (0.5 * (1.0 + np.cos(np.pi * t))).astype(np.float32)


def crossover_tensor(
    a: Tensor,
    b: Tensor,
    alpha: float = 1.0,
    *,
    cutoff: float = 0.5,
    mode: str = "dct",
    tilt: float = 0.0,
) -> Tensor:
    """Frequency-domain crossover taking low frequencies from `a` and high frequencies from `b`."""
    if mode not in ("dct", "fft"):
        raise ValueError(f"Unsupported crossover mode: {mode!r} (expected 'dct' or 'fft')")
    if cutoff < 0.0 or cutoff > 1.0:
        raise ValueError(f"cutoff must be within [0.0, 1.0], got {cutoff}")
    if tilt < 0.0 or tilt > 1.0:
        raise ValueError(f"tilt must be within [0.0, 1.0], got {tilt}")

    af = to_math_tensor(a)
    if math.isclose(alpha, 0.0, abs_tol=1e-12):
        return af.clone()
    bf = to_math_tensor(b, device=af.device)

    if af.numel() == 0:
        return af.clone()

    if math.isclose(cutoff, 0.0, abs_tol=1e-12):
        hybrid = bf.clone()
    elif math.isclose(cutoff, 1.0, abs_tol=1e-12) or af.ndim == 0:
        hybrid = af.clone()
    elif mode == "dct":
        a_np = af.detach().cpu().numpy().astype(np.float64, copy=False)
        b_np = bf.detach().cpu().numpy().astype(np.float64, copy=False)
        spec_a = dctn(a_np, type=2, norm="ortho")
        spec_b = dctn(b_np, type=2, norm="ortho")
        mask = _low_pass_mask(af.shape, float(cutoff), float(tilt), centered=False).astype(
            np.float64
        )
        mixed_spec = mask * spec_a + (1.0 - mask) * spec_b
        hybrid_np = idctn(mixed_spec, type=2, norm="ortho").astype(np.float32)
        hybrid = torch.from_numpy(hybrid_np).to(device=af.device, dtype=torch.float32)
    else:
        spec_a = torch.fft.fftshift(torch.fft.fftn(af))
        spec_b = torch.fft.fftshift(torch.fft.fftn(bf))
        mask_np = _low_pass_mask(af.shape, float(cutoff), float(tilt), centered=True)
        mask_t = torch.from_numpy(mask_np).to(device=af.device, dtype=torch.float32)
        mixed_spec = mask_t * spec_a + (1.0 - mask_t) * spec_b
        hybrid = torch.fft.ifftn(torch.fft.ifftshift(mixed_spec)).real.to(torch.float32)

    if math.isclose(alpha, 1.0, abs_tol=1e-12):
        return hybrid
    return torch.lerp(af, hybrid, float(alpha))


def compute_head_permutation(
    ref_heads: Tensor,
    cand_heads: Tensor,
) -> tuple[int, ...]:
    """Return `perm` minimizing head assignment cost so `cand_heads[perm]` aligns to `ref_heads`."""
    rf = to_math_tensor(ref_heads)
    cf = to_math_tensor(cand_heads, device=rf.device)
    if rf.shape != cf.shape:
        raise ValueError(f"Head tensor shapes must match, got {rf.shape} vs {cf.shape}")
    if rf.ndim < 2 or rf.shape[0] <= 1:
        return tuple(range(int(rf.shape[0])))

    num_heads = int(rf.shape[0])
    r_flat = rf.reshape(num_heads, -1).detach().cpu().numpy().astype(np.float64)
    c_flat = cf.reshape(num_heads, -1).detach().cpu().numpy().astype(np.float64)

    r_norms = np.linalg.norm(r_flat, axis=1, keepdims=True)
    c_norms = np.linalg.norm(c_flat, axis=1, keepdims=True)

    if np.all(r_norms > _ZERO_EPS) and np.all(c_norms > _ZERO_EPS):
        r_unit = r_flat / r_norms
        c_unit = c_flat / c_norms
        cost = 1.0 - (r_unit @ c_unit.T)
    else:
        diff = r_flat[:, None, :] - c_flat[None, :, :]
        cost = np.sum(diff * diff, axis=2)

    _row_ind, col_ind = linear_sum_assignment(cost)
    return tuple(int(idx) for idx in col_ind)


def _apply_head_perm(tensor: Tensor, perm: tuple[int, ...], *, is_output_proj: bool) -> Tensor:
    num_heads = len(perm)
    perm_list = list(perm)
    if is_output_proj:
        out_dim, in_dim = tensor.shape
        head_dim = in_dim // num_heads
        return (
            tensor.reshape(out_dim, num_heads, head_dim)[:, perm_list, :]
            .reshape(out_dim, in_dim)
            .contiguous()
        )
    out_dim, in_dim = tensor.shape
    head_dim = out_dim // num_heads
    return (
        tensor.reshape(num_heads, head_dim, in_dim)[perm_list]
        .reshape(out_dim, in_dim)
        .contiguous()
    )


def _head_signature(tensor: Tensor, num_heads: int, *, is_output_proj: bool) -> Tensor:
    if is_output_proj:
        out_dim, in_dim = tensor.shape
        head_dim = in_dim // num_heads
        return tensor.reshape(out_dim, num_heads, head_dim).permute(1, 2, 0).reshape(num_heads, -1)
    out_dim, in_dim = tensor.shape
    head_dim = out_dim // num_heads
    return tensor.reshape(num_heads, head_dim, in_dim).reshape(num_heads, -1)


def align_attention_group(
    ref_group: dict[str, Tensor],
    cand_group: dict[str, Tensor],
    *,
    num_heads: int = 4,
    output_proj_keys: set[str] | None = None,
) -> tuple[dict[str, Tensor], tuple[int, ...]]:
    """Jointly align Q/K/V/O attention projection tensors via one shared Hungarian permutation."""
    if num_heads < 1:
        raise ValueError(f"num_heads must be >= 1, got {num_heads}")
    common = sorted(set(ref_group) & set(cand_group))
    if not common:
        return {}, tuple(range(num_heads))

    out_keys = output_proj_keys or {
        k
        for k in common
        if k.endswith(".to_out.0.weight")
        or k.endswith(".o_proj.weight")
        or k.endswith(".output_proj.weight")
        or k.endswith(".proj.weight")
    }

    ref_sigs: list[Tensor] = []
    cand_sigs: list[Tensor] = []
    for k in common:
        rf = to_math_tensor(ref_group[k])
        cf = to_math_tensor(cand_group[k], device=rf.device)
        if rf.ndim != 2 or cf.shape != rf.shape:
            continue
        is_out = k in out_keys
        dim_to_split = rf.shape[1] if is_out else rf.shape[0]
        if dim_to_split % num_heads != 0:
            continue
        ref_sigs.append(_head_signature(rf, num_heads, is_output_proj=is_out))
        cand_sigs.append(_head_signature(cf, num_heads, is_output_proj=is_out))

    if not ref_sigs:
        return {k: to_math_tensor(cand_group[k]).clone() for k in common}, tuple(range(num_heads))

    perm = compute_head_permutation(torch.cat(ref_sigs, dim=1), torch.cat(cand_sigs, dim=1))
    aligned: dict[str, Tensor] = {}
    for k in common:
        cf = to_math_tensor(cand_group[k])
        is_out = k in out_keys
        dim_to_split = cf.shape[1] if is_out else cf.shape[0]
        if cf.ndim == 2 and dim_to_split % num_heads == 0:
            aligned[k] = _apply_head_perm(cf, perm, is_output_proj=is_out)
        else:
            aligned[k] = cf.clone()
    return aligned, perm


def balance_attention_tensor(
    a: Tensor,
    b: Tensor,
    alpha: float = 0.5,
    *,
    num_heads: int = 4,
    is_output_proj: bool = False,
    shared_perm: tuple[int, ...] | None = None,
) -> Tensor:
    """Align `b`'s attention heads onto `a` via Hungarian matching (or `shared_perm`), then lerp."""
    if num_heads < 1:
        raise ValueError(f"num_heads must be >= 1, got {num_heads}")
    af = to_math_tensor(a)
    if math.isclose(alpha, 0.0, abs_tol=1e-12):
        return af.clone()
    bf = to_math_tensor(b, device=af.device)

    if af.ndim != 2 or af.shape != bf.shape or num_heads == 1:
        return torch.lerp(af, bf, float(alpha))

    dim_to_split = af.shape[1] if is_output_proj else af.shape[0]
    if dim_to_split % num_heads != 0:
        return torch.lerp(af, bf, float(alpha))

    if shared_perm is not None and len(shared_perm) == num_heads:
        perm = shared_perm
    else:
        ref_sig = _head_signature(af, num_heads, is_output_proj=is_output_proj)
        cand_sig = _head_signature(bf, num_heads, is_output_proj=is_output_proj)
        perm = compute_head_permutation(ref_sig, cand_sig)

    b_aligned = _apply_head_perm(bf, perm, is_output_proj=is_output_proj)
    if math.isclose(alpha, 1.0, abs_tol=1e-12):
        return b_aligned
    return torch.lerp(af, b_aligned, float(alpha))


class LazyAttentionAlignmentCache:
    """Streaming per-group joint Q/K/V/O head-permutation resolver (caches tiny tuples only)."""

    def __init__(self, ref_path: str | Path, cand_path: str | Path, num_heads: int) -> None:
        self.ref_path = Path(ref_path)
        self.cand_path = Path(cand_path)
        self.num_heads = int(num_heads)
        self._lock = threading.Lock()
        self._ref_handle: Any = None
        self._cand_handle: Any = None
        self._common_keys: set[str] | None = None
        self._key_map: dict[str, str] = {}
        self._perm_cache: dict[str, tuple[int, ...] | None] = {}

    def _ensure_open_locked(self) -> tuple[Any, Any, set[str]]:
        if self._ref_handle is None:
            self._ref_handle = safe_open(str(self.ref_path), framework="pt", device="cpu")
        if self._cand_handle is None:
            self._cand_handle = safe_open(str(self.cand_path), framework="pt", device="cpu")
        if self._common_keys is None:
            alignment = build_prefix_alignment(
                self._ref_handle.keys(),
                self._cand_handle.keys(),
            )
            self._key_map = alignment.canonical_to_source
            self._common_keys = set(self._key_map.keys())
        return self._ref_handle, self._cand_handle, self._common_keys

    def get_group_permutation(self, prefix: str, kind: str) -> tuple[int, ...] | None:
        with self._lock:
            if prefix in self._perm_cache:
                return self._perm_cache[prefix]
            f_ref, f_cand, common_keys = self._ensure_open_locked()
            members, out_keys = _group_member_keys(prefix, kind, common_keys)
            if not members:
                self._perm_cache[prefix] = None
                return None

            ref_sigs: list[Tensor] = []
            cand_sigs: list[Tensor] = []
            for k in members:
                rf = to_math_tensor(f_ref.get_tensor(k), device="cpu")
                cf = to_math_tensor(f_cand.get_tensor(self._key_map[k]), device="cpu")
                if rf.ndim != 2 or cf.shape != rf.shape:
                    continue
                is_out = k in out_keys
                dim_to_split = rf.shape[1] if is_out else rf.shape[0]
                if dim_to_split % self.num_heads != 0:
                    continue
                ref_sigs.append(_head_signature(rf, self.num_heads, is_output_proj=is_out))
                cand_sigs.append(_head_signature(cf, self.num_heads, is_output_proj=is_out))
                del rf, cf

            if not ref_sigs:
                self._perm_cache[prefix] = None
                return None

            perm = compute_head_permutation(torch.cat(ref_sigs, dim=1), torch.cat(cand_sigs, dim=1))
            self._perm_cache[prefix] = perm
            return perm

    def close(self) -> None:
        with self._lock:
            self._ref_handle = None
            self._cand_handle = None
            self._common_keys = None
            self._key_map = {}
            self._perm_cache.clear()


class _AttentionAlignmentRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._caches: dict[str, LazyAttentionAlignmentCache] = {}

    def register(self, alignment_id: str, cache: LazyAttentionAlignmentCache) -> None:
        with self._lock:
            self._caches[alignment_id] = cache

    def get(self, alignment_id: str) -> LazyAttentionAlignmentCache | None:
        with self._lock:
            return self._caches.get(alignment_id)

    def remove(self, alignment_id: str) -> None:
        with self._lock:
            cache = self._caches.pop(alignment_id, None)
        if cache is not None:
            cache.close()


_ATTN_ALIGN_CACHES = _AttentionAlignmentRegistry()


def register_attention_alignment(alignment_id: str, cache: LazyAttentionAlignmentCache) -> None:
    """Register a streaming Q/K/V/O attention alignment cache for `ms_balance_attention`."""
    _ATTN_ALIGN_CACHES.register(alignment_id, cache)


def unregister_attention_alignment(alignment_id: str) -> None:
    """Close and remove a registered streaming attention alignment cache."""
    _ATTN_ALIGN_CACHES.remove(alignment_id)


@merge_method(identifier="ms_extract_lora", register=True)
def ms_extract_lora(
    a: Parameter(Tensor, "weight"),
    b: Parameter(Tensor, "weight"),
    alpha: Parameter(Tensor, "param") = 1.0,
    rank: Parameter(int, "param") = 16,
    skip_1d: Parameter(bool, "param") = False,
) -> Return(Tensor, "weight"):
    return extract_lora_tensor(
        a, b, _alpha_scalar(alpha), rank=int(rank), skip_1d=bool(skip_1d)
    )


@merge_method(identifier="ms_crossover", register=True)
def ms_crossover(
    a: Parameter(Tensor, "weight"),
    b: Parameter(Tensor, "weight"),
    alpha: Parameter(Tensor, "param") = 1.0,
    cutoff: Parameter(float, "param") = 0.5,
    mode: Parameter(str, "param") = "dct",
    tilt: Parameter(float, "param") = 0.0,
) -> Return(Tensor, "weight"):
    return crossover_tensor(
        a,
        b,
        _alpha_scalar(alpha),
        cutoff=float(cutoff),
        mode=str(mode),
        tilt=float(tilt),
    )


@merge_method(identifier="ms_balance_attention", register=True)
def ms_balance_attention(
    a: Parameter(Tensor, "weight"),
    b: Parameter(Tensor, "weight"),
    alpha: Parameter(Tensor, "param") = 0.5,
    num_heads: Parameter(int, "param") = 4,
    alignment_id: Parameter(str, "param") = "",
    **kwargs,
) -> Return(Tensor, "weight"):
    alpha_val = _alpha_scalar(alpha)
    af = to_math_tensor(a)
    if math.isclose(alpha_val, 0.0, abs_tol=1e-12):
        return af.clone()
    bf = to_math_tensor(b, device=af.device)

    key = str(kwargs.get("key", ""))
    parsed = _parse_attention_key(key)
    if parsed is None:
        return torch.lerp(af, bf, alpha_val)

    prefix, kind, is_output_proj = parsed
    cache = _ATTN_ALIGN_CACHES.get(str(alignment_id)) if alignment_id else None
    shared_perm = cache.get_group_permutation(prefix, kind) if cache is not None else None
    return balance_attention_tensor(
        af,
        bf,
        alpha_val,
        num_heads=int(num_heads),
        is_output_proj=is_output_proj,
        shared_perm=shared_perm,
    )
