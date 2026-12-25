"""Validated standalone VAE replacement and streaming reader for bundled checkpoints."""

from __future__ import annotations

import threading
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from app.registry.detector import read_safetensors_header

VAE_PREFIXES: tuple[str, ...] = ("first_stage_model.", "vae.")
VAE_COSINE_SIMILARITY_THRESHOLD: float = 0.80
_COSINE_GUARD_ARCHS: frozenset[str] = frozenset({"sdxl", "sd15"})


@dataclass(frozen=True)
class VaeValidationResult:
    """Outcome of validating a standalone replacement VAE against an anchor checkpoint."""

    valid: bool
    error_code: str | None = None
    message: str = ""
    warning_code: str | None = None
    warning: str | None = None
    target_prefix: str | None = None
    matched_keys: int = 0
    total_vae_keys: int = 0
    cosine_similarity: float | None = None


def detect_target_vae_prefix(checkpoint_keys: Iterable[str]) -> str | None:
    """Return the bundled VAE prefix (`first_stage_model.` or `vae.`) if present."""
    for key in checkpoint_keys:
        for prefix in VAE_PREFIXES:
            if key.startswith(prefix):
                return prefix
    return None


def build_vae_key_map(
    checkpoint_keys: Iterable[str],
    vae_keys: Iterable[str],
) -> tuple[str | None, dict[str, str]]:
    """Map target checkpoint VAE keys to source keys in a standalone VAE safetensors file."""
    ckpt_list = list(checkpoint_keys)
    target_prefix = detect_target_vae_prefix(ckpt_list)
    if target_prefix is None:
        return None, {}

    vae_set = set(vae_keys)
    target_vae_keys = [k for k in ckpt_list if k.startswith(target_prefix)]
    mapping: dict[str, str] = {}

    for ckpt_key in target_vae_keys:
        if ckpt_key in vae_set:
            mapping[ckpt_key] = ckpt_key
            continue
        bare = ckpt_key[len(target_prefix) :]
        if bare in vae_set:
            mapping[ckpt_key] = bare
            continue
        for alt_prefix in VAE_PREFIXES:
            alt_key = f"{alt_prefix}{bare}"
            if alt_key in vae_set:
                mapping[ckpt_key] = alt_key
                break

    return target_prefix, mapping


def compute_tensor_cosine_similarity(t1: torch.Tensor, t2: torch.Tensor) -> float:
    """Compute cosine similarity between two flattened tensors in FP32."""
    v1 = t1.detach().reshape(-1).float()
    v2 = t2.detach().reshape(-1).float()
    norm1 = float(torch.linalg.norm(v1).item())
    norm2 = float(torch.linalg.norm(v2).item())
    if norm1 < 1e-8 or norm2 < 1e-8:
        return 1.0 if abs(norm1 - norm2) < 1e-8 else 0.0
    dot = float(torch.dot(v1, v2).item())
    return float(dot / (norm1 * norm2))


def _pick_sample_cosine_key(
    target_prefix: str,
    key_map: dict[str, str],
    anchor_tensors: dict[str, dict[str, Any]],
) -> str | None:
    preferred = f"{target_prefix}encoder.conv_in.weight"
    if preferred in key_map:
        return preferred
    for ckpt_key in sorted(key_map):
        shape = anchor_tensors.get(ckpt_key, {}).get("shape", [])
        if ckpt_key.endswith(".weight") and len(shape) >= 2:
            return ckpt_key
    return next(iter(sorted(key_map)), None)


def validate_replacement_vae(
    vae_path: str | Path,
    anchor_checkpoint_path: str | Path,
    *,
    architecture_id: str | None = None,
    allow_cosine_override: bool = False,
) -> VaeValidationResult:
    """Validate key overlap, tensor shapes, and weight cosine compatibility for a VAE swap."""
    vp = Path(vae_path)
    ap = Path(anchor_checkpoint_path)

    if not vp.exists() or not vp.is_file():
        return VaeValidationResult(
            valid=False,
            error_code="vae_not_found",
            message=f"Replacement VAE file does not exist: {vp.name}",
        )
    if vp.suffix.lower() != ".safetensors":
        return VaeValidationResult(
            valid=False,
            error_code="vae_invalid_format",
            message=f"Replacement VAE '{vp.name}' must be a .safetensors file.",
        )

    try:
        vae_tensors, _vmeta, _vbytes = read_safetensors_header(vp)
    except Exception as exc:
        return VaeValidationResult(
            valid=False,
            error_code="vae_invalid_header",
            message=f"Replacement VAE '{vp.name}' failed header validation: {exc}",
        )

    try:
        anchor_tensors, _ameta, _abytes = read_safetensors_header(ap)
    except Exception as exc:
        return VaeValidationResult(
            valid=False,
            error_code="vae_anchor_unreadable",
            message=f"Could not read anchor checkpoint header for VAE check: {exc}",
        )

    target_prefix, key_map = build_vae_key_map(anchor_tensors.keys(), vae_tensors.keys())
    if target_prefix is None:
        return VaeValidationResult(
            valid=False,
            error_code="vae_not_bundled",
            message=(
                f"Anchor checkpoint '{ap.name}' has no bundled VAE tensors to replace "
                "(standalone DiT checkpoints use an external VAE loader at inference)."
            ),
        )

    total_target_vae = sum(1 for k in anchor_tensors if k.startswith(target_prefix))
    if not key_map:
        return VaeValidationResult(
            valid=False,
            error_code="vae_no_matching_keys",
            message=(
                f"Replacement VAE '{vp.name}' shares 0 matching '{target_prefix}' keys "
                f"with '{ap.name}'."
            ),
            target_prefix=target_prefix,
            matched_keys=0,
            total_vae_keys=total_target_vae,
        )

    for ckpt_key, src_key in key_map.items():
        ref_shape = [int(d) for d in anchor_tensors[ckpt_key]["shape"]]
        rep_shape = [int(d) for d in vae_tensors[src_key]["shape"]]
        if ref_shape != rep_shape:
            return VaeValidationResult(
                valid=False,
                error_code="vae_shape_mismatch",
                message=(
                    f"Replacement VAE '{vp.name}' shape mismatch on '{ckpt_key}': "
                    f"checkpoint expects {ref_shape}, VAE has {rep_shape}."
                ),
                target_prefix=target_prefix,
                matched_keys=len(key_map),
                total_vae_keys=total_target_vae,
            )

    warning_code: str | None = None
    warning: str | None = None
    cosine_sim: float | None = None

    if architecture_id in _COSINE_GUARD_ARCHS:
        sample_key = _pick_sample_cosine_key(target_prefix, key_map, anchor_tensors)
        if sample_key is not None:
            src_key = key_map[sample_key]
            with safe_open(str(ap), framework="pt", device="cpu") as ref_h:
                ref_t = ref_h.get_tensor(sample_key)
            with safe_open(str(vp), framework="pt", device="cpu") as rep_h:
                rep_t = rep_h.get_tensor(src_key)
            cosine_sim = compute_tensor_cosine_similarity(ref_t, rep_t)
            if cosine_sim < VAE_COSINE_SIMILARITY_THRESHOLD:
                if not allow_cosine_override:
                    return VaeValidationResult(
                        valid=False,
                        error_code="vae_cosine_mismatch",
                        message=(
                            f"Replacement VAE '{vp.name}' cosine similarity ({cosine_sim:.3f}) "
                            f"is below the {VAE_COSINE_SIMILARITY_THRESHOLD:.2f} safety floor "
                            "(likely an incompatible SD 1.5 vs SDXL VAE). Enable VAE Cosine "
                            "Override to force baking."
                        ),
                        target_prefix=target_prefix,
                        matched_keys=len(key_map),
                        total_vae_keys=total_target_vae,
                        cosine_similarity=cosine_sim,
                    )
                warning_code = "vae_cosine_overridden"
                warning = (
                    f"Replacement VAE '{vp.name}' has low cosine similarity ({cosine_sim:.3f}); "
                    "proceeding because VAE Cosine Override is enabled."
                )

    if warning is None and len(key_map) < total_target_vae:
        warning_code = "vae_partial_replacement"
        warning = (
            f"Replacement VAE '{vp.name}' matches {len(key_map)}/{total_target_vae} "
            f"'{target_prefix}' keys; remaining VAE keys will pass through from anchor."
        )

    return VaeValidationResult(
        valid=True,
        message=(
            f"Replacement VAE '{vp.name}' validated "
            f"({len(key_map)}/{total_target_vae} keys matched)."
        ),
        warning_code=warning_code,
        warning=warning,
        target_prefix=target_prefix,
        matched_keys=len(key_map),
        total_vae_keys=total_target_vae,
        cosine_similarity=cosine_sim,
    )


class StreamingVaeReader:
    """Thread-safe lazy reader serving replacement VAE tensors keyed by checkpoint key."""

    def __init__(
        self,
        vae_path: str | Path,
        checkpoint_keys: Iterable[str],
    ) -> None:
        self.vae_path = Path(vae_path)
        vae_tensors, _meta, _bytes = read_safetensors_header(self.vae_path)
        self.target_prefix, self._key_map = build_vae_key_map(checkpoint_keys, vae_tensors.keys())
        self._lock = threading.Lock()
        self._handle: Any = None

    def __contains__(self, key: object) -> bool:
        return key in self._key_map

    def __len__(self) -> int:
        return len(self._key_map)

    def read_tensor(self, checkpoint_key: str) -> torch.Tensor:
        src_key = self._key_map[checkpoint_key]
        with self._lock:
            if self._handle is None:
                self._handle = safe_open(str(self.vae_path), framework="pt", device="cpu")
            return self._handle.get_tensor(src_key)

    def close(self) -> None:
        with self._lock:
            self._handle = None
