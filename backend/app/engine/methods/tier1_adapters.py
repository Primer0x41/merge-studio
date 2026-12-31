"""Streaming LoRA, LoHa, LoKr, and DoRA key remapping and folding."""

from __future__ import annotations

import math
import re
import threading
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from sd_mecha.extensions.merge_methods import Parameter, Return, merge_method
from torch import Tensor

from app.engine.precision import to_math_tensor
from app.registry.detector import read_safetensors_header
from app.schemas.architecture import ArchProfile

_ADAPTER_SUFFIXES: tuple[str, ...] = (
    ".lora_down.weight",
    ".lora_up.weight",
    ".lora_A.default.weight",
    ".lora_B.default.weight",
    ".lora_A.weight",
    ".lora_B.weight",
    ".hada_w1_a",
    ".hada_w1_b",
    ".hada_w2_a",
    ".hada_w2_b",
    ".hada_t1",
    ".hada_t2",
    ".lokr_w1_a",
    ".lokr_w1_b",
    ".lokr_w2_a",
    ".lokr_w2_b",
    ".lokr_w1",
    ".lokr_w2",
    ".dora_scale",
    ".alpha",
)

_PREFIX_STRIPPERS: tuple[str, ...] = (
    "lora_unet_",
    "lora_transformer_",
    "lora_te1_",
    "lora_te2_",
    "lora_te_",
    "lycoris_",
    "diffusion_model.",
    "model.diffusion_model.",
    "transformer.",
    "net.",
)


@dataclass
class AdapterGroup:
    """Header-grouped tensors belonging to a single adapter layer."""

    stem: str
    adapter_type: str  # "lora" | "loha" | "lokr" | "dora"
    parts: dict[str, str] = field(default_factory=dict)


def _split_stem_and_part(key: str) -> tuple[str, str] | None:
    for suffix in _ADAPTER_SUFFIXES:
        if key.endswith(suffix):
            return key[: -len(suffix)], suffix.lstrip(".")
    return None


def _classify_group(parts: dict[str, str]) -> str:
    if "lokr_w1" in parts or "lokr_w2" in parts or "lokr_w1_a" in parts or "lokr_w2_a" in parts:
        return "lokr"
    if "hada_w1_a" in parts or "hada_w1_b" in parts:
        return "loha"
    if "dora_scale" in parts:
        return "dora"
    return "lora"


def _normalize_token(name: str) -> str:
    """Normalize dots/underscores and remove `.weight` for robust kohya/diffusers matching."""
    cleaned = name.strip()
    if cleaned.endswith(".weight"):
        cleaned = cleaned[: -len(".weight")]
    return re.sub(r"[^a-z0-9]+", "", cleaned.lower())


def _strip_known_prefixes(stem: str) -> str:
    out = stem
    changed = True
    while changed:
        changed = False
        for prefix in _PREFIX_STRIPPERS:
            if out.startswith(prefix):
                out = out[len(prefix) :]
                changed = True
                break
    return out



_ANIMA_BLOCK_RE = re.compile(r"blocks[._](\d+)[._]")
_ANIMA_BLOCK_SPLIT_RE = re.compile(r"blocks[._](\d+)[._](.+)$")
_ANIMA_DOT_BLOCK_RE = re.compile(r"blocks\.(\d+)\.")


def extract_anima_block_indices(keys: Iterable[str]) -> list[int]:
    """Extract sorted unique Anima DiT block indices from checkpoint or adapter keys."""
    indices: set[int] = set()
    for key in keys:
        match = _ANIMA_BLOCK_RE.search(key)
        if match is not None:
            indices.add(int(match.group(1)))
    return sorted(indices)


def map_anima_depth_index(
    target_block: int,
    lora_block_count: int,
    target_block_count: int,
    strategy: str = "exact",
) -> int | None:
    """Map a target Anima block index to its source LoRA block index (bidirectional)."""
    if strategy == "exact":
        return target_block if target_block < lora_block_count else None
    if target_block_count <= 1 or lora_block_count <= 1:
        return 0
    ratio = target_block / (target_block_count - 1)
    mapped_block = int(round(ratio * (lora_block_count - 1)))
    return max(0, min(lora_block_count - 1, mapped_block))


def map_anima_depth_key(
    target_key: str,
    lora_block_count: int,
    target_block_count: int,
    strategy: str = "exact",
) -> str | None:
    """Map a target Anima checkpoint key to its source LoRA block key under depth mismatch."""
    match = _ANIMA_DOT_BLOCK_RE.search(target_key)
    if match is None:
        return target_key
    mapped_block = map_anima_depth_index(
        int(match.group(1)), lora_block_count, target_block_count, strategy
    )
    if mapped_block is None:
        return None
    return _ANIMA_DOT_BLOCK_RE.sub(f"blocks.{mapped_block}.", target_key, count=1)


def _build_target_key_index(target_keys: list[str]) -> tuple[set[str], dict[str, list[str]]]:
    target_set = set(target_keys)
    norm_to_keys: dict[str, list[str]] = {}
    for tk in target_keys:
        if not tk.endswith(".weight"):
            continue
        tk_stripped = _strip_known_prefixes(tk)
        tk_norm = _normalize_token(tk_stripped)
        norm_to_keys.setdefault(tk_norm, []).append(tk)
    return target_set, norm_to_keys


def _match_stem_indexed(
    stem: str,
    target_set: set[str],
    norm_to_keys: dict[str, list[str]],
) -> str | None:
    direct = f"{stem}.weight"
    if direct in target_set:
        return direct

    stripped = _strip_known_prefixes(stem)
    stripped_norm = _normalize_token(stripped)
    full_norm = _normalize_token(stem)

    for candidate_norm in (stripped_norm, full_norm):
        hits = norm_to_keys.get(candidate_norm)
        if hits:
            if len(hits) == 1:
                return hits[0]
            for hit in hits:
                if "diffusion_model" in hit or hit.startswith("net.") or hit.startswith("blocks."):
                    return hit
            return hits[0]

    candidates: list[str] = []
    for tk_norm, hits in norm_to_keys.items():
        if stripped_norm and (tk_norm.endswith(stripped_norm) or stripped_norm.endswith(tk_norm)):
            candidates.extend(hits)
    if len(candidates) == 1:
        return candidates[0]
    return None


def _is_anima_target(target_keys: list[str], profile: ArchProfile | None) -> bool:
    if profile is not None:
        return profile.family == "anima"
    return any("llm_adapter." in k or "adaln_modulation" in k for k in target_keys)


def _build_anima_block_group_index(
    groups: list[AdapterGroup],
) -> dict[tuple[int, str], AdapterGroup]:
    """Index adapter groups by `(block_index, normalized_sublayer)` for bidirectional depth map."""
    out: dict[tuple[int, str], AdapterGroup] = {}
    for group in groups:
        m = _ANIMA_BLOCK_SPLIT_RE.search(group.stem)
        if m is not None:
            blk_idx = int(m.group(1))
            sub_norm = _normalize_token(m.group(2))
            out[(blk_idx, sub_norm)] = group
    return out


def _infer_anima_adapter_depth(
    lora_blocks: list[int],
    metadata: Mapping[str, str],
    target_block_count: int,
    depth_strategy: str,
) -> int:
    """Infer nominal Anima block depth (28/40/52) without misclassifying partial-block LoRAs."""
    if not lora_blocks:
        return 0
    meta_blob = " ".join(
        str(metadata.get(mk, ""))
        for mk in (
            "modelspec.architecture",
            "ss_base_model_version",
            "ss_architecture",
        )
    ).lower()
    if "3.8b" in meta_blob or "38b" in meta_blob:
        return 52
    if "2.9b" in meta_blob or "29b" in meta_blob:
        return 40
    if "2b" in meta_blob:
        return 28

    max_blk = lora_blocks[-1]
    if max_blk >= 40:
        return max(52, max_blk + 1)
    if 28 <= max_blk <= 39:
        return 40
    if len(lora_blocks) >= 24:
        return 28
    if depth_strategy == "interpolate" and target_block_count > 28:
        return 28
    return target_block_count


def resolve_adapter_key_groups(
    adapter_path: str | Path,
    target_keys: list[str],
    *,
    depth_strategy: str = "exact",
    target_components: list[str] | None = None,
    profile: ArchProfile | None = None,
) -> tuple[dict[str, AdapterGroup], bool, int, int]:
    """Map adapter groups to target checkpoint keys using headers only (zero payload loads)."""
    _tensors, metadata, _bytes = read_safetensors_header(Path(adapter_path))
    groups = parse_adapter_groups(adapter_path)
    target_set, norm_index = _build_target_key_index(target_keys)
    matched_map: dict[str, AdapterGroup] = {}
    for group in groups:
        matched = _match_stem_indexed(group.stem, target_set, norm_index)
        if matched is not None:
            matched_map[matched] = group

    depth_remapped = False
    lora_block_count = 0
    target_block_count = 0

    if _is_anima_target(target_keys, profile):
        target_blocks = extract_anima_block_indices(target_keys)
        lora_blocks = extract_anima_block_indices(g.stem for g in groups)
        target_block_count = len(target_blocks)
        if lora_blocks and target_block_count > 0:
            inferred_depth = _infer_anima_adapter_depth(
                lora_blocks, metadata, target_block_count, depth_strategy
            )
            lora_block_count = inferred_depth
            if inferred_depth > 0 and inferred_depth != target_block_count:
                depth_remapped = True
                block_index = _build_anima_block_group_index(groups)
                remapped: dict[str, AdapterGroup] = {}
                for tk in target_keys:
                    m = _ANIMA_BLOCK_SPLIT_RE.search(tk)
                    if m is None:
                        if tk in matched_map:
                            remapped[tk] = matched_map[tk]
                        continue
                    target_blk = int(m.group(1))
                    sub_norm = _normalize_token(m.group(2))
                    src_blk = map_anima_depth_index(
                        target_blk, inferred_depth, target_block_count, depth_strategy
                    )
                    if src_blk is not None:
                        grp = block_index.get((src_blk, sub_norm))
                        if grp is not None:
                            remapped[tk] = grp
                matched_map = remapped

    if target_components is not None and profile is not None:
        allowed_ids = set(target_components)
        allowed_patterns = [
            re.compile(comp.pattern)
            for comp in profile.components
            if comp.id in allowed_ids
        ]
        matched_map = {
            tk: grp
            for tk, grp in matched_map.items()
            if any(rx.search(tk) for rx in allowed_patterns)
        }

    return matched_map, depth_remapped, lora_block_count, target_block_count


def _check_group_header_shape(
    tk: str,
    grp: AdapterGroup,
    base_shape: list[int],
    tensors: Mapping[str, Mapping[str, Any]],
) -> str | None:
    """Validate linear, Conv2D, LoHa, LoKr, and DoRA tensor dimensions from headers only."""
    parts = grp.parts
    expected_numel = math.prod(base_shape)

    def _shape(part_name: str) -> list[int] | None:
        key = parts.get(part_name)
        if not key or key not in tensors:
            return None
        return [int(d) for d in tensors[key]["shape"]]

    dora_s = _shape("dora_scale")
    if dora_s is not None and (not dora_s or dora_s[0] != base_shape[0]):
        return f"'{tk}' expects DoRA scale dim {base_shape[0]}, adapter has {dora_s}"

    if grp.adapter_type == "lokr":
        w1_a, w1_b, w1 = _shape("lokr_w1_a"), _shape("lokr_w1_b"), _shape("lokr_w1")
        w2_a, w2_b, w2 = _shape("lokr_w2_a"), _shape("lokr_w2_b"), _shape("lokr_w2")
        s1 = [w1_a[0], w1_b[1]] if (w1_a and w1_b and len(w1_a) >= 2 and len(w1_b) >= 2) else w1
        if w2_a and w2_b and len(w2_a) >= 2 and len(w2_b) >= 2:
            s2 = [w2_a[0], math.prod(w2_b[1:])] if len(w2_a) == 4 else [w2_a[0], w2_b[1]]
        else:
            s2 = w2
        if s1 and s2:
            kron_numel = math.prod(s1) * math.prod(s2)
            if kron_numel != expected_numel:
                return (
                    f"'{tk}' expects {expected_numel} elements ({tuple(base_shape)}), "
                    f"LoKr delta produces {kron_numel} elements"
                )
            if len(s1) >= 2 and len(s2) >= 2 and s1[0] * s2[0] != base_shape[0]:
                return (
                    f"'{tk}' expects out_dim {base_shape[0]}, "
                    f"LoKr delta has {s1[0] * s2[0]}"
                )
        return None

    if grp.adapter_type == "loha":
        w1_a, w1_b = _shape("hada_w1_a"), _shape("hada_w1_b")
        t1 = _shape("hada_t1")
        if t1 and w1_a and w1_b and len(t1) == 4 and len(w1_a) >= 2 and len(w1_b) >= 2:
            delta_shape = [w1_a[1], w1_b[1], t1[2], t1[3]]
            if delta_shape != base_shape and math.prod(delta_shape) != expected_numel:
                return (
                    f"'{tk}' expects {tuple(base_shape)}, "
                    f"LoHa Tucker delta has {tuple(delta_shape)}"
                )
        elif w1_a and w1_b and len(w1_a) >= 2 and len(w1_b) >= 2:
            out_dim, in_dim = w1_a[0], w1_b[1]
            if out_dim * in_dim != expected_numel or out_dim != base_shape[0]:
                return (
                    f"'{tk}' expects {tuple(base_shape)}, "
                    f"LoHa delta has ({out_dim}, {in_dim})"
                )
        return None

    down_s = (
        _shape("lora_down.weight")
        or _shape("lora_A.weight")
        or _shape("lora_A.default.weight")
    )
    up_s = (
        _shape("lora_up.weight")
        or _shape("lora_B.weight")
        or _shape("lora_B.default.weight")
    )
    if down_s and up_s and len(down_s) >= 2 and len(up_s) >= 2:
        out_dim, in_dim = up_s[0], down_s[1]
        if out_dim != base_shape[0] or in_dim != base_shape[1]:
            return (
                f"'{tk}' expects ({base_shape[0]}, {base_shape[1]}), "
                f"adapter has ({out_dim}, {in_dim})"
            )
        if len(base_shape) == 4 and len(down_s) == 4 and len(up_s) == 4:
            if up_s[2:] == [1, 1]:
                delta_shape = [up_s[0], down_s[1], down_s[2], down_s[3]]
            else:
                delta_shape = [up_s[0], down_s[1], *down_s[2:]]
            if delta_shape != base_shape and math.prod(delta_shape) != expected_numel:
                return (
                    f"'{tk}' expects Conv2D shape {tuple(base_shape)}, "
                    f"adapter produces {tuple(delta_shape)}"
                )
    return None


def validate_adapter_compatibility(
    adapter_path: str | Path,
    target_shapes: Mapping[str, list[int]],
    *,
    depth_strategy: str = "exact",
    target_components: list[str] | None = None,
    profile: ArchProfile | None = None,
) -> tuple[int, str | None]:
    """Header-only preflight check verifying adapter key overlap and linear/conv/LyCORIS shapes."""
    tensors, _meta, _bytes = read_safetensors_header(Path(adapter_path))
    matched_map, _remapped, _lb, _tb = resolve_adapter_key_groups(
        adapter_path,
        list(target_shapes.keys()),
        depth_strategy=depth_strategy,
        target_components=target_components,
        profile=profile,
    )
    for tk, grp in matched_map.items():
        base_shape = target_shapes.get(tk)
        if not base_shape or len(base_shape) < 2:
            continue
        err = _check_group_header_shape(tk, grp, base_shape, tensors)
        if err is not None:
            return len(matched_map), err
    return len(matched_map), None


def match_adapter_key_to_target(stem: str, target_keys: list[str]) -> str | None:
    """Map an adapter stem to its matching target checkpoint `.weight` key."""
    target_set = set(target_keys)
    direct = f"{stem}.weight"
    if direct in target_set:
        return direct

    stripped = _strip_known_prefixes(stem)
    stripped_norm = _normalize_token(stripped)
    full_norm = _normalize_token(stem)

    norm_to_keys: dict[str, list[str]] = {}
    for tk in target_keys:
        if not tk.endswith(".weight"):
            continue
        tk_stripped = _strip_known_prefixes(tk)
        tk_norm = _normalize_token(tk_stripped)
        norm_to_keys.setdefault(tk_norm, []).append(tk)

    for candidate_norm in (stripped_norm, full_norm):
        hits = norm_to_keys.get(candidate_norm)
        if hits:
            if len(hits) == 1:
                return hits[0]
            for h in hits:
                if "diffusion_model" in h or h.startswith("net.") or h.startswith("blocks."):
                    return h
            return hits[0]

    candidates: list[str] = []
    for tk_norm, hits in norm_to_keys.items():
        if stripped_norm and (tk_norm.endswith(stripped_norm) or stripped_norm.endswith(tk_norm)):
            candidates.extend(hits)
    if len(candidates) == 1:
        return candidates[0]
    return None


def parse_adapter_groups(adapter_path: str | Path) -> list[AdapterGroup]:
    """Read ONLY the safetensors header to group adapter layer keys (zero payload loads)."""
    tensors, _meta, _bytes = read_safetensors_header(Path(adapter_path))
    grouped: dict[str, dict[str, str]] = {}
    for key in tensors:
        split = _split_stem_and_part(key)
        if split is None:
            continue
        stem, part = split
        grouped.setdefault(stem, {})[part] = key
    return [
        AdapterGroup(stem=stem, adapter_type=_classify_group(parts), parts=parts)
        for stem, parts in sorted(grouped.items())
    ]


def _get_alpha_scale(handle: Any, group: AdapterGroup, rank: int) -> float:
    if rank <= 0:
        return 1.0
    if "alpha" not in group.parts:
        return 1.0
    raw = handle.get_tensor(group.parts["alpha"])
    alpha_val = float(raw.detach().to(dtype=torch.float32).reshape(-1)[0].item())
    return alpha_val / float(rank)


def compute_adapter_delta(
    handle: Any,
    group: AdapterGroup,
    *,
    device: torch.device | str = "cpu",
    target_shape: tuple[int, ...] | None = None,
) -> Tensor:
    """Compute a single layer's FP32 weight delta directly from an open `safe_open` handle."""
    parts = group.parts
    dev = torch.device(device)

    def _load(part_name: str) -> Tensor:
        return to_math_tensor(handle.get_tensor(parts[part_name]), device=dev)

    if group.adapter_type == "lokr":
        factored_w1 = "lokr_w1_a" in parts and "lokr_w1_b" in parts
        factored_w2 = "lokr_w2_a" in parts and "lokr_w2_b" in parts
        if factored_w1:
            w1_a = _load("lokr_w1_a")
            w1_b = _load("lokr_w1_b")
            w1 = w1_a @ w1_b
            rank = int(w1_a.shape[1])
        else:
            w1 = _load("lokr_w1")
            rank = 0

        if factored_w2:
            w2_a = _load("lokr_w2_a")
            w2_b = _load("lokr_w2_b")
            if w2_a.ndim == 4:
                w2 = (w2_a.flatten(1) @ w2_b.flatten(1)).reshape(w2_a.shape[0], -1)
            else:
                w2 = w2_a @ w2_b
            rank = rank or int(w2_a.shape[1])
        else:
            w2 = _load("lokr_w2")

        while w1.ndim < w2.ndim:
            w1 = w1.unsqueeze(-1)
        delta = torch.kron(w1, w2)
        if rank > 0:
            scale = _get_alpha_scale(handle, group, rank)
        elif "alpha" in parts:
            raw_alpha = float(_load("alpha").reshape(-1)[0].item())
            scale = raw_alpha / float(max(w2.shape[0], 1))
        else:
            scale = 1.0
        delta = delta * scale

    elif group.adapter_type == "loha":
        w1_a = _load("hada_w1_a")
        w1_b = _load("hada_w1_b")
        w2_a = _load("hada_w2_a")
        w2_b = _load("hada_w2_b")
        if "hada_t1" in parts and "hada_t2" in parts:
            t1 = _load("hada_t1")
            t2 = _load("hada_t2")
            m1 = torch.einsum("i j k l, j r, i p -> p r k l", t1, w1_b, w1_a)
            m2 = torch.einsum("i j k l, j r, i p -> p r k l", t2, w2_b, w2_a)
        else:
            m1 = w1_a @ w1_b
            m2 = w2_a @ w2_b
        rank = int(w1_a.shape[1])
        scale = _get_alpha_scale(handle, group, rank)
        delta = (m1 * m2) * scale

    else:
        if "lora_down.weight" in parts and "lora_up.weight" in parts:
            down = _load("lora_down.weight")
            up = _load("lora_up.weight")
        elif "lora_A.default.weight" in parts and "lora_B.default.weight" in parts:
            down = _load("lora_A.default.weight")
            up = _load("lora_B.default.weight")
        elif "lora_A.weight" in parts and "lora_B.weight" in parts:
            down = _load("lora_A.weight")
            up = _load("lora_B.weight")
        else:
            raise ValueError(
                f"Incomplete LoRA tensor pair for adapter stem {group.stem!r}: {sorted(parts)}"
            )

        rank = int(down.shape[0])
        scale = _get_alpha_scale(handle, group, rank)
        if down.ndim == 4 and up.ndim == 4:
            if up.shape[2:] == (1, 1):
                delta = torch.einsum("o r, r i h w -> o i h w", up.squeeze(-1).squeeze(-1), down)
            else:
                delta = (up.flatten(1) @ down.flatten(1)).reshape(
                    up.shape[0], down.shape[1], *down.shape[2:]
                )
        else:
            delta = up @ down
        delta = delta * scale

    if target_shape is not None and tuple(delta.shape) != tuple(target_shape):
        if delta.numel() == math.prod(target_shape):
            delta = delta.reshape(target_shape)
        else:
            raise ValueError(
                f"Adapter delta shape {tuple(delta.shape)} does not match target shape "
                f"{target_shape} for stem {group.stem!r}"
            )
    return delta


class LazyAdapterDeltaMapping(Mapping[str, Tensor]):
    """Read-only streaming mapping computing adapter deltas & DoRA scales on demand."""

    def __init__(
        self,
        adapter_path: str | Path,
        target_keys: list[str],
        *,
        target_shapes: Mapping[str, tuple[int, ...]] | None = None,
        weight: float = 1.0,
        depth_strategy: str = "exact",
        target_components: list[str] | None = None,
        profile: ArchProfile | None = None,
    ) -> None:
        self.adapter_path = Path(adapter_path)
        self.weight = float(weight)
        self.depth_strategy = depth_strategy
        self.target_components = list(target_components) if target_components is not None else None
        self._target_shapes = dict(target_shapes or {})
        self._handle: Any = None
        self._lock = threading.Lock()
        (
            self._key_to_group,
            self.depth_remapped,
            self.lora_block_count,
            self.target_block_count,
        ) = resolve_adapter_key_groups(
            self.adapter_path,
            target_keys,
            depth_strategy=depth_strategy,
            target_components=self.target_components,
            profile=profile,
        )

    @property
    def matched_keys(self) -> list[str]:
        return sorted(self._key_to_group.keys())

    def _ensure_open(self) -> Any:
        if self._handle is None:
            self._handle = safe_open(str(self.adapter_path), framework="pt", device="cpu")
        return self._handle

    def get_delta_and_dora_scale(self, key: str) -> tuple[Tensor, Tensor | None]:
        """Return `(scaled_delta, optional_dora_scale)` for `key` under a single lock."""
        group = self._key_to_group[key]
        with self._lock:
            handle = self._ensure_open()
            delta = compute_adapter_delta(
                handle,
                group,
                device="cpu",
                target_shape=self._target_shapes.get(key),
            )
            dora_scale: Tensor | None = None
            if "dora_scale" in group.parts:
                dora_scale = to_math_tensor(
                    handle.get_tensor(group.parts["dora_scale"]),
                    device="cpu",
                )
        expected_shape = self._target_shapes.get(key)
        if expected_shape is not None and tuple(delta.shape) != tuple(expected_shape):
            raise ValueError(
                f"Adapter '{self.adapter_path.name}' delta shape {list(delta.shape)} "
                f"does not match target '{key}' shape {list(expected_shape)}."
            )
        return delta * self.weight, dora_scale

    def __getitem__(self, key: str) -> Tensor:
        delta, _dora_scale = self.get_delta_and_dora_scale(key)
        return delta

    def __iter__(self) -> Iterator[str]:
        return iter(self._key_to_group)

    def __len__(self) -> int:
        return len(self._key_to_group)

    def __contains__(self, key: object) -> bool:
        return key in self._key_to_group

    def close(self) -> None:
        with self._lock:
            self._handle = None


def lora_merge_tensor(
    base: Tensor,
    delta: Tensor | None,
    alpha: float = 1.0,
    *,
    dora_scale: Tensor | None = None,
) -> Tensor:
    """Fold a precomputed layer delta into `base` in FP32 with optional DoRA rescaling."""
    basef = to_math_tensor(base)
    if delta is None or math.isclose(alpha, 0.0, abs_tol=1e-12):
        return basef.clone()
    df = to_math_tensor(delta, device=basef.device)
    if dora_scale is not None:
        direction = basef + df
        scale_t = to_math_tensor(dora_scale, device=basef.device)
        while scale_t.ndim < direction.ndim:
            scale_t = scale_t.unsqueeze(-1)
        row_norm = torch.linalg.vector_norm(
            direction.flatten(1), dim=1, keepdim=True
        ).clamp(min=1e-8)
        row_norm = row_norm.reshape((direction.shape[0],) + (1,) * (direction.ndim - 1))
        dora_full = (direction / row_norm) * scale_t
        if math.isclose(alpha, 1.0, abs_tol=1e-12):
            return dora_full
        return torch.lerp(basef, dora_full, alpha)
    return basef + alpha * df


class _AdapterReaderRegistry:
    """Thread-safe lifecycle registry for streaming `LazyAdapterDeltaMapping` readers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._readers: dict[str, LazyAdapterDeltaMapping] = {}

    def register(self, reader_id: str, reader: LazyAdapterDeltaMapping) -> None:
        with self._lock:
            self._readers[reader_id] = reader

    def get(self, reader_id: str) -> LazyAdapterDeltaMapping | None:
        with self._lock:
            return self._readers.get(reader_id)

    def remove(self, reader_id: str) -> None:
        with self._lock:
            reader = self._readers.pop(reader_id, None)
        if reader is not None:
            reader.close()


_ADAPTER_READERS = _AdapterReaderRegistry()


def register_adapter_reader(reader_id: str, reader: LazyAdapterDeltaMapping) -> None:
    """Register an active streaming adapter reader for `ms_lora_merge` execution."""
    _ADAPTER_READERS.register(reader_id, reader)


def unregister_adapter_reader(reader_id: str) -> None:
    """Close and remove a registered streaming adapter reader."""
    _ADAPTER_READERS.remove(reader_id)


@merge_method(identifier="ms_lora_merge", register=True)
def ms_lora_merge(
    base: Parameter(Tensor, "weight"),
    adapter_path: Parameter(str, "param") = "",
    weight: Parameter(float, "param") = 1.0,
    alpha: Parameter(Tensor, "param") = 1.0,
    reader_id: Parameter(str, "param") = "",
    **kwargs,
) -> Return(Tensor, "weight"):
    key = kwargs["key"]
    base_t = to_math_tensor(base)
    if isinstance(alpha, Tensor):
        alpha_val = float(alpha.detach().reshape(-1)[0].item())
    else:
        alpha_val = float(alpha)
    if math.isclose(alpha_val, 0.0, abs_tol=1e-12) or math.isclose(
        float(weight), 0.0, abs_tol=1e-12
    ):
        return base_t.clone()

    reader = _ADAPTER_READERS.get(str(reader_id)) if reader_id else None
    if reader is not None:
        if key not in reader:
            return base_t.clone()
        delta_t, dora_scale = reader.get_delta_and_dora_scale(key)
        return lora_merge_tensor(base_t, delta_t, alpha_val, dora_scale=dora_scale)

    if not adapter_path:
        return base_t.clone()
    temp_reader = LazyAdapterDeltaMapping(
        adapter_path,
        [key],
        target_shapes={key: tuple(int(d) for d in base_t.shape)},
        weight=float(weight),
    )
    try:
        if key not in temp_reader:
            return base_t.clone()
        delta_t, dora_scale = temp_reader.get_delta_and_dora_scale(key)
        return lora_merge_tensor(base_t, delta_t, alpha_val, dora_scale=dora_scale)
    finally:
        temp_reader.close()
