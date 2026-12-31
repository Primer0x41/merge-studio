"""Streaming key-prefix normalization for checkpoints with differing root prefixes.

Handles common equivalent diffusion checkpoint prefixes such as:
- `model.diffusion_model.`
- `diffusion_model.`
- `net.`
- `transformer.`
- bare (no root prefix, e.g. `blocks.0...` or `layers.0...`)
"""

from __future__ import annotations

import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from sd_mecha.extensions.merge_methods import Parameter, Return, merge_method
from torch import Tensor

from app.engine.precision import to_math_tensor

_DIFFUSION_ROOT_PREFIXES: tuple[str, ...] = (
    "model.diffusion_model.",
    "diffusion_model.",
    "net.",
    "transformer.",
)


def split_root_prefix(key: str) -> tuple[str, str]:
    """Split a tensor key into `(root_prefix, stem)` if it starts with a known prefix."""
    for prefix in _DIFFUSION_ROOT_PREFIXES:
        if key.startswith(prefix):
            return prefix, key[len(prefix) :]
    return "", key

_BARE_DIFFUSION_ROOTS: tuple[str, ...] = (
    "blocks.",
    "double_blocks.",
    "single_blocks.",
    "transformer_blocks.",
    "layers.",
    "llm_adapter.",
    "x_embedder.",
    "t_embedder.",
    "t_embedding_norm.",
    "pos_embedder.",
    "final_layer.",
    "img_in.",
    "txt_in.",
    "time_in.",
    "vector_in.",
    "guidance_in.",
    "final_linear_video.",
    "video_head_modulation.",
    "video_embedder.",
    "text_embedder.",
    "time_embedding.",
    "rope.",
)


def rewrite_output_key(key: str, output_prefix_mode: str) -> str:
    """Rewrite a diffusion tensor key for `auto`, `comfyui`, or `raw` output prefix mode."""
    if output_prefix_mode == "auto":
        return key
    prefix, stem = split_root_prefix(key)
    if output_prefix_mode == "raw":
        return stem if prefix else key
    if output_prefix_mode == "comfyui" and (prefix or key.startswith(_BARE_DIFFUSION_ROOTS)):
        return f"model.diffusion_model.{stem}"
    return key


def detect_dominant_prefix(keys: Iterable[str]) -> str:
    """Return the most frequent known diffusion root prefix across `keys` (or `""`)."""
    counts: dict[str, int] = {}
    for key in keys:
        prefix, _stem = split_root_prefix(key)
        counts[prefix] = counts.get(prefix, 0) + 1
    if not counts:
        return ""
    return max(counts.items(), key=lambda item: item[1])[0]


@dataclass(frozen=True)
class PrefixAlignment:
    """Mapping from canonical (anchor) keys to source checkpoint keys."""

    canonical_to_source: dict[str, str]
    remapped: bool
    canonical_prefix: str
    source_prefix: str
    direct_overlap: int
    mapped_overlap: int


def build_prefix_alignment(
    canonical_keys: Iterable[str],
    source_keys: Iterable[str],
) -> PrefixAlignment:
    """Build a 1:1 `canonical_key -> source_key` map, remapping prefixes only when beneficial."""
    canon_list = list(canonical_keys)
    canon_set = set(canon_list)
    src_list = list(source_keys)
    src_set = set(src_list)

    direct_overlap = len(canon_set & src_set)
    canon_prefix = detect_dominant_prefix(canon_list)
    src_prefix = detect_dominant_prefix(src_list)

    stem_to_src: dict[str, str] = {}
    ambiguous_stems: set[str] = set()
    for sk in src_list:
        _p, stem = split_root_prefix(sk)
        if stem in stem_to_src:
            ambiguous_stems.add(stem)
        else:
            stem_to_src[stem] = sk

    mapped: dict[str, str] = {}
    for ck in canon_list:
        if ck in src_set:
            mapped[ck] = ck
            continue
        _p, stem = split_root_prefix(ck)
        if stem not in ambiguous_stems and stem in stem_to_src:
            mapped[ck] = stem_to_src[stem]

    mapped_overlap = len(mapped)
    if mapped_overlap > direct_overlap:
        return PrefixAlignment(
            canonical_to_source=mapped,
            remapped=True,
            canonical_prefix=canon_prefix,
            source_prefix=src_prefix,
            direct_overlap=direct_overlap,
            mapped_overlap=mapped_overlap,
        )

    direct_map = {ck: ck for ck in canon_list if ck in src_set}
    return PrefixAlignment(
        canonical_to_source=direct_map,
        remapped=False,
        canonical_prefix=canon_prefix,
        source_prefix=src_prefix,
        direct_overlap=direct_overlap,
        mapped_overlap=direct_overlap,
    )


def format_prefix_label(prefix: str) -> str:
    """Format a key prefix cleanly for user-facing validation messages."""
    return f"'{prefix}'" if prefix else "(no prefix)"


class LazyPrefixRemappedReader:
    """Thread-safe streaming `safe_open` wrapper translating canonical keys to source keys."""

    def __init__(
        self,
        source_path: str | Path,
        canonical_to_source: Mapping[str, str],
    ) -> None:
        self.source_path = Path(source_path)
        self._key_map = dict(canonical_to_source)
        self._lock = threading.Lock()
        self._handle: Any = None

    def _ensure_open(self) -> Any:
        if self._handle is None:
            self._handle = safe_open(str(self.source_path), framework="pt", device="cpu")
        return self._handle

    def __contains__(self, key: object) -> bool:
        return key in self._key_map

    def get_tensor(self, canonical_key: str, device: torch.device | str = "cpu") -> Tensor:
        src_key = self._key_map[canonical_key]
        with self._lock:
            handle = self._ensure_open()
            tensor = handle.get_tensor(src_key)
        return to_math_tensor(tensor, device=device)

    def close(self) -> None:
        with self._lock:
            self._handle = None


class _PrefixReaderRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._readers: dict[str, LazyPrefixRemappedReader] = {}

    def register(self, reader_id: str, reader: LazyPrefixRemappedReader) -> None:
        with self._lock:
            self._readers[reader_id] = reader

    def get(self, reader_id: str) -> LazyPrefixRemappedReader | None:
        with self._lock:
            return self._readers.get(reader_id)

    def remove(self, reader_id: str) -> None:
        with self._lock:
            reader = self._readers.pop(reader_id, None)
        if reader is not None:
            reader.close()


_PREFIX_READERS = _PrefixReaderRegistry()


def register_prefix_reader(reader_id: str, reader: LazyPrefixRemappedReader) -> None:
    """Register an active streaming prefix-remapping reader for `ms_prefix_remap`."""
    _PREFIX_READERS.register(reader_id, reader)


def unregister_prefix_reader(reader_id: str) -> None:
    """Close and remove a registered streaming prefix-remapping reader."""
    _PREFIX_READERS.remove(reader_id)


@merge_method(identifier="ms_prefix_remap", register=True)
def ms_prefix_remap(
    anchor: Parameter(Tensor, "weight"),
    reader_id: Parameter(str, "param") = "",
    **kwargs,
) -> Return(Tensor, "weight"):
    """Stream a prefix-remapped checkpoint tensor aligned to `anchor`'s key namespace."""
    key = str(kwargs["key"])
    reader = _PREFIX_READERS.get(str(reader_id)) if reader_id else None
    if reader is not None and key in reader:
        return reader.get_tensor(key, device=anchor.device)
    return to_math_tensor(anchor).clone()
