"""Streaming merge runner with safety gates, finiteness kill switch, and atomic writes."""

from __future__ import annotations

import contextlib
import gc
import json
import logging
import os
import re
import struct
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import sd_mecha
import torch
from safetensors import safe_open
from sd_mecha.streaming import DTYPE_REVERSE_MAPPING, TensorMetadata, tensor_to_bytes
from sd_mecha.typing_ import WriteOnlyMapping
from tqdm import tqdm as tqdm_base

from app.config import Settings, get_settings
from app.engine.compiler import CompiledRecipe, compile_recipe
from app.engine.precision import (
    canonical_dtype_name,
    is_tensor_finite,
    resolve_output_dtype,
    select_device,
)
from app.engine.prefix_remap import split_root_prefix
from app.engine.vae import StreamingVaeReader
from app.registry import maybe_profile
from app.registry.detector import read_safetensors_header
from app.registry.validator import validate_recipe
from app.schemas.architecture import CompatibilityReport
from app.schemas.recipe import LoraNode, RecipeDocument

logger = logging.getLogger(__name__)

_EMA_PREFIX = "model_ema."
_FP16_CLAMP_MAX = 65000.0
_SKIP_SOURCE_META_KEYS: frozenset[str] = frozenset(
    {"prompt", "workflow", "extra_pnginfo", "mergestudio_recipe", "mecha_recipe"}
)


_DIT_COMPONENT_IDS: frozenset[str] = frozenset({"dit_blocks", "double_stream", "single_stream"})


def _build_dit_key_patterns(architecture_id: str) -> list[re.Pattern[str]]:
    profile = maybe_profile(architecture_id)
    if profile is None:
        return []
    return [
        re.compile(comp.pattern)
        for comp in profile.components
        if comp.id in _DIT_COMPONENT_IDS
    ]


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


def _rewrite_output_key(key: str, output_prefix_mode: str) -> str:
    if output_prefix_mode == "auto":
        return key
    prefix, stem = split_root_prefix(key)
    if output_prefix_mode == "raw":
        return stem if prefix else key
    if output_prefix_mode == "comfyui" and (prefix or key.startswith(_BARE_DIFFUSION_ROOTS)):
        return f"model.diffusion_model.{stem}"
    return key


def _build_output_metadata(
    recipe: RecipeDocument,
    compiled: CompiledRecipe,
) -> dict[str, str]:
    """Build output safetensors header metadata preserving safe anchor fields + provenance."""
    metadata: dict[str, str] = {"format": "pt"}

    for key, val in compiled.anchor_metadata.items():
        if key.lower() in _SKIP_SOURCE_META_KEYS:
            continue
        str_val = str(val)
        if len(str_val) <= 65536:
            metadata[str(key)] = str_val

    metadata["modelspec.merger_tool"] = "MergeStudio"
    metadata["modelspec.date"] = datetime.now(UTC).strftime("%Y-%m-%d")

    lora_nodes = [n for n in recipe.nodes if isinstance(n, LoraNode) and n.path.strip()]
    if lora_nodes:
        baked_desc = [
            f"{Path(n.path).name} (w={n.weight:.2f}, depth={n.depth_strategy})"
            for n in lora_nodes
        ]
        metadata["modelspec.baked_loras"] = ", ".join(baked_desc)

    if recipe.output.replacement_vae_path and recipe.output.replacement_vae_path.strip():
        metadata["modelspec.baked_vae"] = Path(recipe.output.replacement_vae_path).name

    user_meta = recipe.output.metadata
    if user_meta.title and user_meta.title.strip():
        metadata["modelspec.title"] = user_meta.title.strip()
    if user_meta.author and user_meta.author.strip():
        metadata["modelspec.author"] = user_meta.author.strip()
    if user_meta.version and user_meta.version.strip():
        metadata["modelspec.version"] = user_meta.version.strip()
    if user_meta.license and user_meta.license.strip():
        metadata["modelspec.license"] = user_meta.license.strip()
    if user_meta.description and user_meta.description.strip():
        metadata["modelspec.description"] = user_meta.description.strip()

    if recipe.output.embed_recipe_metadata:
        metadata["mergestudio_recipe"] = recipe.model_dump_json()
        metadata["mecha_recipe"] = compiled.mecha_text

    return metadata


def _heal_nonfinite_tensor(
    value: torch.Tensor,
    fallback: torch.Tensor | None,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Replace NaN/Inf positions with finite fallback values and clamp to output dtype range."""
    val_f32 = value.detach().to(device="cpu", dtype=torch.float32)
    if fallback is not None and tuple(fallback.shape) == tuple(val_f32.shape):
        fb_f32 = fallback.detach().to(device="cpu", dtype=torch.float32)
        fb_f32 = torch.nan_to_num(fb_f32, nan=0.0, posinf=0.0, neginf=0.0)
        healed = torch.where(torch.isfinite(val_f32), val_f32, fb_f32)
    else:
        healed = torch.nan_to_num(val_f32, nan=0.0, posinf=0.0, neginf=0.0)

    if output_dtype == torch.float16:
        healed = healed.clamp(min=-_FP16_CLAMP_MAX, max=_FP16_CLAMP_MAX)
    return healed.to(dtype=output_dtype)


class RecipeBlockedError(RuntimeError):
    """Raised when `validate_recipe()` reports `status == 'blocked'`."""

    def __init__(self, report: CompatibilityReport) -> None:
        self.report = report
        summary = "; ".join(report.errors) or "Recipe failed safety validation."
        super().__init__(f"Recipe blocked: {summary}")


class CancelledError(RuntimeError):
    """Raised when cooperative cancellation is triggered during a merge."""


class NonFiniteTensorError(RuntimeError):
    """Raised immediately when any output tensor contains NaN or Inf values."""

    def __init__(self, key: str) -> None:
        self.key = key
        super().__init__(f"Non-finite values (NaN/Inf) detected in output key '{key}'.")


@dataclass(frozen=True)
class MergeProgress:
    """Snapshot emitted per processed tensor key."""

    completed_keys: int
    total_keys: int
    percent: float
    current_key: str


@dataclass(frozen=True)
class MergeResult:
    """Completed atomic merge output metadata."""

    output_path: Path
    job_id: str
    keys_written: int
    dtype: str
    device: str
    mecha_recipe: str
    duration_seconds: float
    warnings: list[str] = field(default_factory=list)


def _safe_output_filename(filename: str) -> str:
    cleaned = Path(filename).name.strip()
    if not cleaned or cleaned in {".", ".."}:
        raise ValueError(f"Invalid output filename: {filename!r}")
    if not cleaned.lower().endswith(".safetensors"):
        cleaned = f"{cleaned}.safetensors"
    return cleaned


def _cleanup_temp_file(path: Path, retries: int = 10, delay_s: float = 0.05) -> None:
    """Windows-safe `.tmp` cleanup with `gc.collect()` and retry unlink."""
    for attempt in range(retries):
        gc.collect()
        try:
            if path.exists():
                path.unlink(missing_ok=True)
            return
        except OSError:
            if attempt == retries - 1:
                logger.warning("Failed to remove temporary file after retries: %s", path)
                return
            time.sleep(delay_s)


def _make_progress_tqdm(
    *,
    cancel_event: threading.Event | None,
    progress_callback: Callable[[MergeProgress], None] | None,
) -> type[tqdm_base]:
    class ProgressTqdm(tqdm_base):
        """Cancellation-aware tqdm wrapper tracking `current_key` without unsafe postfix access."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs.setdefault("disable", True)
            super().__init__(*args, **kwargs)
            self._current_key = ""
            self._completed_keys = 0
            self._total_keys = int(self.total or 0)
            self._check_cancel()

        def _check_cancel(self) -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("Merge cancelled by user.")

        def _emit(self) -> None:
            if progress_callback is None:
                return
            completed = self._completed_keys
            total = self._total_keys
            pct = (100.0 * completed / total) if total > 0 else 0.0
            progress_callback(
                MergeProgress(
                    completed_keys=completed,
                    total_keys=total,
                    percent=min(100.0, max(0.0, pct)),
                    current_key=self._current_key,
                )
            )

        def set_postfix(
            self,
            ordered_dict: Mapping[str, Any] | None = None,
            refresh: bool = True,
            **kwargs: Any,
        ) -> None:
            self._check_cancel()
            if isinstance(ordered_dict, Mapping) and "key" in ordered_dict:
                self._current_key = str(ordered_dict["key"])
            elif "key" in kwargs:
                self._current_key = str(kwargs["key"])
            safe_ordered = ordered_dict if isinstance(ordered_dict, Mapping) else None
            super().set_postfix(safe_ordered, refresh=False, **kwargs)

        def update(self, n: float | None = 1) -> bool | None:
            self._check_cancel()
            self._completed_keys += int(n or 0)
            res = super().update(n)
            self._emit()
            return res

    return ProgressTqdm


@dataclass
class _ThreadWriteState:
    buffer: bytearray
    memory_used: int = 0
    sub_header: dict[str, dict[str, Any]] = field(default_factory=dict)


class _StreamingSafetensorsWriter(WriteOnlyMapping[str, torch.Tensor]):
    """Streaming `.safetensors` writer enforcing per-key finiteness and atomic close."""

    def __init__(
        self,
        tmp_path: Path,
        expected_shapes: Mapping[str, tuple[int, ...]],
        output_dtype: torch.dtype,
        metadata: Mapping[str, str],
        *,
        minimum_buffer_size: int,
        cancel_event: threading.Event | None = None,
        strip_ema: bool = True,
        vae_reader: StreamingVaeReader | None = None,
        heal_nonfinite: bool = False,
        anchor_path: str | None = None,
        omit_dit_transformer: bool = False,
        dit_key_patterns: list[re.Pattern[str]] | None = None,
        output_prefix_mode: str = "auto",
    ) -> None:
        self.tmp_path = tmp_path
        self.output_dtype = output_dtype
        self.minimum_buffer_size = max(1024 * 1024, int(minimum_buffer_size))
        self._cancel_event = cancel_event
        self._strip_ema = strip_ema
        self._vae_reader = vae_reader
        self._heal_nonfinite = heal_nonfinite
        self._anchor_path = anchor_path
        self._omit_dit_transformer = omit_dit_transformer
        self._dit_key_patterns = dit_key_patterns or []
        self._output_prefix_mode = output_prefix_mode
        self._anchor_handle: Any = None
        self._anchor_keys: set[str] | None = None
        self._lock = threading.Lock()
        self._thread_states: dict[int, _ThreadWriteState] = {}
        self._closed = False
        self._flushed_size = 0
        self.keys_written = 0
        self.healed_keys = 0
        self.vae_keys_replaced = 0
        self.ema_keys_stripped = 0
        self.dit_keys_omitted = 0
        self.header: dict[str, Any] = {"__metadata__": dict(metadata)}
        self._file: Any = tmp_path.open("wb", buffering=0)
        filtered_shapes: dict[str, tuple[int, ...]] = {}
        for k, s in expected_shapes.items():
            if strip_ema and k.startswith(_EMA_PREFIX):
                continue
            if omit_dit_transformer and any(rx.search(k) for rx in self._dit_key_patterns):
                continue
            out_k = _rewrite_output_key(k, output_prefix_mode)
            filtered_shapes[out_k] = s
        self._max_header_size = self._reserve_header_space(filtered_shapes, output_dtype)

    def _read_anchor_fallback(self, key: str) -> torch.Tensor | None:
        if not self._anchor_path:
            return None
        try:
            with self._lock:
                if self._anchor_handle is None:
                    self._anchor_handle = safe_open(
                        self._anchor_path, framework="pt", device="cpu"
                    )
                    self._anchor_keys = set(self._anchor_handle.keys())
                if self._anchor_keys is not None and key in self._anchor_keys:
                    return self._anchor_handle.get_tensor(key)
        except Exception:
            return None
        return None

    def _reserve_header_space(
        self,
        expected_shapes: Mapping[str, tuple[int, ...]],
        output_dtype: torch.dtype,
    ) -> int:
        dummy: OrderedDict[str, Any] = OrderedDict(self.header)
        data_offset = 0
        for key, shape in expected_shapes.items():
            meta = TensorMetadata(torch.Size(shape), output_dtype)
            dummy[key] = meta.safetensors_header_value(data_offset)
            data_offset += meta.get_byte_size()
        encoded = json.dumps(dummy, separators=(",", ":")).encode("utf-8")
        # Leave comfortable headroom for dynamic key ordering or metadata.
        reserved = len(encoded) + 256
        self._file.seek(8 + reserved)
        return reserved

    def __setitem__(self, key: str, value: Any) -> None:
        if key == "__metadata__":
            # Metadata is pre-reserved at open time; never overwrite embedded MergeStudio metadata.
            return
        if self._cancel_event is not None and self._cancel_event.is_set():
            raise CancelledError("Merge cancelled by user.")
        if self._strip_ema and key.startswith(_EMA_PREFIX):
            with self._lock:
                self.ema_keys_stripped += 1
            return
        if self._omit_dit_transformer and any(rx.search(key) for rx in self._dit_key_patterns):
            with self._lock:
                self.dit_keys_omitted += 1
            return
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor for key '{key}', got {type(value).__name__}")

        if self._vae_reader is not None and key in self._vae_reader:
            rep = self._vae_reader.read_tensor(key)
            value = rep.to(dtype=self.output_dtype) if rep.is_floating_point() else rep
            with self._lock:
                self.vae_keys_replaced += 1

        if not is_tensor_finite(value):
            if self._heal_nonfinite and value.is_floating_point():
                fallback = self._read_anchor_fallback(key)
                value = _heal_nonfinite_tensor(value, fallback, self.output_dtype)
                with self._lock:
                    self.healed_keys += 1
            else:
                raise NonFiniteTensorError(key)

        cpu_tensor = value.detach().to(device="cpu").contiguous()
        tensor_bytes = tensor_to_bytes(cpu_tensor)
        tensor_size = len(tensor_bytes)
        dtype_tag = DTYPE_REVERSE_MAPPING[cpu_tensor.dtype][0]
        shape_list = list(cpu_tensor.shape)

        tid = threading.get_ident()
        with self._lock:
            state = self._thread_states.get(tid)
            if state is None:
                state = _ThreadWriteState(bytearray(self.minimum_buffer_size))
                self._thread_states[tid] = state

        if tensor_size > len(state.buffer) - state.memory_used:
            self._flush_state(state, next_tensor_size=tensor_size)

        local_offset = state.memory_used
        state.buffer[local_offset : local_offset + tensor_size] = tensor_bytes
        state.memory_used += tensor_size
        out_key = _rewrite_output_key(key, self._output_prefix_mode)
        state.sub_header[out_key] = {
            "dtype": dtype_tag,
            "shape": shape_list,
            "data_offsets": [local_offset, local_offset + tensor_size],
        }
        with self._lock:
            self.keys_written += 1

    def __len__(self) -> int:
        return self.keys_written

    def __iter__(self) -> Iterator[str]:
        return iter(k for k in self.header if k != "__metadata__")

    def _flush_state(
        self,
        state: _ThreadWriteState,
        *,
        next_tensor_size: int | None = None,
        closing: bool = False,
    ) -> None:
        if state.memory_used == 0 and not state.sub_header:
            if closing:
                state.buffer = bytearray()
            return
        with self._lock:
            self._file.write(memoryview(state.buffer)[: state.memory_used])
            base_offset = self._flushed_size
            self._flushed_size += state.memory_used
            state.memory_used = 0
            for k, entry in state.sub_header.items():
                lo, hi = entry["data_offsets"]
                self.header[k] = {
                    "dtype": entry["dtype"],
                    "shape": entry["shape"],
                    "data_offsets": [lo + base_offset, hi + base_offset],
                }
            state.sub_header.clear()

        if closing:
            state.buffer = bytearray()
        elif next_tensor_size is not None:
            needed = max(self.minimum_buffer_size, next_tensor_size)
            if len(state.buffer) < needed:
                state.buffer = bytearray(needed)

    def _relocate_data_section(self, shift: int) -> None:
        old_start = 8 + self._max_header_size
        old_end = old_start + self._flushed_size
        chunk = max(self.minimum_buffer_size, 1024 * 1024)
        self._file.flush()
        self._file.close()
        self._file = self.tmp_path.open("rb+")
        pos = old_end
        while pos > old_start:
            read_start = max(old_start, pos - chunk)
            self._file.seek(read_start)
            data = self._file.read(pos - read_start)
            self._file.seek(read_start + shift)
            self._file.write(data)
            pos = read_start

    def close(self, *, finalize_header: bool = True) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if finalize_header and self._file is not None:
                for state in list(self._thread_states.values()):
                    self._flush_state(state, closing=True)
                header_json = json.dumps(self.header, separators=(",", ":")).encode("utf-8")
                header_size = len(header_json)
                overhead = self._max_header_size - header_size
                if overhead < 0:
                    self._relocate_data_section(-overhead)
                    self._max_header_size = header_size
                    overhead = 0
                self._file.seek(0)
                self._file.write(struct.pack("<Q", header_size + overhead))
                self._file.write(header_json)
                if overhead > 0:
                    self._file.write(b" " * overhead)
        finally:
            with contextlib.suppress(OSError):
                if self._file is not None:
                    self._file.close()
            self._file = None
            self._anchor_handle = None
            self._anchor_keys = None
            self._thread_states.clear()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            if not getattr(self, "_closed", True):
                self.close(finalize_header=False)


def run_merge(
    recipe: RecipeDocument,
    settings: Settings | None = None,
    *,
    job_id: str | None = None,
    cancel_event: threading.Event | None = None,
    progress_callback: Callable[[MergeProgress], None] | None = None,
    total_buffer_size: int = 64 * 1024 * 1024,
) -> MergeResult:
    """Validate, compile, stream-merge, verify finiteness, and atomically commit a recipe."""
    report = validate_recipe(recipe)
    if report.status == "blocked":
        raise RecipeBlockedError(report)

    if cancel_event is not None and cancel_event.is_set():
        raise CancelledError("Merge cancelled before execution started.")

    cfg = settings if settings is not None else get_settings()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    effective_job_id = job_id or uuid.uuid4().hex[:12]
    safe_name = _safe_output_filename(recipe.output.filename)
    output_path = (cfg.output_dir / safe_name).resolve()
    tmp_path = (cfg.output_dir / f".{safe_name}.{effective_job_id}.tmp").resolve()

    if output_path.parent != cfg.output_dir.resolve():
        raise ValueError(f"Output path escapes output_dir: {output_path}")

    device = select_device(recipe.compute.device)
    out_dtype = resolve_output_dtype(recipe.output.dtype)
    started = time.perf_counter()

    compiled: CompiledRecipe | None = None
    writer: _StreamingSafetensorsWriter | None = None
    vae_reader: StreamingVaeReader | None = None
    succeeded = False

    try:
        compiled = compile_recipe(recipe)
        metadata = _build_output_metadata(recipe, compiled)

        if recipe.output.replacement_vae_path and recipe.output.replacement_vae_path.strip():
            vae_reader = StreamingVaeReader(
                recipe.output.replacement_vae_path,
                compiled.target_keys,
            )

        per_file_buf = max(1024 * 1024, total_buffer_size // 4)
        writer = _StreamingSafetensorsWriter(
            tmp_path,
            compiled.target_shapes,
            out_dtype,
            metadata,
            minimum_buffer_size=per_file_buf,
            cancel_event=cancel_event,
            strip_ema=recipe.output.strip_ema,
            vae_reader=vae_reader,
            heal_nonfinite=recipe.safety.heal_nonfinite,
            anchor_path=compiled.anchor_path,
            omit_dit_transformer=recipe.output.dit_transformer_mode == "omit",
            dit_key_patterns=_build_dit_key_patterns(recipe.architecture_id),
            output_prefix_mode=recipe.output.output_prefix_mode,
        )

        progress_cls = _make_progress_tqdm(
            cancel_event=cancel_event,
            progress_callback=progress_callback,
        )

        sd_mecha.merge(
            compiled.graph,
            merge_device=device,
            merge_dtype=torch.float32,
            output_device="cpu",
            output_dtype=out_dtype,
            threads=recipe.compute.threads,
            total_buffer_size=total_buffer_size,
            strict_merge_space="weight",
            allow_empty_merge=False,
            omit_non_finite_inputs=False,
            check_finite_output=not recipe.safety.heal_nonfinite,
            tqdm=progress_cls,
            output=writer,
        )

        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("Merge cancelled before atomic commit.")

        if writer.keys_written == 0:
            raise RuntimeError("Merge produced zero output keys; aborting commit.")

        healed_count = writer.healed_keys
        writer.close(finalize_header=True)
        keys_written = writer.keys_written
        writer = None

        # Header-only post-write sanity check before atomic promotion.
        header_tensors, _meta, _read_bytes = read_safetensors_header(tmp_path)
        if not header_tensors:
            raise RuntimeError("Temporary safetensors output has empty header; aborting commit.")

        os.replace(tmp_path, output_path)
        succeeded = True
        elapsed = time.perf_counter() - started
        result_warnings = list(report.warnings)
        if healed_count > 0:
            result_warnings.append(
                f"Healed non-finite (NaN/Inf) values in {healed_count} tensor(s) using "
                "base fallback."
            )
        return MergeResult(
            output_path=output_path,
            job_id=effective_job_id,
            keys_written=keys_written,
            dtype=canonical_dtype_name(out_dtype),
            device=str(device),
            mecha_recipe=compiled.mecha_text,
            duration_seconds=elapsed,
            warnings=result_warnings,
        )
    except BaseException:
        if writer is not None:
            with contextlib.suppress(Exception):
                writer.close(finalize_header=False)
            writer = None
        if vae_reader is not None:
            with contextlib.suppress(Exception):
                vae_reader.close()
            vae_reader = None
        if compiled is not None:
            with contextlib.suppress(Exception):
                compiled.close()
            compiled = None
        _cleanup_temp_file(tmp_path)
        raise
    finally:
        if writer is not None:
            with contextlib.suppress(Exception):
                writer.close(finalize_header=False)
        if vae_reader is not None:
            with contextlib.suppress(Exception):
                vae_reader.close()
        if compiled is not None:
            with contextlib.suppress(Exception):
                compiled.close()
        if not succeeded:
            _cleanup_temp_file(tmp_path)
