"""Header-only safetensors/GGUF inspector, asset classifier, and pickle guard.

Zero payload reads and zero full-checkpoint RAM deserialization.
"""

from __future__ import annotations

import json
import math
import re
import struct
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Literal

from app.registry import load_profiles
from app.schemas.architecture import (
    ArchProfile,
    ModelInspectionResult,
    ModelKind,
    PredictionType,
)

# Reject absurdly huge safetensors headers before allocating memory.
MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024
# Bound GGUF header metadata/tensor-info reads so corrupt files fail fast.
MAX_GGUF_HEADER_BYTES = 16 * 1024 * 1024
MAX_GGUF_TENSORS = 100_000
MAX_GGUF_KV_COUNT = 100_000
MAX_GGUF_STRING_BYTES = 1024 * 1024
MAX_GGUF_ARRAY_LEN = 100_000
MAX_GGUF_DIMS = 16
MAX_SAMPLE_SHAPES = 256

PICKLE_SUFFIXES: frozenset[str] = frozenset({".ckpt", ".pt", ".pth", ".bin"})
GGUF_MAGIC = b"GGUF"

_SHARD_FILENAME_RE = re.compile(
    r"^(?P<prefix>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})\.safetensors$",
    re.IGNORECASE,
)

_GGUF_TEXT_ENCODER_ARCHS: frozenset[str] = frozenset(
    {
        "clip",
        "gemma",
        "gemma2",
        "gemma3",
        "llama",
        "mistral",
        "phi2",
        "phi3",
        "qwen",
        "qwen2",
        "qwen3",
        "t5",
        "t5encoder",
        "umt5",
    }
)

_GGML_TYPE_NAMES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
}

_GGUF_SCALAR_SIZES: dict[int, int] = {
    0: 1,
    1: 1,
    2: 2,
    3: 2,
    4: 4,
    5: 4,
    6: 4,
    7: 1,
    10: 8,
    11: 8,
    12: 8,
}

_DTYPE_ALIASES: dict[str, set[str]] = {
    "I8": {"I8", "INT8"},
    "INT8": {"I8", "INT8"},
}

_read_spy_var: ContextVar[Callable[[Path, int], None] | None] = ContextVar(
    "mergestudio_read_spy",
    default=None,
)


@contextmanager
def capture_read_bytes(hook: Callable[[Path, int], None]) -> Iterator[None]:
    """Context manager recording `(path, byte_count)` for every header read."""
    token = _read_spy_var.set(hook)
    try:
        yield
    finally:
        _read_spy_var.reset(token)


class _SpyReader:
    """Bounded binary reader tracking exact bytes read from disk."""

    def __init__(self, path: Path, fh: Any, max_bytes: int) -> None:
        self._path = path
        self._fh = fh
        self._max_bytes = max_bytes
        self.bytes_read = 0

    def read_exact(self, size: int) -> bytes:
        if size < 0 or self.bytes_read + size > self._max_bytes:
            raise ValueError(
                f"Header read limit exceeded ({self.bytes_read + size} > {self._max_bytes} bytes)"
            )
        data = self._fh.read(size)
        got = len(data)
        self.bytes_read += got
        if got != size:
            raise ValueError(f"Unexpected EOF while reading header (expected {size}, got {got})")
        return data

    def notify(self) -> None:
        hook = _read_spy_var.get()
        if hook is not None:
            hook(self._path, self.bytes_read)


def _is_truthy_metadata(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() not in {"", "0", "false", "no", "off", "none"}


def resolve_shard_paths(path: str | Path) -> list[Path]:
    """Return all sibling shard paths if `path` matches `*-00001-of-0000N.safetensors`."""
    p = Path(path).resolve()
    match = _SHARD_FILENAME_RE.match(p.name)
    if match is None or not p.parent.is_dir():
        return [p]
    prefix_lower = match.group("prefix").lower()
    total = match.group("total")
    siblings: list[Path] = []
    for entry in sorted(p.parent.iterdir(), key=lambda item: item.name.lower()):
        if not entry.is_file():
            continue
        m = _SHARD_FILENAME_RE.match(entry.name)
        if (
            m is not None
            and m.group("prefix").lower() == prefix_lower
            and m.group("total") == total
        ):
            siblings.append(entry.resolve())
    return siblings if siblings else [p]


def read_safetensors_header(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, str], int]:
    """Read ONLY the 8-byte header length and UTF-8 JSON header of a `.safetensors` file."""
    with path.open("rb") as fh:
        reader = _SpyReader(path, fh, MAX_SAFETENSORS_HEADER_BYTES + 8)
        try:
            raw_len = reader.read_exact(8)
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES:
                raise ValueError(f"Invalid safetensors header length: {header_len}")
            raw_header = reader.read_exact(header_len)
        finally:
            reader.notify()

    parsed = json.loads(raw_header.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("Safetensors header must be a JSON object")

    raw_meta = parsed.get("__metadata__")
    metadata: dict[str, str] = {}
    if isinstance(raw_meta, dict):
        metadata = {str(k): str(v) for k, v in raw_meta.items()}

    tensors: dict[str, dict[str, Any]] = {}
    for key, val in parsed.items():
        if key == "__metadata__":
            continue
        if not isinstance(val, dict) or "dtype" not in val or "shape" not in val:
            raise ValueError(f"Invalid tensor header entry for key {key!r}")
        tensors[key] = val

    return tensors, metadata, reader.bytes_read


def read_checkpoint_headers(
    path: str | Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, str], int]:
    """Read merged safetensors headers across a single file or all sibling shards."""
    shards = resolve_shard_paths(path)
    if len(shards) <= 1:
        return read_safetensors_header(Path(path))

    merged_tensors: dict[str, dict[str, Any]] = {}
    merged_metadata: dict[str, str] = {}
    total_bytes = 0
    for shard in shards:
        tensors, metadata, bytes_read = read_safetensors_header(shard)
        merged_tensors.update(tensors)
        merged_metadata.update(metadata)
        total_bytes += bytes_read
    return merged_tensors, merged_metadata, total_bytes


def _read_gguf_string(reader: _SpyReader) -> str:
    (length,) = struct.unpack("<Q", reader.read_exact(8))
    if length > MAX_GGUF_STRING_BYTES:
        raise ValueError(f"GGUF string length exceeds limit: {length}")
    return reader.read_exact(length).decode("utf-8", errors="replace")


def _read_gguf_value(reader: _SpyReader, value_type: int, depth: int = 0) -> Any:
    if depth > 4:
        raise ValueError("GGUF nested array depth exceeded")
    if value_type in _GGUF_SCALAR_SIZES:
        size = _GGUF_SCALAR_SIZES[value_type]
        raw = reader.read_exact(size)
        fmt_map = {
            0: "<B",
            1: "<b",
            2: "<H",
            3: "<h",
            4: "<I",
            5: "<i",
            6: "<f",
            7: "<?",
            10: "<Q",
            11: "<q",
            12: "<d",
        }
        return struct.unpack(fmt_map[value_type], raw)[0]
    if value_type == 8:
        return _read_gguf_string(reader)
    if value_type == 9:
        (elem_type, count) = struct.unpack("<IQ", reader.read_exact(12))
        if count > MAX_GGUF_ARRAY_LEN:
            raise ValueError(f"GGUF array length exceeds limit: {count}")
        if elem_type in _GGUF_SCALAR_SIZES:
            reader.read_exact(_GGUF_SCALAR_SIZES[elem_type] * count)
            return f"<array[{count}]>"
        return [_read_gguf_value(reader, elem_type, depth + 1) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF value type: {value_type}")


def read_gguf_header(
    path: Path,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], int]:
    """Read ONLY GGUF v2/v3 metadata and tensor-info table (zero tensor payload reads)."""
    with path.open("rb") as fh:
        reader = _SpyReader(path, fh, MAX_GGUF_HEADER_BYTES)
        try:
            magic = reader.read_exact(4)
            if magic != GGUF_MAGIC:
                raise ValueError(f"Invalid GGUF magic bytes: {magic!r}")
            version, tensor_count, kv_count = struct.unpack("<IQQ", reader.read_exact(20))
            if version not in (2, 3):
                raise ValueError(f"Unsupported GGUF version: {version}")
            if tensor_count > MAX_GGUF_TENSORS:
                raise ValueError(f"Invalid GGUF tensor count: {tensor_count}")
            if kv_count > MAX_GGUF_KV_COUNT:
                raise ValueError(f"Invalid GGUF metadata KV count: {kv_count}")

            metadata: dict[str, Any] = {}
            for _ in range(kv_count):
                k = _read_gguf_string(reader)
                (vtype,) = struct.unpack("<I", reader.read_exact(4))
                metadata[k] = _read_gguf_value(reader, vtype)

            tensors: dict[str, dict[str, Any]] = {}
            for _ in range(tensor_count):
                name = _read_gguf_string(reader)
                (n_dims,) = struct.unpack("<I", reader.read_exact(4))
                if n_dims > MAX_GGUF_DIMS:
                    raise ValueError(f"Invalid GGUF dimension count {n_dims} for {name!r}")
                dims = (
                    list(struct.unpack(f"<{n_dims}Q", reader.read_exact(8 * n_dims)))
                    if n_dims
                    else []
                )
                ggml_type, offset = struct.unpack("<IQ", reader.read_exact(12))
                tensors[name] = {
                    "dtype": _GGML_TYPE_NAMES.get(ggml_type, f"GGML_{ggml_type}"),
                    "shape": dims,
                    "offset": offset,
                }
        finally:
            reader.notify()

    return metadata, tensors, reader.bytes_read


def _detect_adapter_format(keys: list[str]) -> Literal["lora", "loha", "lokr", "dora"] | None:
    if any((".lokr_w1" in k or ".lokr_w2" in k) for k in keys):
        return "lokr"
    if any((".hada_w1_a" in k or ".hada_w1_b" in k or ".hada_t1" in k) for k in keys):
        return "loha"
    if any(".dora_scale" in k for k in keys):
        return "dora"
    lora_markers = (
        ".lora_down.weight",
        ".lora_up.weight",
        ".lora_A.weight",
        ".lora_B.weight",
        ".lora_A.default.weight",
        ".lora_B.default.weight",
    )
    if any(k.endswith(lora_markers) for k in keys):
        return "lora"
    return None


def _max_indexed_match(keys: list[str], pattern: str) -> int | None:
    rx = re.compile(pattern)
    highest: int | None = None
    for k in keys:
        m = rx.search(k)
        if m is not None:
            val = int(m.group(1))
            if highest is None or val > highest:
                highest = val
    return highest


def _infer_adapter_architecture(
    keys: list[str],
    shapes: dict[str, list[int]],
    metadata: dict[str, str],
) -> tuple[str | None, str | None, int]:
    """Infer target `(architecture_id, family, block_count)` for an adapter from headers."""
    # Exclude free-text `modelspec.title` so words like "Mossy" never trigger false matches.
    meta_blob = " ".join(
        str(metadata.get(mk, ""))
        for mk in (
            "modelspec.architecture",
            "ss_base_model_version",
            "ss_network_module",
            "ss_architecture",
        )
    ).lower()

    max_double = _max_indexed_match(keys, r"(?:^|[._])double_blocks[._](\d+)(?:[._]|$)")
    max_single = _max_indexed_match(keys, r"(?:^|[._])single_blocks[._](\d+)(?:[._]|$)")
    max_tblock = _max_indexed_match(keys, r"(?:^|[._])transformer_blocks[._](\d+)(?:[._]|$)")
    max_block = _max_indexed_match(keys, r"(?:^|[._])blocks[._](\d+)(?:[._]|$)")
    max_layer = _max_indexed_match(keys, r"(?:^|[._])layers[._](\d+)(?:[._]|$)")

    # 1. FLUX.1 vs FLUX.2
    if max_double is not None or max_single is not None or "flux" in meta_blob:
        count = (max_double + 1 if max_double is not None else 0) + (
            max_single + 1 if max_single is not None else 0
        )
        if "flux2" in meta_blob or "flux.2" in meta_blob or (
            max_single is not None and max_single >= 38
        ):
            return "flux2", "flux", count
        return "flux1", "flux", count

    # 2. MOSS-Image 5B (structural markers or explicit arch metadata)
    has_moss_struct = any(
        (
            "proj.ffn_down" in k
            or "proj_ffn_down" in k
            or "proj.ffn_up_gate" in k
            or "proj_ffn_up_gate" in k
            or "text_embedder.blocks." in k
            or "text_embedder_blocks_" in k
            or ("rope" in k and "bands" in k)
        )
        for k in keys
    )
    has_moss_meta = "moss" in meta_blob
    if has_moss_struct or has_moss_meta or (max_tblock is not None and max_tblock == 41):
        count = (
            (max_layer + 1)
            if max_layer is not None
            else (
                (max_tblock + 1)
                if max_tblock is not None
                else ((max_block + 1) if max_block is not None else 0)
            )
        )
        return "moss_image_5b", "moss_image", count

    # 3. Anima 2B / 2.9B / 3.8B (Cosmos-Predict2 DiT)
    has_anima_signal = (
        "anima" in meta_blob
        or "cosmos" in meta_blob
        or any("llm_adapter" in k or "adaln" in k for k in keys)
    )
    if (
        not has_anima_signal
        and max_block is not None
        and any(
            ("self_attn" in k or "cross_attn" in k or "mlp" in k)
            and ("blocks." in k or "blocks_" in k)
            for k in keys
        )
    ):
        in_dims = {s[1] for s in shapes.values() if len(s) >= 2}
        if bool(in_dims & {2048, 2560, 1024}) and max_block in range(20, 52):
            has_anima_signal = True

    if has_anima_signal:
        block_count = (max_block + 1) if max_block is not None else 0
        if "3.8b" in meta_blob or "38b" in meta_blob or (
            max_block is not None and max_block >= 40
        ):
            return "anima_38b", "anima", block_count
        if "2.9b" in meta_blob or "29b" in meta_blob or (
            max_block is not None and 28 <= max_block <= 39
        ):
            return "anima_29b", "anima", block_count
        if "2b" in meta_blob or (max_block is not None and max_block <= 27):
            return "anima_2b", "anima", block_count
        return None, "anima", block_count

    # 4. SDXL vs SD 1.5
    has_te2 = any(
        ("lora_te2_" in k or "conditioner.embedders.1" in k or "label_emb" in k) for k in keys
    )
    if "sdxl" in meta_blob or "xl_base" in meta_blob or has_te2:
        return "sdxl", "sdxl", 0

    has_sd15_unet = any(
        ("lora_unet_down_blocks_3" in k or "input_blocks.11" in k or "input_blocks_11" in k)
        for k in keys
    )
    has_sd15_te = any("lora_te_" in k for k in keys) and not has_te2
    if (
        "sd_v1" in meta_blob
        or "sd15" in meta_blob
        or "sd1.5" in meta_blob
        or "v1-5" in meta_blob
        or has_sd15_unet
        or (has_sd15_te and any("lora_unet_" in k for k in keys))
    ):
        return "sd15", "sd15", 0

    return None, None, 0


def _classify_non_checkpoint_asset(
    keys: list[str],
    metadata: dict[str, str],
) -> ModelKind:
    """Classify non-matching safetensors files as VAE, text encoder, controlnet, upscaler, etc."""
    meta_arch = " ".join(
        str(metadata.get(mk, ""))
        for mk in ("modelspec.architecture", "architecture")
    ).lower()

    if "controlnet" in meta_arch or any(
        (
            k.startswith("control_model.")
            or "controlnet_" in k
            or ".zero_convs." in k
            or k.startswith("zero_convs.")
            or "controlnet_cond_embedding" in k
        )
        for k in keys
    ):
        return "controlnet"

    has_diffusion = any(
        (
            "diffusion_model." in k
            or "double_blocks." in k
            or "llm_adapter." in k
            or "final_linear_video." in k
        )
        for k in keys
    )
    if not has_diffusion:
        has_enc = any(
            (k.startswith("encoder.") or k.startswith("first_stage_model.encoder.")) for k in keys
        )
        has_dec = any(
            (k.startswith("decoder.") or k.startswith("first_stage_model.decoder.")) for k in keys
        )
        has_quant = any(("quant_conv" in k or "post_quant_conv" in k) for k in keys)
        if "vae" in meta_arch or "autoencoder" in meta_arch or (has_enc and has_dec) or has_quant:
            return "vae"

    if not has_diffusion:
        has_clip = any(
            (
                "text_model.encoder." in k
                or "text_model.embeddings." in k
                or k.startswith("cond_stage_model.")
                or k.startswith("conditioner.embedders.")
            )
            for k in keys
        )
        has_llm = (
            any(k.startswith(("model.layers.", "model.language_model.layers.")) for k in keys)
            and any(
                ("embed_tokens" in k or "lm_head" in k or k == "model.norm.weight") for k in keys
            )
        )
        has_t5 = any(k.startswith("encoder.block.") for k in keys) and any(
            (k == "shared.weight" or "encoder.embed_tokens" in k or "final_layer_norm" in k)
            for k in keys
        )
        if (
            any(tok in meta_arch for tok in ("clip", "t5", "qwen", "text_encoder", "tokenizer"))
            or has_clip
            or has_llm
            or has_t5
        ):
            return "text_encoder"

    has_rcan = any(k.startswith("body.0.body.") for k in keys) and any(
        k.startswith("tail.") for k in keys
    )
    has_plksr = any(k.startswith("feats.0.") for k in keys) and any(
        ("channel_mixer" in k or ".lk.conv." in k or ".refine." in k) for k in keys
    )
    if has_rcan or has_plksr or any(
        (
            "RRDB_trunk." in k
            or ".rdb1." in k
            or "model.1.sub." in k
            or "residual_group." in k
            or "conv_first." in k
            or "conv_hr." in k
            or "block_1.c1_r." in k
            or "upsample.0.weight" in k
            or k.startswith(("before_RG.", "conv_before_upsample.", "conv_after_body."))
        )
        for k in keys
    ):
        return "upscaler"

    return "unknown"


def _matches_profile(
    keys: list[str],
    shapes: dict[str, list[int]],
    profile: ArchProfile,
) -> bool:
    fp = profile.fingerprint
    for pat in fp.required_key_patterns:
        rx = re.compile(pat)
        if not any(rx.search(k) for k in keys):
            return False
    for pat in fp.forbidden_key_patterns:
        rx = re.compile(pat)
        if any(rx.search(k) for k in keys):
            return False
    for inv in fp.shape_invariants:
        rx = re.compile(inv.key_pattern)
        matched = [k for k in keys if rx.search(k)]
        if not matched:
            return False
        if not any(shapes.get(k) == inv.expected_dims for k in matched):
            return False
    return True


def _detect_variants(
    profile: ArchProfile,
    keys: list[str],
    metadata: dict[str, str],
    dtypes: dict[str, int],
) -> list[str]:
    """Detect architecture variants without false positives on BF16/FP16 checkpoints."""
    dtype_keys = set(dtypes)
    found: list[str] = []

    for detector in profile.variant_detectors:
        if detector.id == "int8_convrot":
            has_i8 = bool(dtype_keys & {"I8", "INT8"})
            has_meta = any(_is_truthy_metadata(metadata.get(mk)) for mk in detector.metadata_keys)
            has_quant_key = any(
                re.search(pat, k) for pat in detector.key_patterns for k in keys
            )
            if has_i8 or has_meta or has_quant_key:
                found.append(detector.id)
            continue

        matched = False
        if detector.metadata_keys and any(
            _is_truthy_metadata(metadata.get(mk)) for mk in detector.metadata_keys
        ):
            matched = True
        if not matched and detector.required_dtypes:
            expected_dtypes: set[str] = set()
            for dt in detector.required_dtypes:
                expected_dtypes.update(_DTYPE_ALIASES.get(dt, {dt}))
            if dtype_keys & expected_dtypes:
                matched = True
        if not matched and detector.key_patterns and any(
            re.search(pat, k) for pat in detector.key_patterns for k in keys
        ):
            matched = True
        if matched:
            found.append(detector.id)

    return found



_NOISY_METADATA_KEYS: frozenset[str] = frozenset({"prompt", "workflow", "extra_pnginfo"})
_FLOW_MATCHING_FAMILIES: frozenset[str] = frozenset({"anima", "flux", "moss_image"})


def _detect_prediction_type(
    keys: list[str],
    metadata: dict[str, str],
    family: str | None,
) -> PredictionType:
    """Detect noise prediction objective strictly from headers and metadata."""
    if family in _FLOW_MATCHING_FAMILIES or any("adaln_modulation" in k for k in keys):
        return "flow_matching"

    if any(k == "v_pred" or k.endswith(".v_pred") for k in keys):
        return "v_prediction"

    raw_ss_v = metadata.get("ss_v_prediction")
    if raw_ss_v is not None:
        val = str(raw_ss_v).strip().lower()
        if val in ("true", "1", "yes"):
            return "v_prediction"
        if val in ("false", "0", "no"):
            return "epsilon"

    raw_pt = metadata.get("prediction_type") or metadata.get("modelspec.prediction_type")
    if raw_pt is not None:
        pt = str(raw_pt).strip().lower()
        if "v_prediction" in pt or pt == "v" or "v-pred" in pt:
            return "v_prediction"
        if "flow" in pt or "rectified" in pt:
            return "flow_matching"
        if "epsilon" in pt or pt == "eps":
            return "epsilon"

    if family in ("sd15", "sdxl"):
        return "epsilon"
    return "unknown"


def _detect_lineage_indicators(metadata: dict[str, str], filename: str) -> list[str]:
    """Detect fine-tuning lineage tags (Pony, Illustrious, NoobAI, Animagine) safely."""
    clean_vals = [
        str(v)
        for k, v in metadata.items()
        if k.lower() not in _NOISY_METADATA_KEYS and len(str(v)) < 1000
    ]
    combined = f"{filename} {' '.join(clean_vals)}".lower()
    indicators: list[str] = []
    if re.search(r"(^|[^a-z])(pony|ponydiffusion)([^a-z]|$)", combined):
        indicators.append("Pony")
    if "noobai" in combined:
        indicators.append("NoobAI")
    if "illustrious" in combined:
        indicators.append("Illustrious")
    if "animagine" in combined:
        indicators.append("Animagine")
    return indicators


def _classify_safetensors_headers(
    path: Path,
    stat_size: int,
    stat_mtime_ns: int,
    tensors: dict[str, dict[str, Any]],
    metadata: dict[str, str],
    bytes_read: int,
    shard_paths: list[str] | None = None,
) -> ModelInspectionResult:
    keys = list(tensors.keys())
    shapes: dict[str, list[int]] = {
        k: [int(d) for d in v["shape"]] for k, v in tensors.items()
    }
    dtypes: dict[str, int] = {}
    param_count = 0
    for info in tensors.values():
        dt = str(info["dtype"])
        dtypes[dt] = dtypes.get(dt, 0) + 1
        shape = info["shape"]
        if shape:
            param_count += math.prod(int(d) for d in shape)

    sample_shapes = dict(list(shapes.items())[:MAX_SAMPLE_SHAPES])
    adapter_fmt = _detect_adapter_format(keys)
    sharded = bool(shard_paths and len(shard_paths) > 1)
    effective_shards = shard_paths or ([str(path)] if sharded else [])

    if adapter_fmt is not None:
        arch_id, family, block_count = _infer_adapter_architecture(keys, shapes, metadata)
        return ModelInspectionResult(
            path=str(path),
            filename=path.name,
            file_format="safetensors",
            model_kind="adapter",
            adapter_format=adapter_fmt,
            architecture_id=arch_id,
            family=family,
            is_valid=True,
            size_bytes=stat_size,
            mtime_ns=stat_mtime_ns,
            header_bytes_read=bytes_read,
            key_count=len(keys),
            block_count=block_count,
            param_count=param_count,
            dtypes=dtypes,
            metadata_keys=sorted(metadata.keys()),
            sharded=sharded,
            shard_paths=effective_shards,
            sample_shapes=sample_shapes,
        )

    matched_profile: ArchProfile | None = None
    for profile in load_profiles().values():
        if _matches_profile(keys, shapes, profile):
            matched_profile = profile
            break

    components: list[str] = []
    block_count = 0
    variants: list[str] = []
    arch_id = None
    family = None
    model_kind: ModelKind

    if matched_profile is not None:
        model_kind = "checkpoint"
        arch_id = matched_profile.id
        family = matched_profile.family
        components = [
            comp.id
            for comp in matched_profile.components
            if any(re.search(comp.pattern, k) for k in keys)
        ]
        block_count = sum(
            1
            for blk in matched_profile.blocks
            if any(re.search(blk.pattern, k) for k in keys)
        )
        variants = _detect_variants(matched_profile, keys, metadata, dtypes)
    else:
        model_kind = _classify_non_checkpoint_asset(keys, metadata)
        if _is_truthy_metadata(metadata.get("modelspec.fp16_rescaled")):
            variants.append("rescaled_fp16")
        if bool(set(dtypes) & {"I8", "INT8"}) or _is_truthy_metadata(
            metadata.get("quantization.int8_convrot")
        ):
            variants.append("int8_convrot")

    prediction_type: PredictionType = (
        _detect_prediction_type(keys, metadata, family)
        if model_kind == "checkpoint"
        else "unknown"
    )
    lineage_indicators = (
        _detect_lineage_indicators(metadata, path.name)
        if model_kind == "checkpoint"
        else []
    )

    return ModelInspectionResult(
        path=str(path),
        filename=path.name,
        file_format="safetensors",
        model_kind=model_kind,
        architecture_id=arch_id,
        family=family,
        is_valid=True,
        size_bytes=stat_size,
        mtime_ns=stat_mtime_ns,
        header_bytes_read=bytes_read,
        key_count=len(keys),
        block_count=block_count,
        param_count=param_count,
        components=components,
        dtypes=dtypes,
        variants=variants,
        prediction_type=prediction_type,
        lineage_indicators=lineage_indicators,
        metadata_keys=sorted(metadata.keys()),
        sharded=sharded,
        shard_paths=effective_shards,
        sample_shapes=sample_shapes,
    )


def inspect_model(path: str | Path) -> ModelInspectionResult:
    """Inspect a checkpoint or adapter file strictly via headers (never loads payloads)."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return ModelInspectionResult(
            path=str(p),
            filename=p.name,
            file_format="unknown",
            model_kind="unknown",
            is_valid=False,
            error=f"File does not exist: {p}",
        )

    stat = p.stat()
    suffix = p.suffix.lower()

    if suffix in PICKLE_SUFFIXES:
        return ModelInspectionResult(
            path=str(p),
            filename=p.name,
            file_format="pickle",
            model_kind="unknown",
            is_valid=False,
            error=(
                f"Pickle format ({suffix}) is blocked for security and RAM safety; "
                "convert to .safetensors first."
            ),
            size_bytes=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
        )

    if suffix == ".safetensors":
        shards = resolve_shard_paths(p)
        if len(shards) > 1:
            return inspect_sharded_safetensors(shards)
        try:
            tensors, metadata, bytes_read = read_safetensors_header(p)
        except Exception as exc:
            return ModelInspectionResult(
                path=str(p),
                filename=p.name,
                file_format="safetensors",
                model_kind="unknown",
                is_valid=False,
                error=f"Invalid safetensors header: {exc}",
                size_bytes=stat.st_size,
                mtime_ns=stat.st_mtime_ns,
            )
        return _classify_safetensors_headers(
            p, stat.st_size, stat.st_mtime_ns, tensors, metadata, bytes_read
        )

    if suffix == ".gguf":
        try:
            metadata, tensors, bytes_read = read_gguf_header(p)
        except Exception as exc:
            return ModelInspectionResult(
                path=str(p),
                filename=p.name,
                file_format="gguf",
                model_kind="unknown",
                is_valid=False,
                error=f"Corrupt or unsupported GGUF header: {exc}",
                size_bytes=stat.st_size,
                mtime_ns=stat.st_mtime_ns,
            )
        dtypes: dict[str, int] = {}
        param_count = 0
        sample_shapes: dict[str, list[int]] = {}
        for name, info in tensors.items():
            dt = str(info["dtype"])
            dtypes[dt] = dtypes.get(dt, 0) + 1
            shape = [int(d) for d in info["shape"]]
            if shape:
                param_count += math.prod(shape)
            if len(sample_shapes) < MAX_SAMPLE_SHAPES:
                sample_shapes[name] = shape
        raw_arch = metadata.get("general.architecture")
        family = str(raw_arch) if isinstance(raw_arch, str) else None
        gguf_kind: ModelKind = (
            "text_encoder"
            if (family is not None and family.lower() in _GGUF_TEXT_ENCODER_ARCHS)
            else "checkpoint"
        )
        return ModelInspectionResult(
            path=str(p),
            filename=p.name,
            file_format="gguf",
            model_kind=gguf_kind,
            family=family,
            is_valid=True,
            size_bytes=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
            header_bytes_read=bytes_read,
            key_count=len(tensors),
            param_count=param_count,
            dtypes=dtypes,
            variants=["gguf"],
            metadata_keys=sorted(metadata.keys()),
            sample_shapes=sample_shapes,
        )

    return ModelInspectionResult(
        path=str(p),
        filename=p.name,
        file_format="unknown",
        model_kind="unknown",
        is_valid=False,
        error=f"Unsupported model file extension: {suffix or '(none)'}",
        size_bytes=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
    )


def inspect_sharded_safetensors(shard_paths: list[Path]) -> ModelInspectionResult:
    """Inspect a grouped set of sharded `.safetensors` files strictly via headers."""
    ordered = sorted(shard_paths, key=lambda p: p.name)
    first = ordered[0]
    merged_tensors: dict[str, dict[str, Any]] = {}
    merged_metadata: dict[str, str] = {}
    total_size = 0
    max_mtime = 0
    total_bytes_read = 0

    try:
        for shard in ordered:
            st = shard.stat()
            total_size += st.st_size
            max_mtime = max(max_mtime, st.st_mtime_ns)
            tensors, metadata, bytes_read = read_safetensors_header(shard)
            merged_tensors.update(tensors)
            merged_metadata.update(metadata)
            total_bytes_read += bytes_read
    except Exception as exc:
        return ModelInspectionResult(
            path=str(first),
            filename=first.name,
            file_format="safetensors",
            model_kind="unknown",
            is_valid=False,
            error=f"Invalid sharded safetensors header: {exc}",
            size_bytes=total_size,
            mtime_ns=max_mtime,
            header_bytes_read=total_bytes_read,
            sharded=True,
            shard_paths=[str(p) for p in ordered],
        )

    return _classify_safetensors_headers(
        first,
        total_size,
        max_mtime,
        merged_tensors,
        merged_metadata,
        total_bytes_read,
        shard_paths=[str(p) for p in ordered],
    )
