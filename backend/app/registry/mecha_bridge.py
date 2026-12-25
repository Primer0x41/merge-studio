"""Bridge between MergeStudio `ArchProfile`s and `sd_mecha.extensions.model_configs`."""

from __future__ import annotations

import re
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from sd_mecha.extensions import model_configs

from app.registry import get_profile
from app.registry.detector import read_checkpoint_headers

BUILTIN_CONFIG_MAP: dict[str, str] = {
    "sd15": "sd1-ldm",
    "sdxl": "sdxl-sgm",
    "flux1": "flux-flux",
}

_SAFETENSORS_DTYPE_TO_MECHA: dict[str, str] = {
    "F64": "float64",
    "F32": "float32",
    "F16": "float16",
    "BF16": "bfloat16",
    "F8_E4M3": "float8_e4m3fn",
    "F8_E5M2": "float8_e5m2",
    "I64": "int64",
    "I32": "int32",
    "I16": "int16",
    "I8": "int8",
    "U8": "uint8",
    "BOOL": "bool",
}

_REGISTRY_LOCK = threading.Lock()


def mecha_config_id(arch_id: str) -> str:
    """Return the canonical MergeStudio config identifier registered in `sd_mecha`."""
    return f"{arch_id}-mergestudio"


def get_builtin_config_id(arch_id: str) -> str | None:
    """Return the built-in `sd_mecha` config ID for architectures with exact upstream presets."""
    return BUILTIN_CONFIG_MAP.get(arch_id)


def _assign_component(
    key: str,
    compiled_components: list[tuple[str, re.Pattern[str]]],
) -> str:
    for comp_id, rx in compiled_components:
        if rx.search(key):
            return comp_id
    return "diffuser"


def build_mecha_config_from_headers(
    arch_id: str,
    header_tensors: Mapping[str, Mapping[str, Any]],
    *,
    identifier: str | None = None,
) -> model_configs.ModelConfigImpl:
    """Construct a `ModelConfigImpl` strictly from safetensors header tensor metadata."""
    profile = get_profile(arch_id)
    compiled_components = [(c.id, re.compile(c.pattern)) for c in profile.components]

    grouped: dict[str, dict[str, model_configs.KeyMetadata]] = {}
    for key, info in header_tensors.items():
        comp_id = _assign_component(key, compiled_components)
        raw_shape = info.get("shape", [])
        shape = tuple(int(dim) for dim in raw_shape)
        raw_dtype = str(info.get("dtype", "F32"))
        dtype = _SAFETENSORS_DTYPE_TO_MECHA.get(raw_dtype, "float32")
        grouped.setdefault(comp_id, {})[key] = model_configs.KeyMetadata(
            shape=shape,
            dtype=dtype,
            optional=True,
        )

    if not grouped:
        grouped["diffuser"] = {}

    components = {
        comp_id: model_configs.ModelComponent(keys)
        for comp_id, keys in grouped.items()
    }
    return model_configs.ModelConfigImpl(
        identifier=identifier or mecha_config_id(arch_id),
        components=components,
    )


def register_header_config(
    arch_id: str,
    header_tensors: Mapping[str, Mapping[str, Any]],
    *,
    identifier: str | None = None,
    force_replace: bool = False,
) -> model_configs.ModelConfig:
    """Thread-safely register a header-derived `ModelConfig` in `sd_mecha`."""
    resolved_id = identifier or mecha_config_id(arch_id)
    cfg = build_mecha_config_from_headers(arch_id, header_tensors, identifier=resolved_id)

    with _REGISTRY_LOCK:
        if model_configs.exists(cfg):
            if not force_replace:
                return model_configs.resolve(resolved_id)
            registry = getattr(model_configs, "_model_configs_registry_base", None)
            if isinstance(registry, dict):
                registry[resolved_id] = cfg
                return cfg
            return model_configs.resolve(resolved_id)

        model_configs.register(cfg)
        return cfg


def unregister_header_config(identifier: str) -> None:
    """Remove an ephemeral compilation-scoped `ModelConfig` from `sd_mecha` safely."""
    with _REGISTRY_LOCK:
        registry = getattr(model_configs, "_model_configs_registry_base", None)
        if isinstance(registry, dict):
            registry.pop(identifier, None)


def ensure_mecha_config(
    arch_id: str,
    *,
    checkpoint_path: str | Path | None = None,
    header_tensors: Mapping[str, Mapping[str, Any]] | None = None,
    identifier: str | None = None,
    use_builtin: bool = False,
    force_replace: bool = False,
) -> model_configs.ModelConfig:
    """Resolve a built-in `sd_mecha` config or register a header-derived config."""
    if use_builtin and arch_id in BUILTIN_CONFIG_MAP:
        return model_configs.resolve(BUILTIN_CONFIG_MAP[arch_id])

    if header_tensors is not None:
        return register_header_config(
            arch_id,
            header_tensors,
            identifier=identifier,
            force_replace=force_replace,
        )

    if checkpoint_path is not None:
        tensors, _meta, _bytes = read_checkpoint_headers(Path(checkpoint_path))
        return register_header_config(
            arch_id,
            tensors,
            identifier=identifier,
            force_replace=force_replace,
        )

    resolved_id = identifier or mecha_config_id(arch_id)
    with _REGISTRY_LOCK:
        try:
            return model_configs.resolve(resolved_id)
        except KeyError:
            pass

    if arch_id in BUILTIN_CONFIG_MAP:
        return model_configs.resolve(BUILTIN_CONFIG_MAP[arch_id])

    return register_header_config(arch_id, {}, identifier=resolved_id, force_replace=False)
