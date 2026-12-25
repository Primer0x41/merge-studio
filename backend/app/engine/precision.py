"""Device selection, FP32 math-floor helpers, output dtype resolution, and finiteness checks."""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)

_OUTPUT_DTYPE_MAP: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
    "fp8_e4m3fn": torch.float8_e4m3fn,
    "float8_e4m3fn": torch.float8_e4m3fn,
    "fp8_e5m2": torch.float8_e5m2,
    "float8_e5m2": torch.float8_e5m2,
}

_FP8_TORCH_DTYPES: frozenset[torch.dtype] = frozenset(
    {torch.float8_e4m3fn, torch.float8_e5m2}
)

_TORCH_DTYPE_NAMES: dict[torch.dtype, str] = {
    torch.bfloat16: "bf16",
    torch.float16: "fp16",
    torch.float32: "fp32",
    torch.float8_e4m3fn: "fp8_e4m3fn",
    torch.float8_e5m2: "fp8_e5m2",
}


def select_device(requested: str = "auto") -> torch.device:
    """Resolve `"auto"`, `"cuda"`, `"cuda:N"`, or `"cpu"` cleanly with CUDA fallback."""
    norm = (requested or "auto").strip().lower()
    if norm == "auto":
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    if norm == "cpu":
        return torch.device("cpu")
    if norm == "cuda" or norm.startswith("cuda:"):
        if torch.cuda.is_available():
            return torch.device(norm)
        logger.warning("CUDA requested (%s) but unavailable; falling back to CPU.", norm)
        return torch.device("cpu")
    raise ValueError(f"Unsupported device specification: {requested!r}")


def to_math_tensor(
    tensor: torch.Tensor,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Cast a tensor to FP32 for merge arithmetic, defaulting to the tensor's own device."""
    target_device = tensor.device if device is None else torch.device(device)
    if tensor.dtype == torch.float32 and tensor.device == target_device:
        return tensor
    return tensor.to(device=target_device, dtype=torch.float32)


def resolve_output_dtype(dtype_name: str) -> torch.dtype:
    """Map a recipe output dtype string to its corresponding `torch.dtype`."""
    key = dtype_name.strip().lower()
    if key not in _OUTPUT_DTYPE_MAP:
        supported = ", ".join(sorted({"bf16", "fp16", "fp32", "fp8_e4m3fn", "fp8_e5m2"}))
        raise ValueError(f"Unsupported output dtype {dtype_name!r}; expected one of: {supported}")
    return _OUTPUT_DTYPE_MAP[key]


def canonical_dtype_name(dtype: torch.dtype) -> str:
    """Return MergeStudio's canonical short name for a `torch.dtype`."""
    return _TORCH_DTYPE_NAMES.get(dtype, str(dtype).replace("torch.", ""))


def cast_output_tensor(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Cast a merged FP32 tensor to the requested output dtype."""
    if tensor.dtype == dtype:
        return tensor
    return tensor.to(dtype=dtype)


def is_tensor_finite(tensor: torch.Tensor) -> bool:
    """Return True iff every element in `tensor` is finite (handles FP8 safely)."""
    if not isinstance(tensor, torch.Tensor):
        return True
    if tensor.numel() == 0:
        return True
    if tensor.is_floating_point() or tensor.is_complex():
        check_t = tensor.to(dtype=torch.float32) if tensor.dtype in _FP8_TORCH_DTYPES else tensor
        return bool(torch.isfinite(check_t).all().item())
    return True
