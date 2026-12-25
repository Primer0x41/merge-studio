"""Tier-1 core merge algorithms (FP32 math floor + exact boundary identities).

Methods:
- `weighted_sum`
- `slerp`
- `nuslerp`
- `add_difference`
- `task_arithmetic`
- `model_stock`
- `clamp`
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence

import torch
from sd_mecha.extensions.merge_methods import Parameter, Return, merge_method
from torch import Tensor

from app.engine.precision import to_math_tensor


def _alpha_scalar(alpha: Tensor | float) -> float:
    if isinstance(alpha, Tensor):
        return float(alpha.detach().reshape(-1)[0].item())
    return float(alpha)


def _parse_float_list(raw: str, count: int, default: float = 1.0) -> list[float]:
    if not raw or not raw.strip():
        return [default] * count
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return [default] * count
    if not isinstance(parsed, list):
        return [default] * count
    out: list[float] = []
    for idx in range(count):
        if idx < len(parsed) and parsed[idx] is not None:
            out.append(float(parsed[idx]))
        else:
            out.append(default)
    return out


def _resolve_weights(weights: Sequence[float] | None, count: int) -> list[float]:
    if weights is None:
        return [1.0] * count
    return [float(weights[i]) if i < len(weights) else 1.0 for i in range(count)]


def weighted_sum_tensor(a: Tensor, b: Tensor, alpha: float = 0.5) -> Tensor:
    """Linearly interpolate `(1 - alpha) * a + alpha * b` in FP32."""
    if math.isclose(alpha, 0.0, abs_tol=1e-12):
        return to_math_tensor(a).clone()
    if math.isclose(alpha, 1.0, abs_tol=1e-12):
        return to_math_tensor(b, device=a.device).clone()
    af = to_math_tensor(a)
    bf = to_math_tensor(b, device=af.device)
    return torch.lerp(af, bf, alpha)


def slerp_tensor(
    a: Tensor,
    b: Tensor,
    alpha: float = 0.5,
    *,
    dot_threshold: float = 0.9995,
    eps: float = 1e-8,
) -> Tensor:
    """Spherical linear interpolation in FP32 with collinear/zero-norm linear fallback."""
    if math.isclose(alpha, 0.0, abs_tol=1e-12):
        return to_math_tensor(a).clone()
    if math.isclose(alpha, 1.0, abs_tol=1e-12):
        return to_math_tensor(b, device=a.device).clone()

    af = to_math_tensor(a)
    bf = to_math_tensor(b, device=af.device)
    if af.numel() == 0:
        return af

    norm_a = torch.linalg.vector_norm(af)
    norm_b = torch.linalg.vector_norm(bf)
    if float(norm_a.item()) < eps or float(norm_b.item()) < eps:
        return torch.lerp(af, bf, alpha)

    ua = af / norm_a
    ub = bf / norm_b
    dot = (ua * ub).sum().clamp(-1.0, 1.0)
    dot_val = float(dot.item())
    if abs(dot_val) > dot_threshold:
        return torch.lerp(af, bf, alpha)

    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)
    if float(sin_omega.abs().item()) < eps:
        return torch.lerp(af, bf, alpha)

    w_a = torch.sin((1.0 - alpha) * omega) / sin_omega
    w_b = torch.sin(alpha * omega) / sin_omega
    target_norm = torch.lerp(norm_a, norm_b, alpha)
    res = (w_a * ua + w_b * ub) * target_norm
    if not bool(torch.isfinite(res).all().item()):
        return torch.lerp(af, bf, alpha)
    return res


def nuslerp_tensor(
    a: Tensor,
    b: Tensor,
    alpha: float = 0.5,
    *,
    base: Tensor | None = None,
    dot_threshold: float = 0.9995,
    eps: float = 1e-8,
) -> Tensor:
    """Normalized spherical linear interpolation (optional task-vector centering around `base`)."""
    if math.isclose(alpha, 0.0, abs_tol=1e-12):
        return to_math_tensor(a).clone()
    if math.isclose(alpha, 1.0, abs_tol=1e-12):
        return to_math_tensor(b, device=a.device).clone()

    af = to_math_tensor(a)
    bf = to_math_tensor(b, device=af.device)
    if base is not None:
        basef = to_math_tensor(base, device=af.device)
        da = af - basef
        db = bf - basef
        blended = slerp_tensor(da, db, alpha, dot_threshold=dot_threshold, eps=eps)
        return basef + blended

    return slerp_tensor(af, bf, alpha, dot_threshold=dot_threshold, eps=eps)


def add_difference_tensor(
    a: Tensor,
    b: Tensor,
    c: Tensor | None = None,
    alpha: float = 1.0,
) -> Tensor:
    """Compute `a + alpha * (b - c)` (or `a + alpha * b` when `c` is None) in FP32."""
    af = to_math_tensor(a)
    if math.isclose(alpha, 0.0, abs_tol=1e-12):
        return af.clone()
    bf = to_math_tensor(b, device=af.device)
    if c is None:
        return af + alpha * bf
    cf = to_math_tensor(c, device=af.device)
    return af + alpha * (bf - cf)


def task_arithmetic_tensor(
    base: Tensor,
    *models: Tensor,
    alpha: float = 1.0,
    normalize: bool = False,
    weights: Sequence[float] | None = None,
) -> Tensor:
    """Compute `base + alpha * sum(w_i * (m_i - base))` (optionally normalized) in FP32."""
    basef = to_math_tensor(base)
    if not models or math.isclose(alpha, 0.0, abs_tol=1e-12):
        return basef.clone()

    w_list = _resolve_weights(weights, len(models))
    total_delta = torch.zeros_like(basef)
    abs_w_sum = 0.0
    for w, m in zip(w_list, models, strict=True):
        if math.isclose(w, 0.0, abs_tol=1e-12):
            continue
        total_delta = total_delta + w * (to_math_tensor(m, device=basef.device) - basef)
        abs_w_sum += abs(w)
    if normalize and abs_w_sum > 1e-12:
        total_delta = total_delta / abs_w_sum
    return basef + alpha * total_delta


def model_stock_tensor(
    base: Tensor,
    *models: Tensor,
    alpha: float = 1.0,
    cos_eps: float = 1e-6,
    weights: Sequence[float] | None = None,
) -> Tensor:
    """Model Stock delta merge using cosine-agreement interpolation coefficient `t` in FP32."""
    basef = to_math_tensor(base)
    if not models or math.isclose(alpha, 0.0, abs_tol=1e-12):
        return basef.clone()

    w_list = _resolve_weights(weights, len(models))
    deltas = [to_math_tensor(m, device=basef.device) - basef for m in models]
    n = len(deltas)
    abs_w_sum = sum(abs(w) for w in w_list)
    if abs_w_sum <= 1e-12:
        return basef.clone()

    w_tensor = torch.tensor(w_list, device=basef.device, dtype=torch.float32)
    view_shape = (n,) + (1,) * basef.ndim
    d_avg = (torch.stack(deltas, dim=0) * w_tensor.reshape(view_shape)).sum(dim=0) / abs_w_sum
    if n == 1:
        return basef + alpha * d_avg

    flat_deltas = [d.reshape(-1) for d in deltas]
    cos_vals: list[Tensor] = []
    for i in range(n):
        for j in range(i + 1, n):
            ni = torch.linalg.vector_norm(flat_deltas[i])
            nj = torch.linalg.vector_norm(flat_deltas[j])
            denom_norm = ni * nj
            if float(denom_norm.item()) < cos_eps:
                cos_vals.append(basef.new_tensor(0.0))
            else:
                cos_vals.append(
                    torch.clamp((flat_deltas[i] * flat_deltas[j]).sum() / denom_norm, -1.0, 1.0)
                )

    cos_theta = torch.stack(cos_vals).mean()
    denom = 1.0 + (n - 1) * cos_theta
    if float(denom.abs().item()) < cos_eps:
        t = basef.new_tensor(0.0)
    else:
        t = torch.clamp((n * cos_theta) / denom, -1.0, 1.0)
    return basef + alpha * t * d_avg


def clamp_tensor(
    a: Tensor,
    low_ref: Tensor,
    high_ref: Tensor,
    alpha: float = 1.0,
    *,
    stiffness: float = 0.0,
) -> Tensor:
    """Clamp `a` to elementwise `[min(low_ref, high_ref), max(low_ref, high_ref)]` in FP32."""
    af = to_math_tensor(a)
    if math.isclose(alpha, 0.0, abs_tol=1e-12):
        return af.clone()

    b1 = to_math_tensor(low_ref, device=af.device)
    b2 = to_math_tensor(high_ref, device=af.device)
    minimums = torch.minimum(b1, b2)
    maximums = torch.maximum(b1, b2)

    if stiffness > 0.0:
        avg = 0.5 * (b1 + b2)
        smallest_pos = maximums
        largest_neg = minimums
        for bound in (b1, b2):
            smallest_pos = torch.where(
                (smallest_pos >= bound) & (bound >= avg), bound, smallest_pos
            )
            largest_neg = torch.where((largest_neg <= bound) & (bound <= avg), bound, largest_neg)
        maximums = (1.0 - stiffness) * maximums + stiffness * smallest_pos
        minimums = (1.0 - stiffness) * minimums + stiffness * largest_neg

    clamped = torch.minimum(torch.maximum(af, minimums), maximums)
    if math.isclose(alpha, 1.0, abs_tol=1e-12):
        return clamped
    return torch.lerp(af, clamped, alpha)


@merge_method(identifier="ms_weighted_sum", register=True)
def ms_weighted_sum(
    a: Parameter(Tensor, "weight"),
    b: Parameter(Tensor, "weight"),
    alpha: Parameter(Tensor, "param") = 0.5,
) -> Return(Tensor, "weight"):
    return weighted_sum_tensor(a, b, _alpha_scalar(alpha))


@merge_method(identifier="ms_slerp", register=True)
def ms_slerp(
    a: Parameter(Tensor, "weight"),
    b: Parameter(Tensor, "weight"),
    alpha: Parameter(Tensor, "param") = 0.5,
    dot_threshold: Parameter(float, "param") = 0.9995,
) -> Return(Tensor, "weight"):
    return slerp_tensor(a, b, _alpha_scalar(alpha), dot_threshold=float(dot_threshold))


@merge_method(identifier="ms_nuslerp", register=True)
def ms_nuslerp(
    a: Parameter(Tensor, "weight"),
    b: Parameter(Tensor, "weight"),
    alpha: Parameter(Tensor, "param") = 0.5,
    dot_threshold: Parameter(float, "param") = 0.9995,
) -> Return(Tensor, "weight"):
    return nuslerp_tensor(a, b, _alpha_scalar(alpha), dot_threshold=float(dot_threshold))


@merge_method(identifier="ms_nuslerp_task", register=True)
def ms_nuslerp_task(
    a: Parameter(Tensor, "weight"),
    b: Parameter(Tensor, "weight"),
    base: Parameter(Tensor, "weight"),
    alpha: Parameter(Tensor, "param") = 0.5,
    dot_threshold: Parameter(float, "param") = 0.9995,
) -> Return(Tensor, "weight"):
    return nuslerp_tensor(a, b, _alpha_scalar(alpha), base=base, dot_threshold=float(dot_threshold))


@merge_method(identifier="ms_add_difference", register=True)
def ms_add_difference(
    a: Parameter(Tensor, "weight"),
    b: Parameter(Tensor, "weight"),
    c: Parameter(Tensor, "weight"),
    alpha: Parameter(Tensor, "param") = 1.0,
) -> Return(Tensor, "weight"):
    return add_difference_tensor(a, b, c, _alpha_scalar(alpha))


@merge_method(identifier="ms_task_arithmetic", register=True)
def ms_task_arithmetic(
    base: Parameter(Tensor, "weight"),
    *models: Parameter(Tensor, "weight"),
    alpha: Parameter(Tensor, "param") = 1.0,
    normalize: Parameter(bool, "param") = False,
    weights_json: Parameter(str, "param") = "",
) -> Return(Tensor, "weight"):
    w_list = _parse_float_list(str(weights_json), len(models), default=1.0)
    return task_arithmetic_tensor(
        base,
        *models,
        alpha=_alpha_scalar(alpha),
        normalize=bool(normalize),
        weights=w_list,
    )


@merge_method(identifier="ms_model_stock", register=True)
def ms_model_stock(
    base: Parameter(Tensor, "weight"),
    *models: Parameter(Tensor, "weight"),
    alpha: Parameter(Tensor, "param") = 1.0,
    cos_eps: Parameter(float, "param") = 1e-6,
    weights_json: Parameter(str, "param") = "",
) -> Return(Tensor, "weight"):
    w_list = _parse_float_list(str(weights_json), len(models), default=1.0)
    return model_stock_tensor(
        base,
        *models,
        alpha=_alpha_scalar(alpha),
        cos_eps=float(cos_eps),
        weights=w_list,
    )


@merge_method(identifier="ms_clamp", register=True)
def ms_clamp(
    a: Parameter(Tensor, "weight"),
    low_ref: Parameter(Tensor, "weight"),
    high_ref: Parameter(Tensor, "weight"),
    alpha: Parameter(Tensor, "param") = 1.0,
    stiffness: Parameter(float, "param") = 0.0,
) -> Return(Tensor, "weight"):
    return clamp_tensor(a, low_ref, high_ref, _alpha_scalar(alpha), stiffness=float(stiffness))
