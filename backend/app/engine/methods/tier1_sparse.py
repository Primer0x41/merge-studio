"""Tier-1 sparse and task-vector merge algorithms (FP32 math floor + deterministic RNG).

Supports both global defaults and per-model weights & densities across:
- `ties`
- `dare_linear`
- `dare_ties`
- `della`
- `breadcrumbs_ties`
- `sce`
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


def _parse_optional_floats(raw: str, count: int) -> list[float | None] | None:
    if not raw or not raw.strip():
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, list):
        return None
    out: list[float | None] = []
    for idx in range(count):
        if idx < len(parsed) and parsed[idx] is not None:
            out.append(float(parsed[idx]))
        else:
            out.append(None)
    return out


def _resolve_weights(weights: Sequence[float | None] | None, count: int) -> list[float]:
    if weights is None:
        return [1.0] * count
    return [
        float(weights[i]) if (i < len(weights) and weights[i] is not None) else 1.0
        for i in range(count)
    ]


def _resolve_densities(
    densities: Sequence[float | None] | None,
    count: int,
    fallback: float,
) -> list[float]:
    if densities is None:
        return [float(fallback)] * count
    return [
        float(densities[i])
        if (i < len(densities) and densities[i] is not None)
        else float(fallback)
        for i in range(count)
    ]


def _trim_top_k(delta: Tensor, density: float) -> Tensor:
    if delta.numel() == 0 or density <= 0.0:
        return torch.zeros_like(delta)
    if density >= 1.0:
        return delta
    flat = delta.abs().reshape(-1)
    k = max(1, min(flat.numel(), int(math.ceil(flat.numel() * density))))
    kth_idx = flat.numel() - k + 1
    threshold = torch.kthvalue(flat, kth_idx).values
    mask = delta.abs() >= threshold
    return torch.where(mask, delta, torch.zeros_like(delta))


def _ties_combine(
    deltas: list[Tensor],
    *,
    density: float,
    vote_sign: str = "sum",
    weights: Sequence[float | None] | None = None,
    densities: Sequence[float | None] | None = None,
    normalize: bool = True,
) -> Tensor:
    n = len(deltas)
    w_list = _resolve_weights(weights, n)
    d_list = _resolve_densities(densities, n, density)

    trimmed = [_trim_top_k(d, di) for d, di in zip(deltas, d_list, strict=True)]
    stacked = torch.stack(trimmed, dim=0)
    w_tensor = torch.tensor(w_list, device=stacked.device, dtype=stacked.dtype)
    view_shape = (n,) + (1,) * (stacked.ndim - 1)
    w_view = w_tensor.reshape(view_shape)
    abs_w_view = w_view.abs()

    weighted = stacked * w_view
    signs = torch.sign(weighted)
    if vote_sign == "count":
        elected = torch.sign((signs * abs_w_view).sum(dim=0))
    else:
        elected = torch.sign(weighted.sum(dim=0))

    agree = (signs == elected) & (elected != 0)
    agree_f = agree.to(dtype=stacked.dtype)
    summed = (weighted * agree_f).sum(dim=0)
    if not normalize:
        return summed

    eff_w_sum = (abs_w_view * agree_f).sum(dim=0)
    return torch.where(
        eff_w_sum > 1e-12,
        summed / eff_w_sum.clamp(min=1e-12),
        torch.zeros_like(summed),
    )


def _weighted_average_deltas(
    masked: list[Tensor],
    weights: list[float],
    *,
    normalize: bool = True,
) -> Tensor:
    n = len(masked)
    stacked = torch.stack(masked, dim=0)
    w_tensor = torch.tensor(weights, device=stacked.device, dtype=stacked.dtype)
    view_shape = (n,) + (1,) * (stacked.ndim - 1)
    weighted_sum = (stacked * w_tensor.reshape(view_shape)).sum(dim=0)
    if not normalize:
        return weighted_sum
    abs_w_sum = float(w_tensor.abs().sum().item())
    if abs_w_sum <= 1e-12:
        return torch.zeros_like(weighted_sum)
    return weighted_sum / abs_w_sum


def _seeded_bernoulli_mask(
    shape: torch.Size,
    probs: Tensor | float,
    device: torch.device,
    seed: int,
) -> Tensor:
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    if isinstance(probs, Tensor):
        p_tensor = probs.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
    else:
        p_tensor = torch.full(shape, float(probs), device=device, dtype=torch.float32).clamp(
            0.0, 1.0
        )
    return torch.bernoulli(p_tensor, generator=gen)


def ties_tensor(
    base: Tensor,
    *models: Tensor,
    alpha: float = 1.0,
    density: float = 0.2,
    vote_sign: str = "sum",
    weights: Sequence[float | None] | None = None,
    densities: Sequence[float | None] | None = None,
    normalize: bool = True,
) -> Tensor:
    """TIES-Merging: per-model trim top-`density_i`, weighted sign election, disjoint merge."""
    basef = to_math_tensor(base)
    if not models or math.isclose(alpha, 0.0, abs_tol=1e-12):
        return basef.clone()

    d_list = _resolve_densities(densities, len(models), density)
    if all(d <= 0.0 for d in d_list):
        return basef.clone()

    deltas = [to_math_tensor(m, device=basef.device) - basef for m in models]
    merged_delta = _ties_combine(
        deltas,
        density=float(density),
        vote_sign=vote_sign,
        weights=weights,
        densities=d_list,
        normalize=normalize,
    )
    return basef + alpha * merged_delta


def dare_linear_tensor(
    base: Tensor,
    *models: Tensor,
    alpha: float = 1.0,
    density: float = 0.5,
    seed: int = 42,
    rescale: bool = True,
    weights: Sequence[float | None] | None = None,
    densities: Sequence[float | None] | None = None,
    normalize: bool = True,
) -> Tensor:
    """DARE-Linear: deterministic per-model Bernoulli drop + rescale + weighted delta merge."""
    basef = to_math_tensor(base)
    if not models or math.isclose(alpha, 0.0, abs_tol=1e-12):
        return basef.clone()

    w_list = _resolve_weights(weights, len(models))
    d_list = [min(max(d, 0.0), 1.0) for d in _resolve_densities(densities, len(models), density)]
    if all(d <= 0.0 for d in d_list):
        return basef.clone()

    masked: list[Tensor] = []
    for idx, (m, di) in enumerate(zip(models, d_list, strict=True)):
        delta = to_math_tensor(m, device=basef.device) - basef
        if di <= 0.0:
            masked.append(torch.zeros_like(delta))
            continue
        if math.isclose(di, 1.0, abs_tol=1e-12):
            masked.append(delta)
            continue
        mask = _seeded_bernoulli_mask(delta.shape, di, basef.device, int(seed) + idx)
        dropped = delta * mask
        if rescale:
            dropped = dropped / di
        masked.append(dropped)

    merged_delta = _weighted_average_deltas(masked, w_list, normalize=normalize)
    return basef + alpha * merged_delta


def dare_ties_tensor(
    base: Tensor,
    *models: Tensor,
    alpha: float = 1.0,
    density: float = 0.5,
    ties_density: float = 0.5,
    seed: int = 42,
    rescale: bool = True,
    rescale_mode: str = "analytical",
    vote_sign: str = "sum",
    weights: Sequence[float | None] | None = None,
    densities: Sequence[float | None] | None = None,
    normalize: bool = True,
) -> Tensor:
    """DARE-TIES: per-model drop + rescale followed by weighted TIES sign election and merge."""
    basef = to_math_tensor(base)
    if not models or math.isclose(alpha, 0.0, abs_tol=1e-12) or ties_density <= 0.0:
        return basef.clone()

    d_list = [min(max(d, 0.0), 1.0) for d in _resolve_densities(densities, len(models), density)]
    if all(d <= 0.0 for d in d_list):
        return basef.clone()

    masked: list[Tensor] = []
    for idx, (m, di) in enumerate(zip(models, d_list, strict=True)):
        delta = to_math_tensor(m, device=basef.device) - basef
        if di <= 0.0:
            masked.append(torch.zeros_like(delta))
            continue
        if math.isclose(di, 1.0, abs_tol=1e-12):
            masked.append(delta)
            continue
        mask = _seeded_bernoulli_mask(delta.shape, di, basef.device, int(seed) + idx)
        dropped = delta * mask
        if rescale:
            if rescale_mode == "l1_norm":
                norm_before = delta.abs().sum()
                norm_after = dropped.abs().sum()
                if float(norm_before.item()) > 1e-12 and float(norm_after.item()) > 1e-12:
                    dropped = dropped * (norm_before / norm_after)
            else:
                dropped = dropped / di
        masked.append(dropped)

    merged_delta = _ties_combine(
        masked,
        density=float(ties_density),
        vote_sign=vote_sign,
        weights=weights,
        normalize=normalize,
    )
    return basef + alpha * merged_delta


def della_tensor(
    base: Tensor,
    *models: Tensor,
    alpha: float = 1.0,
    density: float = 0.5,
    epsilon: float = 0.1,
    seed: int = 42,
    rescale: bool = True,
    weights: Sequence[float | None] | None = None,
    densities: Sequence[float | None] | None = None,
    normalize: bool = True,
) -> Tensor:
    """DELLA: per-model magnitude-ranked adaptive Bernoulli drop + weighted merge in FP32."""
    basef = to_math_tensor(base)
    if not models or math.isclose(alpha, 0.0, abs_tol=1e-12):
        return basef.clone()

    w_list = _resolve_weights(weights, len(models))
    d_list = [min(max(d, 0.0), 1.0) for d in _resolve_densities(densities, len(models), density)]
    if all(d <= 0.0 for d in d_list):
        return basef.clone()

    eps = max(0.0, float(epsilon))
    masked: list[Tensor] = []
    for idx, (m, di) in enumerate(zip(models, d_list, strict=True)):
        delta = to_math_tensor(m, device=basef.device) - basef
        ne = delta.numel()
        if di <= 0.0:
            masked.append(torch.zeros_like(delta))
            continue
        if ne == 0 or (math.isclose(di, 1.0, abs_tol=1e-12) and math.isclose(eps, 0.0)):
            masked.append(delta)
            continue

        flat_abs = delta.abs().reshape(-1)
        order = torch.argsort(flat_abs, stable=True)
        ranks = torch.empty_like(flat_abs)
        denom = float(max(ne - 1, 1))
        ranks[order] = torch.arange(ne, device=basef.device, dtype=torch.float32) / denom
        probs = (di + (ranks - 0.5) * (2.0 * eps)).clamp(0.0, 1.0).reshape(delta.shape)

        mask = _seeded_bernoulli_mask(delta.shape, probs, basef.device, int(seed) + idx)
        dropped = delta * mask
        if rescale:
            dropped = torch.where(
                mask > 0.0,
                dropped / probs.clamp(min=1e-6),
                torch.zeros_like(dropped),
            )
        masked.append(dropped)

    merged_delta = _weighted_average_deltas(masked, w_list, normalize=normalize)
    return basef + alpha * merged_delta


def _breadcrumbs_filter(delta: Tensor, density: float, gamma: float) -> Tensor:
    ne = delta.numel()
    if ne == 0 or density <= 0.0:
        return torch.zeros_like(delta)
    flat_abs = delta.abs().reshape(-1)
    upper_frac = min(max(1.0 - float(gamma), 0.0), 1.0)
    lower_frac = min(max(upper_frac - float(density), 0.0), upper_frac)

    if math.isclose(gamma, 0.0, abs_tol=1e-12) and density >= 1.0:
        return delta

    high_k = max(1, min(ne, int(math.ceil(ne * upper_frac))))
    low_k = max(1, min(ne, int(math.floor(ne * lower_frac)) + 1))

    upper_thresh = torch.kthvalue(flat_abs, high_k).values
    lower_thresh = (
        torch.kthvalue(flat_abs, low_k).values
        if lower_frac > 0.0
        else flat_abs.new_tensor(0.0)
    )

    keep = (delta.abs() >= lower_thresh) & (delta.abs() <= upper_thresh)
    return torch.where(keep, delta, torch.zeros_like(delta))


def breadcrumbs_ties_tensor(
    base: Tensor,
    *models: Tensor,
    alpha: float = 1.0,
    density: float = 0.8,
    gamma: float = 0.01,
    vote_sign: str = "sum",
    weights: Sequence[float | None] | None = None,
    densities: Sequence[float | None] | None = None,
    normalize: bool = True,
) -> Tensor:
    """Model Breadcrumbs + TIES: per-model band filter followed by weighted TIES merge."""
    basef = to_math_tensor(base)
    if not models or math.isclose(alpha, 0.0, abs_tol=1e-12):
        return basef.clone()

    d_list = _resolve_densities(densities, len(models), density)
    if all(d <= 0.0 for d in d_list):
        return basef.clone()

    filtered = [
        _breadcrumbs_filter(
            to_math_tensor(m, device=basef.device) - basef,
            float(di),
            float(gamma),
        )
        for m, di in zip(models, d_list, strict=True)
    ]
    merged_delta = _ties_combine(
        filtered,
        density=1.0,
        vote_sign=vote_sign,
        weights=weights,
        normalize=normalize,
    )
    return basef + alpha * merged_delta


def sce_tensor(
    base: Tensor,
    *models: Tensor,
    alpha: float = 1.0,
    top_k: float = 0.5,
) -> Tensor:
    """Select-Calculate-Erase (SCE): variance selection, L1 weighting, sign erasure in FP32."""
    basef = to_math_tensor(base)
    if not models or math.isclose(alpha, 0.0, abs_tol=1e-12) or top_k <= 0.0:
        return basef.clone()

    deltas = [to_math_tensor(m, device=basef.device) - basef for m in models]
    n = len(deltas)
    if n == 1:
        selected = _trim_top_k(deltas[0], float(top_k))
        return basef + alpha * selected

    stacked = torch.stack(deltas, dim=0)
    if top_k >= 1.0:
        selected = stacked
    else:
        mean_d = stacked.mean(dim=0)
        variance = ((stacked - mean_d) ** 2).sum(dim=0)
        flat_var = variance.reshape(-1)
        k = max(1, min(flat_var.numel(), int(math.ceil(flat_var.numel() * float(top_k)))))
        kth_idx = flat_var.numel() - k + 1
        thresh = torch.kthvalue(flat_var, kth_idx).values
        sel_mask = (variance >= thresh) & (variance > 0.0)
        selected = torch.where(sel_mask.unsqueeze(0), stacked, torch.zeros_like(stacked))

    l1_norms = selected.abs().reshape(n, -1).sum(dim=1)
    l1_sum = l1_norms.sum()
    if float(l1_sum.item()) <= 1e-12:
        weights = torch.full((n,), 1.0 / n, device=basef.device, dtype=torch.float32)
    else:
        weights = l1_norms / l1_sum

    view_shape = (n,) + (1,) * basef.ndim
    w_view = weights.reshape(view_shape)

    weighted_sum = (selected * w_view).sum(dim=0)
    elected_sign = torch.sign(weighted_sum)
    elected_u = elected_sign.unsqueeze(0)
    agree = ((torch.sign(selected) == elected_u) & (elected_u != 0)).to(dtype=torch.float32)
    eff_w = w_view * agree
    eff_w_sum = eff_w.sum(dim=0)
    merged_delta = torch.where(
        eff_w_sum > 0.0,
        (selected * eff_w).sum(dim=0) / eff_w_sum.clamp(min=1e-12),
        torch.zeros_like(basef),
    )
    return basef + alpha * merged_delta


@merge_method(identifier="ms_ties", register=True)
def ms_ties(
    base: Parameter(Tensor, "weight"),
    *models: Parameter(Tensor, "weight"),
    alpha: Parameter(Tensor, "param") = 1.0,
    density: Parameter(float, "param") = 0.2,
    vote_sign: Parameter(str, "param") = "sum",
    normalize: Parameter(bool, "param") = True,
    weights_json: Parameter(str, "param") = "",
    densities_json: Parameter(str, "param") = "",
) -> Return(Tensor, "weight"):
    return ties_tensor(
        base,
        *models,
        alpha=_alpha_scalar(alpha),
        density=float(density),
        vote_sign=str(vote_sign),
        weights=_parse_optional_floats(str(weights_json), len(models)),
        densities=_parse_optional_floats(str(densities_json), len(models)),
        normalize=bool(normalize),
    )


@merge_method(identifier="ms_dare_linear", register=True)
def ms_dare_linear(
    base: Parameter(Tensor, "weight"),
    *models: Parameter(Tensor, "weight"),
    alpha: Parameter(Tensor, "param") = 1.0,
    density: Parameter(float, "param") = 0.5,
    seed: Parameter(int, "param") = 42,
    rescale: Parameter(bool, "param") = True,
    normalize: Parameter(bool, "param") = True,
    weights_json: Parameter(str, "param") = "",
    densities_json: Parameter(str, "param") = "",
) -> Return(Tensor, "weight"):
    return dare_linear_tensor(
        base,
        *models,
        alpha=_alpha_scalar(alpha),
        density=float(density),
        seed=int(seed),
        rescale=bool(rescale),
        weights=_parse_optional_floats(str(weights_json), len(models)),
        densities=_parse_optional_floats(str(densities_json), len(models)),
        normalize=bool(normalize),
    )


@merge_method(identifier="ms_dare_ties", register=True)
def ms_dare_ties(
    base: Parameter(Tensor, "weight"),
    *models: Parameter(Tensor, "weight"),
    alpha: Parameter(Tensor, "param") = 1.0,
    density: Parameter(float, "param") = 0.5,
    ties_density: Parameter(float, "param") = 0.5,
    seed: Parameter(int, "param") = 42,
    rescale: Parameter(bool, "param") = True,
    rescale_mode: Parameter(str, "param") = "analytical",
    vote_sign: Parameter(str, "param") = "sum",
    normalize: Parameter(bool, "param") = True,
    weights_json: Parameter(str, "param") = "",
    densities_json: Parameter(str, "param") = "",
) -> Return(Tensor, "weight"):
    return dare_ties_tensor(
        base,
        *models,
        alpha=_alpha_scalar(alpha),
        density=float(density),
        ties_density=float(ties_density),
        seed=int(seed),
        rescale=bool(rescale),
        rescale_mode=str(rescale_mode),
        vote_sign=str(vote_sign),
        weights=_parse_optional_floats(str(weights_json), len(models)),
        densities=_parse_optional_floats(str(densities_json), len(models)),
        normalize=bool(normalize),
    )


@merge_method(identifier="ms_della", register=True)
def ms_della(
    base: Parameter(Tensor, "weight"),
    *models: Parameter(Tensor, "weight"),
    alpha: Parameter(Tensor, "param") = 1.0,
    density: Parameter(float, "param") = 0.5,
    epsilon: Parameter(float, "param") = 0.1,
    seed: Parameter(int, "param") = 42,
    rescale: Parameter(bool, "param") = True,
    normalize: Parameter(bool, "param") = True,
    weights_json: Parameter(str, "param") = "",
    densities_json: Parameter(str, "param") = "",
) -> Return(Tensor, "weight"):
    return della_tensor(
        base,
        *models,
        alpha=_alpha_scalar(alpha),
        density=float(density),
        epsilon=float(epsilon),
        seed=int(seed),
        rescale=bool(rescale),
        weights=_parse_optional_floats(str(weights_json), len(models)),
        densities=_parse_optional_floats(str(densities_json), len(models)),
        normalize=bool(normalize),
    )


@merge_method(identifier="ms_breadcrumbs_ties", register=True)
def ms_breadcrumbs_ties(
    base: Parameter(Tensor, "weight"),
    *models: Parameter(Tensor, "weight"),
    alpha: Parameter(Tensor, "param") = 1.0,
    density: Parameter(float, "param") = 0.8,
    gamma: Parameter(float, "param") = 0.01,
    vote_sign: Parameter(str, "param") = "sum",
    normalize: Parameter(bool, "param") = True,
    weights_json: Parameter(str, "param") = "",
    densities_json: Parameter(str, "param") = "",
) -> Return(Tensor, "weight"):
    return breadcrumbs_ties_tensor(
        base,
        *models,
        alpha=_alpha_scalar(alpha),
        density=float(density),
        gamma=float(gamma),
        vote_sign=str(vote_sign),
        weights=_parse_optional_floats(str(weights_json), len(models)),
        densities=_parse_optional_floats(str(densities_json), len(models)),
        normalize=bool(normalize),
    )


@merge_method(identifier="ms_sce", register=True)
def ms_sce(
    base: Parameter(Tensor, "weight"),
    *models: Parameter(Tensor, "weight"),
    alpha: Parameter(Tensor, "param") = 1.0,
    top_k: Parameter(float, "param") = 0.5,
) -> Return(Tensor, "weight"):
    return sce_tensor(base, *models, alpha=_alpha_scalar(alpha), top_k=float(top_k))
