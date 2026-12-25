"""Key-by-key streaming pre-merge diagnostics via `safe_open` (zero full loads)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors import safe_open

from app.engine.prefix_remap import build_prefix_alignment
from app.registry import get_profile
from app.schemas.diagnostics import BlockMetric, ComponentMetric, DiagnosticsReport

_ZERO_EPS = 1e-12


@dataclass
class _Accumulator:
    key_count: int = 0
    active_cosines: list[float] = field(default_factory=list)
    norm_ratios: list[float] = field(default_factory=list)
    norm_drifts: list[float] = field(default_factory=list)
    sign_conflict_count: int = 0
    sign_eligible_count: int = 0
    zero_delta_count: int = 0
    total_elements: int = 0

    def add(
        self,
        *,
        is_active: bool,
        cosine: float,
        norm_ratio: float,
        norm_drift: float,
        sign_conflicts: int,
        sign_eligible: int,
        zero_elements: int,
        num_elements: int,
    ) -> None:
        self.key_count += 1
        if is_active:
            self.active_cosines.append(cosine)
            self.norm_ratios.append(norm_ratio)
            self.norm_drifts.append(norm_drift)
        self.sign_conflict_count += sign_conflicts
        self.sign_eligible_count += sign_eligible
        self.zero_delta_count += zero_elements
        self.total_elements += num_elements

    @property
    def cosine_mean(self) -> float:
        return sum(self.active_cosines) / len(self.active_cosines) if self.active_cosines else 0.0

    @property
    def cosine_min(self) -> float:
        return min(self.active_cosines) if self.active_cosines else 0.0

    @property
    def norm_ratio_mean(self) -> float:
        return sum(self.norm_ratios) / len(self.norm_ratios) if self.norm_ratios else 1.0

    @property
    def norm_drift_mean(self) -> float:
        return sum(self.norm_drifts) / len(self.norm_drifts) if self.norm_drifts else 0.0

    @property
    def sign_conflict_ratio(self) -> float:
        return (
            self.sign_conflict_count / self.sign_eligible_count
            if self.sign_eligible_count > 0
            else 0.0
        )

    @property
    def zero_delta_ratio(self) -> float:
        return self.zero_delta_count / self.total_elements if self.total_elements > 0 else 0.0


def analyze_models(
    base_path: str | Path,
    model_a_path: str | Path,
    model_b_path: str | Path,
    architecture_id: str,
) -> DiagnosticsReport:
    """Stream tensors key-by-key in FP32 to compute cosine, norm drift, and sign conflicts."""
    profile = get_profile(architecture_id)

    comp_patterns = [(c, re.compile(c.pattern)) for c in profile.components]
    block_patterns = [(b, re.compile(b.pattern)) for b in profile.blocks]

    comp_accs: dict[str, _Accumulator] = {c.id: _Accumulator() for c in profile.components}
    block_accs: dict[str, _Accumulator] = {b.id: _Accumulator() for b in profile.blocks}
    overall = _Accumulator()

    with (
        safe_open(str(base_path), framework="pt", device="cpu") as f_base,
        safe_open(str(model_a_path), framework="pt", device="cpu") as f_a,
        safe_open(str(model_b_path), framework="pt", device="cpu") as f_b,
    ):
        keys_base = set(f_base.keys())
        keys_a = set(f_a.keys())
        keys_b = set(f_b.keys())

        align_a = build_prefix_alignment(keys_base, keys_a)
        align_b = build_prefix_alignment(keys_base, keys_b)
        map_a = align_a.canonical_to_source
        map_b = align_b.canonical_to_source

        mapped_a_keys = set(map_a.keys()) | (keys_a - set(map_a.values()))
        mapped_b_keys = set(map_b.keys()) | (keys_b - set(map_b.values()))
        all_keys = keys_base | mapped_a_keys | mapped_b_keys
        common_keys = sorted(keys_base & set(map_a.keys()) & set(map_b.keys()))
        unmatched_keys = sorted(all_keys - set(common_keys))

        for key in common_keys:
            base_t = f_base.get_tensor(key).to(torch.float32)
            a_t = f_a.get_tensor(map_a[key]).to(torch.float32)
            b_t = f_b.get_tensor(map_b[key]).to(torch.float32)

            if base_t.shape != a_t.shape or base_t.shape != b_t.shape:
                unmatched_keys.append(key)
                del base_t, a_t, b_t
                continue

            da = a_t - base_t
            db = b_t - base_t

            norm_a = float(torch.linalg.vector_norm(da).item())
            norm_b = float(torch.linalg.vector_norm(db).item())

            is_active = norm_a > _ZERO_EPS and norm_b > _ZERO_EPS
            if is_active:
                dot = float(torch.sum(da * db).item())
                cosine = max(-1.0, min(1.0, dot / (norm_a * norm_b)))
                norm_ratio = norm_b / norm_a
                norm_drift = abs(norm_b - norm_a) / norm_a
            else:
                cosine = 0.0
                norm_ratio = 1.0
                norm_drift = 0.0

            abs_da = da.abs()
            abs_db = db.abs()
            both_nonzero = (abs_da > _ZERO_EPS) & (abs_db > _ZERO_EPS)
            sign_eligible = int(both_nonzero.sum().item())
            sign_conflicts = int(((da * db < 0) & both_nonzero).sum().item())

            zero_elements = int(((abs_da <= _ZERO_EPS) & (abs_db <= _ZERO_EPS)).sum().item())
            num_elements = int(da.numel())

            kwargs = {
                "is_active": is_active,
                "cosine": cosine,
                "norm_ratio": norm_ratio,
                "norm_drift": norm_drift,
                "sign_conflicts": sign_conflicts,
                "sign_eligible": sign_eligible,
                "zero_elements": zero_elements,
                "num_elements": num_elements,
            }
            overall.add(**kwargs)

            for comp, rx in comp_patterns:
                if rx.search(key):
                    comp_accs[comp.id].add(**kwargs)
                    break

            for block, rx in block_patterns:
                if rx.search(key):
                    block_accs[block.id].add(**kwargs)
                    break

            del base_t, a_t, b_t, da, db, abs_da, abs_db, both_nonzero

    block_metrics = [
        BlockMetric(
            block_id=block.id,
            label=block.label,
            group=block.group,
            key_count=block_accs[block.id].key_count,
            cosine_mean=block_accs[block.id].cosine_mean,
            cosine_min=block_accs[block.id].cosine_min,
            norm_ratio_mean=block_accs[block.id].norm_ratio_mean,
            norm_drift_mean=block_accs[block.id].norm_drift_mean,
            sign_conflict_ratio=block_accs[block.id].sign_conflict_ratio,
            zero_delta_ratio=block_accs[block.id].zero_delta_ratio,
        )
        for block in profile.blocks
        if block_accs[block.id].key_count > 0
    ]

    component_metrics = [
        ComponentMetric(
            component_id=comp.id,
            label=comp.label,
            key_count=comp_accs[comp.id].key_count,
            cosine_mean=comp_accs[comp.id].cosine_mean,
            cosine_min=comp_accs[comp.id].cosine_min,
            norm_ratio_mean=comp_accs[comp.id].norm_ratio_mean,
            norm_drift_mean=comp_accs[comp.id].norm_drift_mean,
            sign_conflict_ratio=comp_accs[comp.id].sign_conflict_ratio,
            zero_delta_ratio=comp_accs[comp.id].zero_delta_ratio,
        )
        for comp in profile.components
        if comp_accs[comp.id].key_count > 0
    ]

    return DiagnosticsReport(
        architecture_id=architecture_id,
        total_keys_analyzed=overall.key_count,
        block_metrics=block_metrics,
        component_metrics=component_metrics,
        unmatched_keys=sorted(set(unmatched_keys)),
        overall_cosine_mean=overall.cosine_mean,
        overall_sign_conflict_ratio=overall.sign_conflict_ratio,
        overall_zero_delta_ratio=overall.zero_delta_ratio,
    )
