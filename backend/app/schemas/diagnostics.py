"""Pre-merge diagnostics and dry-run plan schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.architecture import CompatibilityReport


class BlockMetric(BaseModel):
    """Aggregated delta statistics for a single architecture block."""

    block_id: str
    label: str
    group: str
    key_count: int = 0
    cosine_mean: float = 0.0
    cosine_min: float = 0.0
    norm_ratio_mean: float = 1.0
    norm_drift_mean: float = 0.0
    sign_conflict_ratio: float = 0.0
    zero_delta_ratio: float = 0.0


class ComponentMetric(BaseModel):
    """Aggregated delta statistics for a logical model component."""

    component_id: str
    label: str
    key_count: int = 0
    cosine_mean: float = 0.0
    cosine_min: float = 0.0
    norm_ratio_mean: float = 1.0
    norm_drift_mean: float = 0.0
    sign_conflict_ratio: float = 0.0
    zero_delta_ratio: float = 0.0


class KeyPlanEntry(BaseModel):
    """Resolved schedule decision for a single tensor key."""

    key: str
    component_id: str | None = None
    block_id: str | None = None
    alpha: float
    source: Literal[
        "protected",
        "regex_override",
        "block",
        "component",
        "default",
    ]
    protected_rule_id: str | None = None
    policy: Literal["merge", "pass_through", "warn"] = "merge"


class DryRunReport(BaseModel):
    """Full validation, resolved key schedule matrix, and resource estimate."""

    compatibility: CompatibilityReport
    total_keys: int = 0
    matched_keys: int = 0
    unmatched_keys: list[str] = Field(default_factory=list)
    protected_keys_count: int = 0
    estimated_peak_ram_bytes: int = 0
    estimated_peak_vram_bytes: int = 0
    estimated_output_bytes: int = 0
    output_disk_free_bytes: int = 0
    temp_disk_free_bytes: int = 0
    has_sufficient_disk: bool = True
    key_plan: list[KeyPlanEntry] = Field(default_factory=list)


class DiagnosticsReport(BaseModel):
    """Streaming key-by-key pre-merge mathematical diagnostics summary."""

    architecture_id: str
    total_keys_analyzed: int = 0
    block_metrics: list[BlockMetric] = Field(default_factory=list)
    component_metrics: list[ComponentMetric] = Field(default_factory=list)
    unmatched_keys: list[str] = Field(default_factory=list)
    overall_cosine_mean: float = 0.0
    overall_sign_conflict_ratio: float = 0.0
    overall_zero_delta_ratio: float = 0.0
