"""Architecture profile, model inspection, and compatibility schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

CompatibilityStatus = Literal["ok", "warning", "blocked"]
PredictionType = Literal["epsilon", "v_prediction", "flow_matching", "unknown"]
ModelKind = Literal[
    "checkpoint",
    "adapter",
    "vae",
    "text_encoder",
    "upscaler",
    "controlnet",
    "unknown",
]


class ShapeInvariant(BaseModel):
    """Required tensor shape signature matching a key regex."""

    model_config = ConfigDict(extra="forbid")

    key_pattern: str
    expected_dims: list[int]


class Fingerprint(BaseModel):
    """Header-only key and shape fingerprint for an architecture profile."""

    model_config = ConfigDict(extra="forbid")

    required_key_patterns: list[str]
    forbidden_key_patterns: list[str] = Field(default_factory=list)
    shape_invariants: list[ShapeInvariant] = Field(default_factory=list)


class ComponentDef(BaseModel):
    """Logical architecture component (e.g., UNet, CLIP-L, VAE, LLM Adapter)."""

    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    pattern: str
    default_alpha: float = 0.5


class BlockGroup(BaseModel):
    """Individual mergeable block entry for the block equalizer."""

    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    pattern: str
    group: str


class ProtectedKeyRule(BaseModel):
    """Key protection rule overriding block/component schedules by default."""

    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    pattern: str
    policy: Literal["pass_through", "warn"] = "pass_through"
    reason: str = ""


class VariantDetector(BaseModel):
    """Header signal detector for quantization, rescaled FP16, or QKV layout."""

    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    key_patterns: list[str] = Field(default_factory=list)
    metadata_keys: list[str] = Field(default_factory=list)
    required_dtypes: list[str] = Field(default_factory=list)
    severity: Literal["info", "warning", "block"] = "info"
    reason: str = ""


class ArchProfile(BaseModel):
    """Strict 1:1 schema matching `backend/app/registry/profiles/*.yaml`."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    family: str
    expected_block_count: int
    default_output_dtype: str
    fingerprint: Fingerprint
    components: list[ComponentDef]
    blocks: list[BlockGroup]
    protected_keys: list[ProtectedKeyRule]
    variant_detectors: list[VariantDetector] = Field(default_factory=list)


class ModelInspectionResult(BaseModel):
    """Result of header-only model/adapter inspection (zero payload reads)."""

    path: str
    filename: str
    file_format: Literal["safetensors", "gguf", "pickle", "unknown"] = "unknown"
    model_kind: ModelKind = "unknown"
    adapter_format: Literal["lora", "loha", "lokr", "dora"] | None = None
    architecture_id: str | None = None
    family: str | None = None
    is_valid: bool = True
    error: str | None = None
    size_bytes: int = 0
    mtime_ns: int = 0
    header_bytes_read: int = 0
    key_count: int = 0
    block_count: int = 0
    param_count: int = 0
    components: list[str] = Field(default_factory=list)
    dtypes: dict[str, int] = Field(default_factory=dict)
    variants: list[str] = Field(default_factory=list)
    prediction_type: PredictionType = "unknown"
    lineage_indicators: list[str] = Field(default_factory=list)
    metadata_keys: list[str] = Field(default_factory=list)
    sharded: bool = False
    shard_paths: list[str] = Field(default_factory=list)
    sample_shapes: dict[str, list[int]] = Field(default_factory=dict)


class CompatibilityIssue(BaseModel):
    """Structured error or warning returned by the safety validator."""

    code: str
    message: str
    node_id: str | None = None


class CompatibilityReport(BaseModel):
    """Aggregate compatibility check result for a recipe document."""

    status: CompatibilityStatus
    architecture_id: str | None = None
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    issues: list[CompatibilityIssue] = Field(default_factory=list)
