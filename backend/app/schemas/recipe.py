"""Merge recipe AST schemas shared by backend engine, API, and frontend store."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field

DepthMappingStrategy = Literal["exact", "interpolate"]
DitTransformerMode = Literal["merge", "omit"]
OutputPrefixMode = Literal["auto", "comfyui", "raw"]
DareRescaleMode = Literal["analytical", "l1_norm"]


class ModelNode(BaseModel):
    """Checkpoint input node referencing a file path with optional per-model weight/density."""

    id: str
    type: Literal["model"] = "model"
    path: str
    weight: float = 1.0
    density: float | None = None
    label: str | None = None


class LoraNode(BaseModel):
    """Adapter (LoRA/LoHa/LoKr/DoRA) input node with folding strength and routing options."""

    id: str
    type: Literal["lora"] = "lora"
    path: str
    weight: float = 1.0
    label: str | None = None
    depth_strategy: DepthMappingStrategy = "exact"
    target_components: list[str] | None = None


class RegexOverride(BaseModel):
    """Explicit regex-to-alpha weight override applied above block/component schedules."""

    pattern: str
    alpha: float


class WeightSchedule(BaseModel):
    """Hierarchical merge alpha schedule."""

    default_alpha: float = 0.5
    component_weights: dict[str, float] = Field(default_factory=dict)
    block_weights: dict[str, float] = Field(default_factory=dict)
    regex_overrides: list[RegexOverride] = Field(default_factory=list)


class MergeNode(BaseModel):
    """Merge operation node referencing upstream node IDs."""

    id: str
    type: Literal["merge"] = "merge"
    method: str
    inputs: list[str]
    params: dict[str, float | int | str | bool] = Field(default_factory=dict)
    input_weights: dict[str, float] = Field(default_factory=dict)
    input_densities: dict[str, float] = Field(default_factory=dict)
    schedule: WeightSchedule = Field(default_factory=WeightSchedule)


RecipeNode = Annotated[ModelNode | LoraNode | MergeNode, Field(discriminator="type")]


class SafetyConfig(BaseModel):
    """Explicit safety override flags (all default to safe False)."""

    override_protected_keys: bool = False
    allow_rescaled_fp16: bool = False
    allow_dequantize_inputs: bool = False
    allow_qkv_converter: bool = False
    heal_nonfinite: bool = False
    preserve_base_llm_adapter: bool = True


class ComputeConfig(BaseModel):
    """Execution device and threading preferences."""

    device: Literal["auto", "cuda", "cpu"] = "auto"
    threads: int | None = None


class OutputMetadata(BaseModel):
    """Optional ModelSpec metadata fields embedded into the output safetensors header."""

    title: str | None = None
    author: str | None = None
    version: str | None = None
    license: str | None = None
    description: str | None = None


class OutputConfig(BaseModel):
    """Output checkpoint file, precision, VAE replacement, and metadata configuration."""

    filename: str = "merged.safetensors"
    dtype: Literal["bf16", "fp16", "fp32", "fp8_e4m3fn", "fp8_e5m2"] = "bf16"
    embed_recipe_metadata: bool = True
    replacement_vae_path: str | None = None
    allow_vae_cosine_override: bool = False
    strip_ema: bool = True
    dit_transformer_mode: DitTransformerMode = "merge"
    output_prefix_mode: OutputPrefixMode = "auto"
    metadata: OutputMetadata = Field(default_factory=OutputMetadata)


class UILayout(BaseModel):
    """Persisted node coordinates for the DAG editor canvas."""

    positions: dict[str, dict[str, float]] = Field(default_factory=dict)


class RecipeDocument(BaseModel):
    """Canonical recipe AST serialized across API, `.mecha`, and metadata."""

    architecture_id: str
    nodes: list[RecipeNode]
    output_node_id: str
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    compute: ComputeConfig = Field(default_factory=ComputeConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    ui_layout: UILayout = Field(default_factory=UILayout)
