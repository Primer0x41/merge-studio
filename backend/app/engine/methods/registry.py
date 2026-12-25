"""Catalog and lookup registry for all Tier-1 and Tier-2 MergeStudio merge methods."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.engine.methods import tier1_adapters, tier1_core, tier1_sparse, tier2_spectral

MethodCategory = Literal[
    "Interpolation",
    "Arithmetic",
    "Sparse / Task Vector",
    "Spectral / Frequency",
    "Adapter",
]
ComplexityBadge = Literal["Fast", "Balanced", "Heavy"]


class MethodParamSpec(BaseModel):
    """UI- and validator-consumable hyperparameter definition."""

    name: str
    label: str
    type: Literal["float", "int", "bool", "choice"]
    default: float | int | bool | str
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: list[str] | None = None
    description: str = ""


class MethodSpec(BaseModel):
    """Metadata descriptor for a registered merge method."""

    id: str
    name: str
    category: MethodCategory
    description: str
    complexity: ComplexityBadge = "Fast"
    min_inputs: int = 2
    max_inputs: int | None = 2
    supports_schedule: bool = True
    supports_per_model_weights: bool = False
    supports_per_model_density: bool = False
    input_roles: list[str] = Field(default_factory=list)
    params: list[MethodParamSpec] = Field(default_factory=list)


METHOD_REGISTRY: dict[str, MethodSpec] = {
    "weighted_sum": MethodSpec(
        id="weighted_sum",
        name="Weighted Sum",
        category="Interpolation",
        description="Linearly interpolates weights between Model A and Model B: (1-a)*A + a*B.",
        complexity="Fast",
        min_inputs=2,
        max_inputs=2,
        input_roles=["a", "b"],
        params=[],
    ),
    "slerp": MethodSpec(
        id="slerp",
        name="SLERP",
        category="Interpolation",
        description=(
            "Spherical linear interpolation preserving vector magnitude with linear fallback."
        ),
        complexity="Fast",
        min_inputs=2,
        max_inputs=2,
        input_roles=["a", "b"],
        params=[
            MethodParamSpec(
                name="dot_threshold",
                label="Dot Threshold",
                type="float",
                default=0.9995,
                min=0.9,
                max=0.99999,
                step=0.0001,
                description="Switch to linear lerp when |cos(theta)| exceeds this threshold.",
            ),
        ],
    ),
    "nuslerp": MethodSpec(
        id="nuslerp",
        name="NuSLERP",
        category="Interpolation",
        description=(
            "Normalized spherical interpolation (optional Base model for task-vector SLERP)."
        ),
        complexity="Fast",
        min_inputs=2,
        max_inputs=3,
        input_roles=["a", "b", "base"],
        params=[
            MethodParamSpec(
                name="dot_threshold",
                label="Dot Threshold",
                type="float",
                default=0.9995,
                min=0.9,
                max=0.99999,
                step=0.0001,
                description="Switch to linear lerp when |cos(theta)| exceeds this threshold.",
            ),
        ],
    ),
    "add_difference": MethodSpec(
        id="add_difference",
        name="Add Difference",
        category="Arithmetic",
        description="Transfers task difference from Base->B onto A: A + alpha * (B - Base).",
        complexity="Fast",
        min_inputs=3,
        max_inputs=3,
        input_roles=["a", "b", "base"],
        params=[],
    ),
    "task_arithmetic": MethodSpec(
        id="task_arithmetic",
        name="Task Arithmetic",
        category="Arithmetic",
        description="Adds weighted task vectors onto Base: Base + alpha * sum(w_i * (M_i - Base)).",
        complexity="Fast",
        min_inputs=2,
        max_inputs=None,
        supports_per_model_weights=True,
        input_roles=["base", "models"],
        params=[
            MethodParamSpec(
                name="normalize",
                label="Normalize Mean",
                type="bool",
                default=False,
                description="Divide the summed weighted task vectors by total weight.",
            ),
        ],
    ),
    "model_stock": MethodSpec(
        id="model_stock",
        name="Model Stock",
        category="Arithmetic",
        description="Scales averaged fine-tune deltas by geometric cosine agreement across models.",
        complexity="Balanced",
        min_inputs=2,
        max_inputs=None,
        supports_per_model_weights=True,
        input_roles=["base", "models"],
        params=[
            MethodParamSpec(
                name="cos_eps",
                label="Cosine Epsilon",
                type="float",
                default=1e-6,
                min=1e-8,
                max=1e-2,
                step=1e-6,
                description="Numerical floor for cosine similarity denominator.",
            ),
        ],
    ),
    "clamp": MethodSpec(
        id="clamp",
        name="Clamp",
        category="Arithmetic",
        description="Clamps target Model A elementwise between reference models Base and B.",
        complexity="Fast",
        min_inputs=3,
        max_inputs=3,
        input_roles=["a", "base", "b"],
        params=[
            MethodParamSpec(
                name="stiffness",
                label="Stiffness",
                type="float",
                default=0.0,
                min=0.0,
                max=1.0,
                step=0.05,
                description="Tighten clamp bounds toward the reference midpoint.",
            ),
        ],
    ),
    "ties": MethodSpec(
        id="ties",
        name="TIES-Merging",
        category="Sparse / Task Vector",
        description=(
            "Per-model top-density delta trim, weighted sign election, and disjoint merge."
        ),
        complexity="Balanced",
        min_inputs=2,
        max_inputs=None,
        supports_per_model_weights=True,
        supports_per_model_density=True,
        input_roles=["base", "models"],
        params=[
            MethodParamSpec(
                name="density",
                label="Default Density",
                type="float",
                default=0.2,
                min=0.0,
                max=1.0,
                step=0.05,
                description="Default fraction of largest-magnitude deltas kept per model.",
            ),
            MethodParamSpec(
                name="vote_sign",
                label="Sign Election",
                type="choice",
                default="sum",
                choices=["sum", "count"],
                description="Elect sign by weighted magnitude sum or weighted vote count.",
            ),
            MethodParamSpec(
                name="normalize",
                label="Normalize",
                type="bool",
                default=True,
                description="Divide agreeing weighted deltas by agreeing weight sum.",
            ),
        ],
    ),
    "dare_linear": MethodSpec(
        id="dare_linear",
        name="DARE-Linear",
        category="Sparse / Task Vector",
        description="Per-model seeded Bernoulli drop, rescale, and weighted delta average.",
        complexity="Balanced",
        min_inputs=2,
        max_inputs=None,
        supports_per_model_weights=True,
        supports_per_model_density=True,
        input_roles=["base", "models"],
        params=[
            MethodParamSpec(
                name="density",
                label="Default Keep Density",
                type="float",
                default=0.5,
                min=0.0,
                max=1.0,
                step=0.05,
                description="Default probability of retaining each delta element per model.",
            ),
            MethodParamSpec(
                name="seed",
                label="RNG Seed",
                type="int",
                default=42,
                min=0,
                max=2147483647,
                step=1,
                description="Deterministic generator seed.",
            ),
            MethodParamSpec(
                name="rescale",
                label="Rescale",
                type="bool",
                default=True,
                description="Divide surviving deltas by keep density.",
            ),
            MethodParamSpec(
                name="normalize",
                label="Normalize",
                type="bool",
                default=True,
                description="Divide weighted sum by total model weight.",
            ),
        ],
    ),
    "dare_ties": MethodSpec(
        id="dare_ties",
        name="DARE-TIES",
        category="Sparse / Task Vector",
        description=(
            "Per-model DARE drop/rescale followed by weighted TIES sign election and merge."
        ),
        complexity="Balanced",
        min_inputs=2,
        max_inputs=None,
        supports_per_model_weights=True,
        supports_per_model_density=True,
        input_roles=["base", "models"],
        params=[
            MethodParamSpec(
                name="density",
                label="Default Keep Density",
                type="float",
                default=0.5,
                min=0.0,
                max=1.0,
                step=0.05,
                description="Default DARE keep probability per model.",
            ),
            MethodParamSpec(
                name="ties_density",
                label="TIES Trim Density",
                type="float",
                default=0.5,
                min=0.0,
                max=1.0,
                step=0.05,
                description="Fraction retained during the TIES trim step.",
            ),
            MethodParamSpec(
                name="seed",
                label="RNG Seed",
                type="int",
                default=42,
                min=0,
                max=2147483647,
                step=1,
                description="Deterministic generator seed.",
            ),
            MethodParamSpec(
                name="rescale",
                label="Rescale",
                type="bool",
                default=True,
                description="Rescale surviving deltas after DARE dropout.",
            ),
            MethodParamSpec(
                name="rescale_mode",
                label="Rescale Mode",
                type="choice",
                default="analytical",
                choices=["analytical", "l1_norm"],
                description="Analytical (1/density) or L1-norm preservation (mergekit style).",
            ),
            MethodParamSpec(
                name="vote_sign",
                label="Sign Election",
                type="choice",
                default="sum",
                choices=["sum", "count"],
                description="Elect sign by weighted magnitude sum or weighted vote count.",
            ),
            MethodParamSpec(
                name="normalize",
                label="Normalize",
                type="bool",
                default=True,
                description="Divide agreeing weighted deltas by agreeing weight sum.",
            ),
        ],
    ),
    "della": MethodSpec(
        id="della",
        name="DELLA",
        category="Sparse / Task Vector",
        description="Per-model magnitude-ranked adaptive dropout with weighted merge.",
        complexity="Heavy",
        min_inputs=2,
        max_inputs=None,
        supports_per_model_weights=True,
        supports_per_model_density=True,
        input_roles=["base", "models"],
        params=[
            MethodParamSpec(
                name="density",
                label="Default Mean Density",
                type="float",
                default=0.5,
                min=0.0,
                max=1.0,
                step=0.05,
                description="Default baseline keep probability per model before rank offset.",
            ),
            MethodParamSpec(
                name="epsilon",
                label="Rank Spread",
                type="float",
                default=0.1,
                min=0.0,
                max=0.5,
                step=0.02,
                description="Half-width of magnitude-rank probability tilt.",
            ),
            MethodParamSpec(
                name="seed",
                label="RNG Seed",
                type="int",
                default=42,
                min=0,
                max=2147483647,
                step=1,
                description="Deterministic generator seed.",
            ),
            MethodParamSpec(
                name="rescale",
                label="Rescale",
                type="bool",
                default=True,
                description="Divide surviving deltas by per-element keep probability.",
            ),
            MethodParamSpec(
                name="normalize",
                label="Normalize",
                type="bool",
                default=True,
                description="Divide weighted sum by total model weight.",
            ),
        ],
    ),
    "breadcrumbs_ties": MethodSpec(
        id="breadcrumbs_ties",
        name="Breadcrumbs + TIES",
        category="Sparse / Task Vector",
        description=(
            "Per-model noise tail & outlier spike pruning followed by weighted TIES merge."
        ),
        complexity="Balanced",
        min_inputs=2,
        max_inputs=None,
        supports_per_model_weights=True,
        supports_per_model_density=True,
        input_roles=["base", "models"],
        params=[
            MethodParamSpec(
                name="density",
                label="Default Band Density",
                type="float",
                default=0.8,
                min=0.0,
                max=1.0,
                step=0.05,
                description="Default fraction of delta magnitudes kept below outlier cutoff.",
            ),
            MethodParamSpec(
                name="gamma",
                label="Outlier Cutoff",
                type="float",
                default=0.01,
                min=0.0,
                max=0.5,
                step=0.01,
                description="Top fraction of extreme outlier magnitudes zeroed out.",
            ),
            MethodParamSpec(
                name="vote_sign",
                label="Sign Election",
                type="choice",
                default="sum",
                choices=["sum", "count"],
                description="Elect sign by weighted magnitude sum or weighted vote count.",
            ),
            MethodParamSpec(
                name="normalize",
                label="Normalize",
                type="bool",
                default=True,
                description="Divide agreeing weighted deltas by agreeing weight sum.",
            ),
        ],
    ),
    "sce": MethodSpec(
        id="sce",
        name="SCE",
        category="Sparse / Task Vector",
        description=(
            "Select-Calculate-Erase: variance selection, L1 model weights, and sign erasure."
        ),
        complexity="Balanced",
        min_inputs=2,
        max_inputs=None,
        input_roles=["base", "models"],
        params=[
            MethodParamSpec(
                name="top_k",
                label="Top-K Fraction",
                type="float",
                default=0.5,
                min=0.0,
                max=1.0,
                step=0.05,
                description="Fraction of highest-variance delta positions selected.",
            ),
        ],
    ),
    "lora_merge": MethodSpec(
        id="lora_merge",
        name="LoRA / Adapter Fold",
        category="Adapter",
        description=(
            "Streams and folds one or more LoRA, LoHa, LoKr, or DoRA adapters into a base model."
        ),
        complexity="Fast",
        min_inputs=2,
        max_inputs=None,
        input_roles=["a", "adapters"],
        params=[],
    ),
    "extract_lora": MethodSpec(
        id="extract_lora",
        name="Extract LoRA (SVD)",
        category="Adapter",
        description=(
            "Truncated SVD low-rank extraction of (B - A) applied back onto A with rank control."
        ),
        complexity="Heavy",
        min_inputs=2,
        max_inputs=2,
        input_roles=["a", "b"],
        params=[
            MethodParamSpec(
                name="rank",
                label="Rank",
                type="int",
                default=16,
                min=1,
                max=256,
                step=1,
                description="Maximum SVD rank retained in the extracted delta.",
            ),
            MethodParamSpec(
                name="skip_1d",
                label="Skip 1D Tensors",
                type="bool",
                default=False,
                description="Leave 1D bias/norm tensors unchanged at base values.",
            ),
        ],
    ),
    "crossover": MethodSpec(
        id="crossover",
        name="Frequency Crossover",
        category="Spectral / Frequency",
        description=(
            "Combines low frequencies from Model A and high frequencies from Model B via DCT/FFT."
        ),
        complexity="Balanced",
        min_inputs=2,
        max_inputs=2,
        input_roles=["a", "b"],
        params=[
            MethodParamSpec(
                name="cutoff",
                label="Cutoff Frequency",
                type="float",
                default=0.5,
                min=0.0,
                max=1.0,
                step=0.05,
                description="Normalized radius splitting A's low band (<=) from B's high band (>).",
            ),
            MethodParamSpec(
                name="mode",
                label="Transform",
                type="choice",
                default="dct",
                choices=["dct", "fft"],
                description="Spectral transform basis (orthonormal DCT-II or centered FFT).",
            ),
            MethodParamSpec(
                name="tilt",
                label="Transition Width",
                type="float",
                default=0.0,
                min=0.0,
                max=1.0,
                step=0.05,
                description="Width of cosine roll-off band around the cutoff frequency.",
            ),
        ],
    ),
    "balance_attention": MethodSpec(
        id="balance_attention",
        name="Balance Attention",
        category="Spectral / Frequency",
        description=(
            "Jointly aligns Model B's Q/K/V/O attention heads onto Model A via Hungarian matching."
        ),
        complexity="Heavy",
        min_inputs=2,
        max_inputs=2,
        input_roles=["a", "b"],
        params=[
            MethodParamSpec(
                name="num_heads",
                label="Attention Heads",
                type="int",
                default=4,
                min=1,
                max=128,
                step=1,
                description="Number of attention heads partitioned along the projection dimension.",
            ),
        ],
    ),
}

_METHOD_CALLABLES: dict[str, Callable[..., Any]] = {
    "weighted_sum": tier1_core.weighted_sum_tensor,
    "slerp": tier1_core.slerp_tensor,
    "nuslerp": tier1_core.nuslerp_tensor,
    "add_difference": tier1_core.add_difference_tensor,
    "task_arithmetic": tier1_core.task_arithmetic_tensor,
    "model_stock": tier1_core.model_stock_tensor,
    "clamp": tier1_core.clamp_tensor,
    "ties": tier1_sparse.ties_tensor,
    "dare_linear": tier1_sparse.dare_linear_tensor,
    "dare_ties": tier1_sparse.dare_ties_tensor,
    "della": tier1_sparse.della_tensor,
    "breadcrumbs_ties": tier1_sparse.breadcrumbs_ties_tensor,
    "sce": tier1_sparse.sce_tensor,
    "lora_merge": tier1_adapters.lora_merge_tensor,
    "extract_lora": tier2_spectral.extract_lora_tensor,
    "crossover": tier2_spectral.crossover_tensor,
    "balance_attention": tier2_spectral.balance_attention_tensor,
}

_MECHA_NODE_CALLABLES: dict[str, Any] = {
    "weighted_sum": tier1_core.ms_weighted_sum,
    "slerp": tier1_core.ms_slerp,
    "nuslerp": tier1_core.ms_nuslerp,
    "add_difference": tier1_core.ms_add_difference,
    "task_arithmetic": tier1_core.ms_task_arithmetic,
    "model_stock": tier1_core.ms_model_stock,
    "clamp": tier1_core.ms_clamp,
    "ties": tier1_sparse.ms_ties,
    "dare_linear": tier1_sparse.ms_dare_linear,
    "dare_ties": tier1_sparse.ms_dare_ties,
    "della": tier1_sparse.ms_della,
    "breadcrumbs_ties": tier1_sparse.ms_breadcrumbs_ties,
    "sce": tier1_sparse.ms_sce,
    "lora_merge": tier1_adapters.ms_lora_merge,
    "extract_lora": tier2_spectral.ms_extract_lora,
    "crossover": tier2_spectral.ms_crossover,
    "balance_attention": tier2_spectral.ms_balance_attention,
}


def list_methods() -> list[MethodSpec]:
    """Return all registered method metadata specs in canonical order."""
    return list(METHOD_REGISTRY.values())


def get_method_spec(method_id: str) -> MethodSpec:
    """Return metadata for `method_id` or raise `KeyError` if unknown."""
    if method_id not in METHOD_REGISTRY:
        raise KeyError(f"Unknown merge method: {method_id!r}")
    return METHOD_REGISTRY[method_id]


def get_method_callable(method_id: str) -> Callable[..., Any]:
    """Return the pure FP32 tensor callable for `method_id`."""
    if method_id not in _METHOD_CALLABLES:
        raise KeyError(f"Unknown merge method callable: {method_id!r}")
    return _METHOD_CALLABLES[method_id]


def get_mecha_method(method_id: str) -> Any:
    """Return the registered `sd_mecha` merge_method node factory for `method_id`."""
    if method_id not in _MECHA_NODE_CALLABLES:
        raise KeyError(f"Unknown sd_mecha merge method: {method_id!r}")
    return _MECHA_NODE_CALLABLES[method_id]
