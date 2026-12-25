"""MergeStudio streaming merge execution engine."""

from app.engine.compiler import CompiledRecipe, compile_recipe, mecha_to_recipe, recipe_to_mecha
from app.engine.precision import (
    cast_output_tensor,
    is_tensor_finite,
    resolve_output_dtype,
    select_device,
    to_math_tensor,
)
from app.engine.runner import (
    CancelledError,
    MergeProgress,
    MergeResult,
    NonFiniteTensorError,
    RecipeBlockedError,
    run_merge,
)

__all__ = [
    "CancelledError",
    "CompiledRecipe",
    "MergeProgress",
    "MergeResult",
    "NonFiniteTensorError",
    "RecipeBlockedError",
    "cast_output_tensor",
    "compile_recipe",
    "is_tensor_finite",
    "mecha_to_recipe",
    "recipe_to_mecha",
    "resolve_output_dtype",
    "run_merge",
    "select_device",
    "to_math_tensor",
]
