"""MergeStudio merge method registry and Tier-1/Tier-2 algorithm implementations."""

from app.engine.methods.registry import (
    METHOD_REGISTRY,
    MethodParamSpec,
    MethodSpec,
    get_mecha_method,
    get_method_callable,
    get_method_spec,
    list_methods,
)

__all__ = [
    "METHOD_REGISTRY",
    "MethodParamSpec",
    "MethodSpec",
    "get_mecha_method",
    "get_method_callable",
    "get_method_spec",
    "list_methods",
]
