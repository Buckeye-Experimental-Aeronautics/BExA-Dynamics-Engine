"""Decorator that extracts block port metadata for the simulation graph.

Block authors write ordinary functions. ``@block`` inspects the function
signature and return annotation and records:

* input port names (every parameter),
* output port names (NamedTuple fields, or the function name for a single
  output value).

The decorator has one usage: bare ``@block`` with no arguments.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Callable, get_type_hints

__all__ = ["BlockSpec", "block"]


@dataclass(frozen=True)
class BlockSpec:
    """Static metadata attached to a decorated function as ``__block_spec__``."""

    name: str
    reads: tuple[str, ...]
    outputs: tuple[str, ...]


def block(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Decorate a function as a simulation block.

    Every parameter is an input matched by name. A NamedTuple return exposes
    its fields as outputs; any other return annotation exposes one output named
    after the function.
    """
    if not inspect.isfunction(fn):
        raise TypeError(
            f"@block can only decorate functions, got {type(fn).__name__}"
        )

    block_name = fn.__name__
    if not block_name.isidentifier():
        raise TypeError(
            f"block function needs a valid Python name, got {block_name!r}"
        )

    reads = _read_names(fn, block_name)
    return_type = _return_type(fn, block_name)
    record_fields = _record_fields(return_type)
    outputs = record_fields if record_fields is not None else (block_name,)

    fn.__block_spec__ = BlockSpec(  # type: ignore[attr-defined]
        name=block_name,
        reads=reads,
        outputs=outputs,
    )
    return fn


def _read_names(fn: Callable[..., Any], block_name: str) -> tuple[str, ...]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"{block_name}: cannot inspect block signature ({exc})"
        ) from exc

    names: list[str] = []
    for param in sig.parameters.values():
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            raise TypeError(
                f"{block_name}: block inputs must be named parameters; "
                f"variadic parameter {param.name!r} is not supported"
            )
        if param.kind is inspect.Parameter.POSITIONAL_ONLY:
            raise TypeError(
                f"{block_name}: input {param.name!r} is positional-only; "
                "block inputs are passed by keyword"
            )
        names.append(param.name)
    return tuple(names)


def _return_type(fn: Callable[..., Any], block_name: str):
    try:
        hints = get_type_hints(fn)
    except Exception as exc:
        raise TypeError(
            f"{block_name}: could not resolve annotations. Keep return record "
            f"types importable at module scope. ({exc})"
        ) from exc

    if "return" not in hints:
        raise TypeError(
            f"{block_name}: block must annotate its return type"
        )
    annotation = hints["return"]
    if annotation is None or annotation is type(None) or annotation is inspect.Signature.empty:
        raise TypeError(f"{block_name}: block return type cannot be None")
    return annotation


def _record_fields(annotation) -> tuple[str, ...] | None:
    if (
        isinstance(annotation, type)
        and issubclass(annotation, tuple)
        and hasattr(annotation, "_fields")
    ):
        fields = tuple(str(field) for field in annotation._fields)
        if not fields:
            raise TypeError(
                f"record type {annotation.__name__} has no fields to expose as outputs"
            )
        if len(set(fields)) != len(fields):
            raise TypeError(
                f"record type {annotation.__name__} has duplicate field names"
            )
        return fields
    return None
