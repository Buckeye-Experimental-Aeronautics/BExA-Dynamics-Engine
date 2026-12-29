"""Extract block port metadata from plain function signatures.

Block authors write ordinary functions. ``describe_block`` inspects the
function signature and return annotation and records:

* input port names (every parameter),
* output port names (NamedTuple fields, or the function name for a single
  output value).

Metadata is extracted when planning a simulation; functions are not mutated or
registered globally.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Callable, get_type_hints

__all__ = ["BlockSpec", "describe_block"]


@dataclass(frozen=True)
class BlockSpec:
    """Static port metadata for one simulation block."""

    name: str
    reads: tuple[str, ...]
    outputs: tuple[str, ...]
    returns_record: bool


def describe_block(fn: Callable[..., Any]) -> BlockSpec:
    """Describe a function as a simulation block.

    Every parameter is an input matched by name. A NamedTuple return exposes
    its fields as outputs; any other return annotation exposes one output named
    after the function.
    """
    if not inspect.isfunction(fn):
        raise TypeError(f"block must be a function, got {type(fn).__name__}")

    block_name = fn.__name__
    if not block_name.isidentifier():
        raise TypeError(
            f"block function needs a valid Python name, got {block_name!r}"
        )

    reads = _read_names(fn, block_name)
    return_type = _return_type(fn, block_name)
    record_fields = _record_fields(return_type)
    returns_record = record_fields is not None
    outputs = record_fields if returns_record else (block_name,)

    return BlockSpec(
        name=block_name,
        reads=reads,
        outputs=outputs,
        returns_record=returns_record,
    )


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
        if param.default is not inspect.Parameter.empty:
            raise TypeError(
                f"{block_name}: input {param.name!r} has a default value; "
                "block inputs must be explicit State fields, block outputs, "
                "or simulation parameters"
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
