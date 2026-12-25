"""Decorator that extracts block port metadata for the simulation graph.

Block authors write ordinary callables. The decorator inspects the call
signature and return annotation and records:

* input port names (every callable parameter),
* output port names (NamedTuple fields, or one ``out``/function name),
* the record type returned, if any,
* optional scheduling metadata (``hz``), not yet acted upon.
"""

from __future__ import annotations

import inspect
import numbers
from dataclasses import dataclass
from typing import Any, Callable, get_type_hints

__all__ = ["BlockSpec", "block"]


@dataclass(frozen=True)
class BlockSpec:
    """Static metadata attached to a decorated block as ``__block_spec__``."""

    name: str
    reads: tuple[str, ...]
    outputs: tuple[str, ...]
    record_type: type | None
    hz: float | None = None

    @property
    def is_record(self) -> bool:
        """Whether the block returns a shared NamedTuple record."""
        return self.record_type is not None


def block(
    target: Callable[..., Any] | type | None = None,
    *,
    name: str | None = None,
    out: str | None = None,
    hz: float | int | None = None,
):
    """Decorate a function or callable class as a simulation block.

    Usable as ``@block`` or ``@block(name=..., out=..., hz=...)``.

    * All parameters of the callable are input ports and are matched by name.
    * Returning a shared NamedTuple record exposes its fields as output ports.
    * Returning a single array/scalar exposes one output port named by ``out``
      (defaulting to the function/class name).
    * ``out`` is invalid when returning a record.
    * ``hz`` is recorded as scheduling metadata; it does not affect execution
      yet.
    """
    if target is None:
        return lambda obj: _decorate(obj, name=name, out=out, hz=hz)
    return _decorate(target, name=name, out=out, hz=hz)


def _decorate(
    target: Callable[..., Any] | type,
    *,
    name: str | None,
    out: str | None,
    hz: float | int | None,
) -> Callable[..., Any] | type:
    is_class = isinstance(target, type)
    if not is_class and not inspect.isfunction(target):
        raise TypeError(
            "block decorator expects a function or a class defining __call__; "
            f"got {type(target).__name__}"
        )

    callable_obj = _callable_for(target, is_class)
    display = _display_name(target)

    reads = _read_names(callable_obj, is_class=is_class, display=display)
    return_type = _return_type(callable_obj, display=display)
    record_fields = _record_fields(return_type)

    default_name = target.__name__
    block_name = _validated_identifier(name if name is not None else default_name, "block name", display)

    if record_fields is not None:
        if out is not None:
            raise TypeError(
                f"{display}: 'out' cannot be used when returning record "
                f"{return_type.__name__}; output names come from its fields"
            )
        outputs = record_fields
        record_type: type | None = return_type
    else:
        output_name = out if out is not None else default_name
        outputs = (_validated_identifier(output_name, "output name", display),)
        record_type = None

    normalized_hz: float | None = None
    if hz is not None:
        if isinstance(hz, bool) or not isinstance(hz, numbers.Real):
            raise TypeError(f"{display}: 'hz' must be a positive number or None")
        if not hz > 0:
            raise ValueError(f"{display}: 'hz' must be positive, got {hz!r}")
        normalized_hz = float(hz)

    spec = BlockSpec(
        name=block_name,
        reads=reads,
        outputs=outputs,
        record_type=record_type,
        hz=normalized_hz,
    )
    target.__block_spec__ = spec  # type: ignore[attr-defined]
    return target


def _callable_for(target: Callable[..., Any] | type, is_class: bool):
    if not is_class:
        return target

    # Walk the MRO so inherited __call__ implementations are supported, while
    # avoiding the metaclass __call__ that every class object technically has.
    for klass in target.__mro__:
        if "__call__" in klass.__dict__:
            method = klass.__dict__["__call__"]
            if isinstance(method, (staticmethod, classmethod)):
                method = method.__func__
            if not callable(method):
                break
            return method
    raise TypeError(
        f"{target.__name__}: class blocks must define a __call__ method"
    )


def _display_name(target: Callable[..., Any] | type) -> str:
    return target.__name__


def _read_names(callable_obj, *, is_class: bool, display: str) -> tuple[str, ...]:
    try:
        sig = inspect.signature(callable_obj)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{display}: cannot inspect block signature ({exc})") from exc

    params = list(sig.parameters.values())
    if is_class:
        if not params:
            raise TypeError(f"{display}: __call__ must accept self")
        params = params[1:]  # drop self

    names: list[str] = []
    for param in params:
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            raise TypeError(
                f"{display}: block inputs must be named parameters; "
                f"variadic parameter {param.name!r} is not supported"
            )
        if param.kind is inspect.Parameter.POSITIONAL_ONLY:
            raise TypeError(
                f"{display}: input {param.name!r} is positional-only; "
                "block inputs are passed by keyword"
            )
        names.append(param.name)
    return tuple(names)


def _return_type(callable_obj, *, display: str):
    try:
        hints = get_type_hints(callable_obj)
    except Exception as exc:
        raise TypeError(
            f"{display}: could not resolve annotations. Keep record types "
            f"importable at module scope. ({exc})"
        ) from exc

    if "return" not in hints:
        raise TypeError(
            f"{display}: block must annotate its return type "
            "(State, StateDeriv, Wrench, or a scalar/array annotation)"
        )
    annotation = hints["return"]
    if annotation is None or annotation is type(None) or annotation is inspect.Signature.empty:
        raise TypeError(f"{display}: block return type cannot be None")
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
            raise TypeError(f"record type {annotation.__name__} has duplicate field names")
        return fields
    return None


def _validated_identifier(value: Any, what: str, display: str) -> str:
    if not isinstance(value, str) or not value.isidentifier():
        raise TypeError(
            f"{display}: {what} must be a valid Python identifier, got {value!r}"
        )
    return value
