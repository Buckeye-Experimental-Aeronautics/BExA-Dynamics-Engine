"""Functional simulation entry point backed by block functions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Real
from typing import Any, Callable, Iterable, Literal, NamedTuple

from jaxtyping import Array, Float

from .blocks.spec import describe_block

__all__ = [
    "Sim",
    "State",
    "StateDeriv",
    "ValidationIssue",
    "ValidationResult",
    "Wrench",
]

DERIVATIVE_PREFIX = "d"
RENORMALIZE_STATE_FIELDS = frozenset({"e_bi"})


def derivative_field(field: str) -> str:
    """Return the derivative signal name for a State field."""
    return DERIVATIVE_PREFIX + field


class State(NamedTuple):
    """Persistent rigid-body state at the start of a tick."""

    p_i: Float[Array, "3"]  # inertial position [p_n, p_e, p_d], m
    v_b: Float[Array, "3"]  # body-frame velocity [u, v, w], m/s
    w_b: Float[Array, "3"]  # body-frame angular velocity [p, q, r], rad/s
    e_bi: Float[Array, "4"]  # scalar-first attitude quaternion [e0, ex, ey, ez]


class StateDeriv(NamedTuple):
    """Time derivatives of the fields in :class:`State`."""

    dp_i: Float[Array, "3"]  # inertial velocity, m/s
    dv_b: Float[Array, "3"]  # body-frame acceleration, m/s^2
    dw_b: Float[Array, "3"]  # body-frame angular acceleration, rad/s^2
    de_bi: Float[Array, "4"]  # attitude quaternion rate


class Wrench(NamedTuple):
    """Body-frame force and moment acting on the rigid body."""

    f_b: Float[Array, "3"]  # force [fx, fy, fz], N
    m_b: Float[Array, "3"]  # moment [L, M, N], N*m


@dataclass(frozen=True)
class ValidationIssue:
    """A preflight error or warning."""

    level: Literal["error", "warning"]
    message: str
    blocks: tuple[str, ...]
    signals: tuple[str, ...]


@dataclass(frozen=True)
class ValidationResult:
    """Result returned by ``Sim.validate()``."""

    issues: tuple[ValidationIssue, ...]

    @property
    def errors(self) -> tuple[ValidationIssue, ...]:
        return tuple(issue for issue in self.issues if issue.level == "error")

    @property
    def warnings(self) -> tuple[ValidationIssue, ...]:
        return tuple(issue for issue in self.issues if issue.level == "warning")

    @property
    def valid(self) -> bool:
        return not self.errors


@dataclass(frozen=True)
class _GraphNode:
    name: str
    layer: int
    reads: tuple[str, ...]
    outputs: tuple[str, ...]
    returns_record: bool
    fn: Callable[..., Any] = field(repr=False)


@dataclass(frozen=True)
class _GraphEdge:
    source: str
    target: str
    signal: str


@dataclass(frozen=True)
class _ResolvedGraph:
    state_fields: tuple[str, ...]
    derivative_signals: tuple[str, ...]
    blocks: tuple[_GraphNode, ...]
    edges: tuple[_GraphEdge, ...]
    issues: tuple[ValidationIssue, ...]
    external: tuple[str, ...]


@dataclass(frozen=True)
class _Prepared:
    name: str
    index: int
    reads: tuple[str, ...]
    outputs: tuple[str, ...]
    returns_record: bool
    fn: Callable[..., Any] = field(repr=False)


def _state_schema(state: Any) -> tuple[str, ...]:
    state_type = state if isinstance(state, type) else type(state)
    if (
        isinstance(state_type, type)
        and issubclass(state_type, tuple)
        and hasattr(state_type, "_fields")
    ):
        return tuple(str(f) for f in state_type._fields)
    raise TypeError(
        "state must be a NamedTuple type or instance (for example sim.State)"
    )


def _resolve_graph(
    blocks: Iterable[Any],
    *,
    state: Any,
    external: Iterable[str],
) -> _ResolvedGraph:
    """Build and validate the layered dependency graph for a simulation."""
    state_fields = _state_schema(state)
    state_set = set(state_fields)
    derivative_signals = tuple(derivative_field(field) for field in state_fields)
    external_names = tuple(sorted(set(external)))
    external_set = set(external_names)

    issues: list[ValidationIssue] = []
    prepared: list[_Prepared] = []
    by_name: dict[str, _Prepared] = {}
    declaration_order: list[str] = []

    for index, block_obj in enumerate(blocks):
        spec = describe_block(block_obj)
        block_name = spec.name
        if block_name in by_name:
            raise ValueError(
                f"Duplicate block name {block_name!r}. Function block names "
                "must be unique within a simulation."
            )

        raw_outputs = tuple(spec.outputs)
        for sig in raw_outputs:
            if sig in state_set:
                issues.append(
                    ValidationIssue(
                        "error",
                        f"Block '{block_name}' outputs State field '{sig}'. Blocks "
                        "produce transient/derivative signals; State updates are "
                        "owned by the RK4 solver.",
                        (block_name,),
                        (sig,),
                    )
                )
        outputs = tuple(sig for sig in raw_outputs if sig not in state_set)

        entry = _Prepared(
            name=block_name,
            index=index,
            reads=tuple(spec.reads),
            outputs=outputs,
            returns_record=spec.returns_record,
            fn=block_obj,
        )
        prepared.append(entry)
        by_name[block_name] = entry
        declaration_order.append(block_name)

    # Producers of transient signals.
    transient_producer: dict[str, str] = {}
    for entry in prepared:
        for sig in entry.outputs:
            if sig in transient_producer:
                first = transient_producer[sig]
                issues.append(
                    ValidationIssue(
                        "error",
                        f"Signal '{sig}' is written by both '{first}' and '{entry.name}'.",
                        (first, entry.name),
                        (sig,),
                    )
                )
            else:
                transient_producer[sig] = entry.name

    # The RK4 solver consumes one derivative signal per State field.
    for field, deriv in zip(state_fields, derivative_signals):
        if deriv not in transient_producer:
            issues.append(
                ValidationIssue(
                    "error",
                    f"Missing derivative signal '{deriv}' for State field '{field}'.",
                    (),
                    (deriv,),
                )
            )

    # Same-tick signal edges; State fields are always available at tick start.
    edges: list[_GraphEdge] = []
    for entry in prepared:
        for sig in entry.reads:
            if sig in state_set:
                continue
            source = transient_producer.get(sig)
            if source is None:
                if sig in external_set:
                    continue
                issues.append(
                    ValidationIssue(
                        "error",
                        f"Block '{entry.name}' reads '{sig}', but no block produces it "
                        "and it is not a State field or parameter.",
                        (entry.name,),
                        (sig,),
                    )
                )
            else:
                edges.append(_GraphEdge(source, entry.name, sig))

    # Warnings for outputs nobody consumes; solver consumes derivative outputs.
    consumed = {edge.signal for edge in edges} | set(derivative_signals)
    for entry in prepared:
        for sig in entry.outputs:
            if sig not in consumed:
                issues.append(
                    ValidationIssue(
                        "warning",
                        f"Block '{entry.name}' produces '{sig}' but no block reads it.",
                        (entry.name,),
                        (sig,),
                    )
                )

    # Kahn topological layers, with declaration order as deterministic tie-break.
    names = declaration_order
    incoming: dict[str, set[str]] = {n: set() for n in names}
    for edge in edges:
        incoming[edge.target].add(edge.source)

    remaining = set(names)
    processed: set[str] = set()
    layers: dict[str, int] = {}
    while remaining:
        ready = [
            n for n in names
            if n in remaining and incoming[n].issubset(processed)
        ]
        if not ready:
            break
        for n in ready:
            layers[n] = max((layers[src] + 1 for src in incoming[n]), default=0)
        for n in ready:
            processed.add(n)
            remaining.remove(n)

    if remaining:
        cycle_names = [n for n in names if n in remaining]
        issues.append(
            ValidationIssue(
                "error",
                f"Cycle detected among blocks: {', '.join(cycle_names)}.",
                tuple(cycle_names),
                (),
            )
        )
        for n in cycle_names:
            layers[n] = -1

    order = sorted(
        prepared,
        key=lambda entry: (
            layers.get(entry.name, -1) if layers.get(entry.name, -1) >= 0 else 10**9,
            entry.index,
        ),
    )

    nodes = tuple(
        _GraphNode(
            name=entry.name,
            layer=layers.get(entry.name, -1),
            reads=entry.reads,
            outputs=entry.outputs,
            returns_record=entry.returns_record,
            fn=entry.fn,
        )
        for entry in order
    )

    return _ResolvedGraph(
        state_fields=state_fields,
        derivative_signals=derivative_signals,
        blocks=nodes,
        edges=tuple(edges),
        issues=tuple(issues),
        external=external_names,
    )


class Sim:
    """A simulation described by a persistent state schema and block functions.

    The block list is order-independent; ``validate()`` resolves dependencies
    and reports preflight issues. ``run()`` resolves the graph, integrates with
    solver-owned RK4, and returns the final State.
    """

    def __init__(
        self,
        state: Any,
        blocks: Iterable[Any],
        *,
        params: Mapping[str, Any],
        end: int,
        dt: float,
    ) -> None:
        if blocks is None:
            raise TypeError("blocks must be an iterable of block functions, not None")
        if not isinstance(params, Mapping):
            raise TypeError(f"params must be a mapping, got {type(params).__name__}")
        if not isinstance(end, int) or isinstance(end, bool) or end < 0:
            raise ValueError(
                f"Simulation end must be a non-negative integer, got {end!r}"
            )
        if (
            isinstance(dt, bool)
            or not isinstance(dt, Real)
            or dt <= 0
        ):
            raise ValueError(f"Simulation dt must be positive, got {dt!r}")

        self._state = state
        self._blocks = tuple(blocks)
        self._params = dict(params)
        self._end = end
        self._dt = dt
        self._compiled: dict[Any, Any] = {}

    @property
    def state(self) -> Any:
        return self._state

    @property
    def blocks(self) -> tuple[Any, ...]:
        return self._blocks

    @property
    def params(self) -> dict[str, Any]:
        return self._params

    @property
    def end(self) -> int:
        return self._end

    @property
    def dt(self) -> float:
        return self._dt

    def _resolve_graph(self, params: Mapping[str, Any]) -> _ResolvedGraph:
        return _resolve_graph(
            self.blocks,
            state=self.state,
            external=params.keys(),
        )

    def validate(self) -> ValidationResult:
        """Resolve the dependency graph and return preflight validation issues."""
        graph = self._resolve_graph(self.params)
        return ValidationResult(issues=graph.issues)

    def run(
        self,
        *,
        record: bool,
    ):
        """Advance the simulation with RK4 and return the final State.

        Parameters are taken from the mapping provided to ``Sim`` and passed
        as traced JAX inputs. With ``record=True``, returns
        ``(final_state, history)`` where history is a State-shaped NamedTuple
        with one leading entry per completed tick.
        """
        if not isinstance(record, bool):
            raise TypeError(f"record must be a bool, got {type(record).__name__}")
        if isinstance(self.state, type):
            raise TypeError(
                "run() requires a State instance, not a State type; use sim.validate() "
                "with the type for preflight inspection."
            )

        graph = self._resolve_graph(self.params)
        validation = ValidationResult(issues=graph.issues)
        if not validation.valid:
            messages = "\n".join(issue.message for issue in validation.errors)
            raise ValueError(f"Cannot run invalid simulation graph:\n{messages}")

        state_cls = type(self.state)
        import jax.numpy as jnp

        initial_dict = {
            field: jnp.asarray(getattr(self.state, field))
            for field in graph.state_fields
        }
        jax_params = {
            name: jnp.asarray(value)
            for name, value in self.params.items()
        }

        compiled = self._get_compiled(graph, record=record)
        if record:
            final_dict, history_dict = compiled(initial_dict, jax_params)
            return state_cls(**final_dict), state_cls(**history_dict)

        final_dict, _ = compiled(initial_dict, jax_params)
        return state_cls(**final_dict)

    def _get_compiled(self, graph: _ResolvedGraph, *, record: bool):
        key = (record, graph, self.dt, self.end)
        compiled = self._compiled.get(key)
        if compiled is not None:
            return compiled

        import jax
        import jax.numpy as jnp
        from .physics.quaternion import normalize

        state_fields = graph.state_fields
        derivative_signals = graph.derivative_signals
        dt = self.dt
        xs = jnp.arange(self.end)

        def derivative(state_dict, params):
            values = {**params, **state_dict}
            for node in graph.blocks:
                result = node.fn(
                    **{read: values[read] for read in node.reads}
                )
                if node.returns_record:
                    produced = zip(node.outputs, result)
                else:
                    produced = ((node.outputs[0], result),)
                for name, value in produced:
                    values[name] = jnp.asarray(value)
            return {
                field: values[signal]
                for field, signal in zip(state_fields, derivative_signals)
            }

        def next_state(state_dict, params):
            k1 = derivative(state_dict, params)
            k2 = derivative({
                field: state_dict[field] + 0.5 * dt * k1[field]
                for field in state_fields
            }, params)
            k3 = derivative({
                field: state_dict[field] + 0.5 * dt * k2[field]
                for field in state_fields
            }, params)
            k4 = derivative({
                field: state_dict[field] + dt * k3[field]
                for field in state_fields
            }, params)
            updated = {}
            for field in state_fields:
                value = state_dict[field] + (dt / 6.0) * (
                    k1[field] + 2.0 * k2[field] + 2.0 * k3[field] + k4[field]
                )
                if field in RENORMALIZE_STATE_FIELDS:
                    value = normalize(value)
                updated[field] = value
            return updated

        def rollout(init, params):
            def body(carry, _):
                nxt = next_state(carry, params)
                return nxt, (nxt if record else None)

            return jax.lax.scan(body, init, xs)

        compiled = jax.jit(rollout)
        self._compiled[key] = compiled
        return compiled
