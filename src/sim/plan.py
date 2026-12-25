"""Build the validated, layered dependency graph for a simulation.

``build_plan`` scans decorated function blocks, infers edges from signal names,
assigns each block to a topological layer, and collects preflight issues.
State updates are owned by the RK4 solver, so blocks only produce transient
signals (including derivative signals named ``d<state_field>``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Literal

from .blocks.types import derivative_field

__all__ = ["Plan", "PlanNode", "PlanEdge", "PlanIssue", "build_plan"]


@dataclass(frozen=True)
class PlanNode:
    """One block in the execution plan."""

    name: str
    layer: int
    reads: tuple[str, ...]
    outputs: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.name,
            "layer": self.layer,
            "reads": list(self.reads),
            "outputs": list(self.outputs),
        }


@dataclass(frozen=True)
class PlanEdge:
    """One same-tick signal dependency between two blocks."""

    source: str
    target: str
    signal: str

    def to_dict(self) -> dict[str, str]:
        return {"from": self.source, "to": self.target, "signal": self.signal}


@dataclass(frozen=True)
class PlanIssue:
    """A preflight error or warning."""

    level: Literal["error", "warning"]
    message: str
    blocks: tuple[str, ...] = ()
    signals: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "message": self.message,
            "blocks": list(self.blocks),
            "signals": list(self.signals),
        }


@dataclass(frozen=True)
class Plan:
    """The resolved execution graph returned by ``sim.plan()``."""

    name: str
    state_type: type | None
    state_fields: tuple[str, ...]
    blocks: tuple[PlanNode, ...]
    edges: tuple[PlanEdge, ...]
    issues: tuple[PlanIssue, ...] = ()
    external: tuple[str, ...] = ()
    dt: float | None = None
    ticks: int | None = None

    @property
    def errors(self) -> tuple[PlanIssue, ...]:
        return tuple(issue for issue in self.issues if issue.level == "error")

    @property
    def warnings(self) -> tuple[PlanIssue, ...]:
        return tuple(issue for issue in self.issues if issue.level == "warning")

    @property
    def valid(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable representation used by the plan view."""
        return {
            "meta": {
                "name": self.name,
                "dt": self.dt,
                "ticks": self.ticks,
                "blocks": len(self.blocks),
                "valid": self.valid,
                "warnings": len(self.warnings),
                "errors": len(self.errors),
            },
            "stateFields": list(self.state_fields),
            "external": list(self.external),
            "blocks": [node.to_dict() for node in self.blocks],
            "edges": [edge.to_dict() for edge in self.edges],
            "issues": [issue.to_dict() for issue in self.issues],
        }


@dataclass(frozen=True)
class _Prepared:
    name: str
    index: int
    reads: tuple[str, ...]
    outputs: tuple[str, ...]


def _state_schema(state: Any) -> tuple[type | None, tuple[str, ...]]:
    state_type = state if isinstance(state, type) else type(state)
    if (
        isinstance(state_type, type)
        and issubclass(state_type, tuple)
        and hasattr(state_type, "_fields")
    ):
        return state_type, tuple(str(f) for f in state_type._fields)
    raise TypeError(
        "state must be a NamedTuple type or instance (for example sim.blocks.State)"
    )


def _block_spec(block_obj: Any):
    spec = getattr(block_obj, "__block_spec__", None)
    if spec is None:
        raise TypeError(
            f"Block {block_obj!r} has no __block_spec__. Decorate it with @block."
        )
    return spec


def build_plan(
    blocks: Iterable[Any],
    *,
    state: Any,
    external: Iterable[str] = (),
    dt: float | None = 0.01,
    ticks: int | None = 100,
    name: str = "simulation",
) -> Plan:
    """Scan blocks and return a layered, validated execution plan."""
    state_type, state_fields = _state_schema(state)
    state_set = set(state_fields)
    derivative_fields = tuple(derivative_field(field) for field in state_fields)
    external_names = tuple(sorted(set(external)))
    external_set = set(external_names)

    if dt is not None and dt <= 0:
        raise ValueError(f"Simulation dt must be positive, got {dt!r}")

    issues: list[PlanIssue] = []
    prepared: list[_Prepared] = []
    by_name: dict[str, _Prepared] = {}
    declaration_order: list[str] = []

    for index, block_obj in enumerate(blocks):
        spec = _block_spec(block_obj)
        block_name = spec.name
        if block_name in by_name:
            raise ValueError(
                f"Duplicate block name {block_name!r}. Function block names "
                "must be unique within a simulation."
            )

        raw_outputs = tuple(spec.outputs)
        invalid_state_outputs = tuple(sig for sig in raw_outputs if sig in state_set)
        for sig in invalid_state_outputs:
            issues.append(
                PlanIssue(
                    "error",
                    f"Block '{block_name}' outputs State field '{sig}'. Blocks "
                    "produce transient/derivative signals; State updates are "
                    "owned by the RK4 solver.",
                    blocks=(block_name,),
                    signals=(sig,),
                )
            )
        outputs = tuple(sig for sig in raw_outputs if sig not in state_set)

        entry = _Prepared(
            name=block_name,
            index=index,
            reads=tuple(spec.reads),
            outputs=outputs,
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
                    PlanIssue(
                        "error",
                        f"Signal '{sig}' is written by both '{first}' and '{entry.name}'.",
                        blocks=(first, entry.name),
                        signals=(sig,),
                    )
                )
            else:
                transient_producer[sig] = entry.name

    # The RK4 solver consumes one derivative signal per State field.
    for field, deriv in zip(state_fields, derivative_fields):
        if deriv not in transient_producer:
            issues.append(
                PlanIssue(
                    "error",
                    f"Missing derivative signal '{deriv}' for State field '{field}'.",
                    signals=(deriv,),
                )
            )

    # Same-tick signal edges; State fields are always available at tick start.
    edges: list[PlanEdge] = []
    for entry in prepared:
        for sig in entry.reads:
            if sig in state_set:
                continue
            source = transient_producer.get(sig)
            if source is None:
                if sig in external_set:
                    continue
                issues.append(
                    PlanIssue(
                        "error",
                        f"Block '{entry.name}' reads '{sig}', but no block produces it "
                        "and it is not a State field or parameter.",
                        blocks=(entry.name,),
                        signals=(sig,),
                    )
                )
            else:
                edges.append(PlanEdge(source, entry.name, sig))

    # Warnings for outputs nobody consumes; solver consumes derivative outputs.
    consumed = {edge.signal for edge in edges} | set(derivative_fields)
    for entry in prepared:
        for sig in entry.outputs:
            if sig not in consumed:
                issues.append(
                    PlanIssue(
                        "warning",
                        f"Block '{entry.name}' produces '{sig}' but no block reads it.",
                        blocks=(entry.name,),
                        signals=(sig,),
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
            PlanIssue(
                "error",
                f"Cycle detected among blocks: {', '.join(cycle_names)}.",
                blocks=tuple(cycle_names),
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
        PlanNode(
            name=entry.name,
            layer=layers.get(entry.name, -1),
            reads=entry.reads,
            outputs=entry.outputs,
        )
        for entry in order
    )

    return Plan(
        name=name,
        state_type=state_type,
        state_fields=state_fields,
        blocks=nodes,
        edges=tuple(edges),
        issues=tuple(issues),
        external=external_names,
        dt=dt,
        ticks=ticks,
    )
