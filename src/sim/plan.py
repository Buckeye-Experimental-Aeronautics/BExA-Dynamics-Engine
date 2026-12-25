"""Build the validated, layered dependency graph for a simulation.

``build_plan`` scans decorated blocks, infers edges from signal names, assigns
each block to a topological layer, and collects preflight issues. Blocks that
produce a field matching the persistent State schema are treated as next-tick
state updates rather than same-tick signals.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Literal

__all__ = ["Plan", "PlanNode", "PlanEdge", "PlanIssue", "build_plan"]


@dataclass(frozen=True)
class PlanNode:
    """One block in the execution plan."""

    name: str
    layer: int
    reads: tuple[str, ...]
    outputs: tuple[str, ...]
    updates: tuple[str, ...] = ()
    hz: float | None = None
    every: int = 1

    @property
    def is_update(self) -> bool:
        return bool(self.updates)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.name,
            "layer": self.layer,
            "reads": list(self.reads),
            "outputs": list(self.outputs),
            "updates": list(self.updates),
            "hz": self.hz,
            "every": self.every,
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
    code: str
    message: str
    blocks: tuple[str, ...] = ()
    signals: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "code": self.code,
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
            "blocks": [node.to_dict() for node in self.blocks],
            "edges": [edge.to_dict() for edge in self.edges],
            "issues": [issue.to_dict() for issue in self.issues],
        }


@dataclass(frozen=True)
class _Prepared:
    name: str
    index: int
    reads: tuple[str, ...]
    outputs: tuple[str, ...]  # transient, same-tick signals
    updates: tuple[str, ...]  # persistent state fields
    hz: float | None
    every: int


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


def _every_for_hz(
    hz: float | None,
    dt: float | None,
    block_name: str,
    issues: list[PlanIssue],
) -> int:
    if hz is None:
        return 1
    if dt is None:
        issues.append(
            PlanIssue(
                "warning",
                "hz_without_dt",
                f"Block '{block_name}' sets hz={hz:g} but the simulation has no dt; "
                "treating it as every-tick.",
                blocks=(block_name,),
            )
        )
        return 1
    if dt <= 0:
        raise ValueError(f"Simulation dt must be positive, got {dt!r}")
    ratio = 1.0 / (hz * dt)
    nearest = round(ratio)
    if nearest < 1:
        issues.append(
            PlanIssue(
                "error",
                "hz_too_fast",
                f"Block '{block_name}' sets hz={hz:g}, which is faster than the "
                f"{1.0 / dt:g} Hz tick rate.",
                blocks=(block_name,),
            )
        )
        return 1
    if abs(ratio - nearest) > 1e-9:
        issues.append(
            PlanIssue(
                "warning",
                "hz_not_aligned",
                f"Block '{block_name}' sets hz={hz:g}, which does not divide the "
                f"{1.0 / dt:g} Hz tick rate evenly; using every {nearest} ticks.",
                blocks=(block_name,),
            )
        )
    return int(nearest)


def build_plan(
    blocks: Iterable[Any],
    *,
    state: Any,
    dt: float | None = 0.01,
    ticks: int | None = 100,
    name: str = "simulation",
) -> Plan:
    """Scan blocks and return a layered, validated execution plan."""
    state_type, state_fields = _state_schema(state)
    state_set = set(state_fields)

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
                f"Duplicate block name {block_name!r}. Use @block(name=...) to "
                "give blocks distinct names."
            )

        raw_outputs = tuple(spec.outputs)
        updates = tuple(sig for sig in raw_outputs if sig in state_set)
        outputs = tuple(sig for sig in raw_outputs if sig not in state_set)
        every = _every_for_hz(spec.hz, dt, block_name, issues)

        entry = _Prepared(
            name=block_name,
            index=index,
            reads=tuple(spec.reads),
            outputs=outputs,
            updates=updates,
            hz=spec.hz,
            every=every,
        )
        prepared.append(entry)
        by_name[block_name] = entry
        declaration_order.append(block_name)

    # Producers of transient signals and persistent state fields.
    transient_producer: dict[str, str] = {}
    update_producer: dict[str, str] = {}
    for entry in prepared:
        for sig in entry.outputs:
            if sig in transient_producer:
                first = transient_producer[sig]
                issues.append(
                    PlanIssue(
                        "error",
                        "multiple_producers",
                        f"Signal '{sig}' is written by both '{first}' and '{entry.name}'.",
                        blocks=(first, entry.name),
                        signals=(sig,),
                    )
                )
            else:
                transient_producer[sig] = entry.name
        for sig in entry.updates:
            if sig in update_producer:
                first = update_producer[sig]
                issues.append(
                    PlanIssue(
                        "error",
                        "multiple_producers",
                        f"State field '{sig}' is updated by both '{first}' and '{entry.name}'.",
                        blocks=(first, entry.name),
                        signals=(sig,),
                    )
                )
            else:
                update_producer[sig] = entry.name

    # Same-tick signal edges; State fields are always available at tick start.
    edges: list[PlanEdge] = []
    pair_signals: dict[tuple[str, str], list[str]] = defaultdict(list)
    for entry in prepared:
        for sig in entry.reads:
            if sig in state_set:
                continue
            source = transient_producer.get(sig)
            if source is None:
                issues.append(
                    PlanIssue(
                        "error",
                        "missing_signal",
                        f"Block '{entry.name}' reads '{sig}', but no block produces it "
                        "and it is not a State field.",
                        blocks=(entry.name,),
                        signals=(sig,),
                    )
                )
            elif source == entry.name:
                issues.append(
                    PlanIssue(
                        "error",
                        "self_dependency",
                        f"Block '{entry.name}' reads its own output '{sig}'.",
                        blocks=(entry.name,),
                        signals=(sig,),
                    )
                )
            else:
                edge = PlanEdge(source, entry.name, sig)
                edges.append(edge)
                pair_signals[(source, entry.name)].append(sig)

    # Warnings for outputs nobody consumes.
    consumed = {edge.signal for edge in edges}
    for entry in prepared:
        for sig in entry.outputs:
            if sig not in consumed:
                issues.append(
                    PlanIssue(
                        "warning",
                        "unread_output",
                        f"Block '{entry.name}' produces '{sig}' but no block reads it.",
                        blocks=(entry.name,),
                        signals=(sig,),
                    )
                )

    # Warnings for slower producers feeding every-tick consumers.
    for (source, target), signals in pair_signals.items():
        src = by_name[source]
        dst = by_name[target]
        if src.every > dst.every:
            signal_text = ", ".join(signals)
            source_rate = (
                f"{src.hz:g} Hz ({src.every} ticks)"
                if src.hz is not None
                else f"every {src.every} ticks"
            )
            target_rate = "every tick" if dst.every == 1 else f"every {dst.every} ticks"
            issues.append(
                PlanIssue(
                    "warning",
                    "mixed_tick_rates",
                    f"Mixed tick rates: '{source}' runs at {source_rate} while "
                    f"'{target}' runs {target_rate}; '{target}' reuses the last "
                    f"{signal_text} on skipped ticks.",
                    blocks=(source, target),
                    signals=tuple(signals),
                )
            )

    # Kahn topological layers, with declaration order as deterministic tie-break.
    names = declaration_order
    incoming: dict[str, set[str]] = {n: set() for n in names}
    for edge in edges:
        if edge.source != edge.target:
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
                "cycle",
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
            updates=entry.updates,
            hz=entry.hz,
            every=entry.every,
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
        dt=dt,
        ticks=ticks,
    )
