"""Functional simulation entry point backed by decorated blocks."""

from __future__ import annotations

from typing import Any, Iterable

from .plan import Plan, build_plan

__all__ = ["Sim"]


class Sim:
    """A simulation described by a persistent state schema and decorated blocks.

    The block list is order-independent; ``plan()`` resolves dependencies and
    returns the layered execution graph used by the plan view.
    """

    def __init__(
        self,
        state: Any,
        blocks: Iterable[Any] = (),
        *,
        end: int = 100,
        dt: float = 0.01,
        name: str = "simulation",
    ) -> None:
        self.state = state
        self.blocks = tuple(blocks)
        self.end = end
        self.dt = dt
        self.name = name

    def plan(self) -> Plan:
        """Scan the dependency graph and return the resolved execution plan."""
        return build_plan(
            self.blocks,
            state=self.state,
            dt=self.dt,
            ticks=self.end,
            name=self.name,
        )
