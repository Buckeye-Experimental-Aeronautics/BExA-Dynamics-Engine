"""Functional simulation entry point backed by decorated blocks."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Iterable

from .blocks.types import RENORMALIZE_STATE_FIELDS, derivative_field
from .plan import Plan, build_plan

__all__ = ["Sim"]


class Sim:
    """A simulation described by a persistent state schema and decorated blocks.

    The block list is order-independent; ``plan()`` resolves dependencies and
    returns the layered execution graph. ``run()`` always integrates with
    solver-owned RK4.
    """

    def __init__(
        self,
        state: Any,
        blocks: Iterable[Any] = (),
        *,
        params: Mapping[str, Any] | None = None,
        end: int = 100,
        dt: float = 0.01,
        name: str = "simulation",
    ) -> None:
        self.state = state
        self.blocks = tuple(blocks)
        self.params = dict(params) if params is not None else {}
        self.end = end
        self.dt = dt
        self.name = name
        self._compiled: dict[Any, Any] = {}

    def plan(self, *, params: Mapping[str, Any] | None = None) -> Plan:
        """Scan the dependency graph and return the resolved execution plan."""
        active_params = self.params if params is None else dict(params)
        return build_plan(
            self.blocks,
            state=self.state,
            external=active_params.keys(),
            dt=self.dt,
            ticks=self.end,
            name=self.name,
        )

    def run(
        self,
        *,
        params: Mapping[str, Any] | None = None,
        record: bool = False,
    ):
        """Advance the simulation with RK4 and return the final State.

        Parameters are passed as traced JAX inputs and may be overridden per
        call. ``params`` defaults to the mapping provided to ``Sim``. With
        ``record=True``, returns ``(final_state, history)`` where history is a
        State-shaped NamedTuple with one leading entry per completed tick.
        """
        if isinstance(self.state, type):
            raise TypeError(
                "run() requires a State instance, not a State type; use sim.plan() "
                "with the type for preflight inspection."
            )

        state_cls = type(self.state)
        if not (
            isinstance(state_cls, type)
            and issubclass(state_cls, tuple)
            and hasattr(state_cls, "_fields")
        ):
            raise TypeError(
                "run() requires a NamedTuple State instance (for example sim.blocks.State)."
            )

        active_params = self.params if params is None else dict(params)
        plan = self.plan(params=active_params)
        if not plan.valid:
            messages = "\n".join(issue.message for issue in plan.errors)
            raise ValueError(f"Cannot run invalid simulation plan:\n{messages}")

        if not isinstance(self.end, int) or isinstance(self.end, bool) or self.end < 0:
            raise ValueError(f"Simulation end must be a non-negative integer, got {self.end!r}")
        if self.dt is None or self.dt <= 0:
            raise ValueError(f"Simulation dt must be positive, got {self.dt!r}")

        import jax.numpy as jnp

        initial_dict = {
            field: jnp.asarray(getattr(self.state, field))
            for field in plan.state_fields
        }
        jax_params = {
            name: jnp.asarray(value)
            for name, value in active_params.items()
        }

        compiled = self._get_compiled(plan, record=record)
        if record:
            final_dict, history_dict = compiled(initial_dict, jax_params)
            return state_cls(**final_dict), state_cls(**history_dict)

        final_dict, _ = compiled(initial_dict, jax_params)
        return state_cls(**final_dict)

    def _get_compiled(self, plan: Plan, *, record: bool):
        key = (record, plan, tuple(id(block_fn) for block_fn in self.blocks))
        compiled = self._compiled.get(key)
        if compiled is not None:
            return compiled

        import jax
        import jax.numpy as jnp
        from .physics.quaternion import normalize

        block_by_name = {}
        for block_fn in self.blocks:
            spec = getattr(block_fn, "__block_spec__", None)
            if spec is None:
                raise TypeError(f"Block {block_fn!r} is not decorated with @block.")
            block_by_name[spec.name] = block_fn

        state_fields = plan.state_fields
        state_set = set(state_fields)
        derivative_by_field = {
            field: derivative_field(field)
            for field in state_fields
        }
        dt = plan.dt
        if dt is None or plan.ticks is None:
            raise ValueError("Simulation plan is missing dt or tick count.")
        xs = jnp.arange(plan.ticks)

        def derivative(state_dict, params):
            signals = {}
            for node in plan.blocks:
                fn = block_by_name[node.name]
                spec = fn.__block_spec__
                kwargs = {}
                for read in node.reads:
                    if read in state_set:
                        kwargs[read] = state_dict[read]
                    elif read in signals:
                        kwargs[read] = signals[read]
                    else:
                        kwargs[read] = params[read]
                result = fn(**kwargs)
                if hasattr(result, "_fields"):
                    produced = dict(zip(spec.outputs, result))
                else:
                    produced = {spec.outputs[0]: result}
                for name, value in produced.items():
                    signals[name] = jnp.asarray(value)
            return {
                field: signals[derivative_by_field[field]]
                for field in state_fields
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
