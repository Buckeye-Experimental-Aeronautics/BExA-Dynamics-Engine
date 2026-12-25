"""Functional simulation entry point backed by decorated blocks."""

from __future__ import annotations

from typing import Any, Iterable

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

    def run(self, *, record: bool = False):
        """Advance the simulation with RK4 and return the final State.

        With ``record=True``, returns ``(final_state, history)`` where history
        is a State-shaped NamedTuple whose field arrays have a leading tick
        axis (one entry per completed tick).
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

        plan = self.plan()
        if not plan.valid:
            messages = "\n".join(issue.message for issue in plan.errors)
            raise ValueError(f"Cannot run invalid simulation plan:\n{messages}")

        if not isinstance(self.end, int) or isinstance(self.end, bool) or self.end < 0:
            raise ValueError(f"Simulation end must be a non-negative integer, got {self.end!r}")
        if self.dt is None or self.dt <= 0:
            raise ValueError(f"Simulation dt must be positive, got {self.dt!r}")

        import jax
        import jax.numpy as jnp

        block_by_name = {}
        for block_fn in self.blocks:
            spec = getattr(block_fn, "__block_spec__", None)
            if spec is None:
                raise TypeError(f"Block {block_fn!r} is not decorated with @block.")
            block_by_name[spec.name] = block_fn

        state_fields = plan.state_fields
        state_set = set(state_fields)
        derivative_by_field = {field: f"d{field}" for field in state_fields}
        dt = self.dt

        def derivative(state_dict):
            signals = {}
            for node in plan.blocks:
                fn = block_by_name[node.name]
                spec = fn.__block_spec__
                kwargs = {
                    read: state_dict[read] if read in state_set else signals[read]
                    for read in node.reads
                }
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

        def next_state(state_dict):
            k1 = derivative(state_dict)
            k2 = derivative({
                field: state_dict[field] + 0.5 * dt * k1[field]
                for field in state_fields
            })
            k3 = derivative({
                field: state_dict[field] + 0.5 * dt * k2[field]
                for field in state_fields
            })
            k4 = derivative({
                field: state_dict[field] + dt * k3[field]
                for field in state_fields
            })
            updated = {}
            for field in state_fields:
                value = state_dict[field] + (dt / 6.0) * (
                    k1[field] + 2.0 * k2[field] + 2.0 * k3[field] + k4[field]
                )
                if field == "e_bi":
                    value = value / jnp.linalg.norm(value, axis=-1, keepdims=True)
                updated[field] = value
            return updated

        initial_dict = {
            field: jnp.asarray(getattr(self.state, field))
            for field in state_fields
        }
        xs = jnp.arange(self.end)

        if record:
            def body(carry, _):
                nxt = next_state(carry)
                return nxt, nxt

            def rollout(init):
                return jax.lax.scan(body, init, xs)

            final_dict, history_dict = jax.jit(rollout)(initial_dict)
            return state_cls(**final_dict), state_cls(**history_dict)

        def body(carry, _):
            nxt = next_state(carry)
            return nxt, None

        def rollout(init):
            return jax.lax.scan(body, init, xs)

        final_dict, _ = jax.jit(rollout)(initial_dict)
        return state_cls(**final_dict)
