"""Pure-function 6DOF physics blocks.

Physics parameters are explicit block inputs sourced from ``Sim(..., params=...)``
rather than captured in closures, so parameter values remain traced JAX inputs.
State integration is owned by the simulation RK4 solver, not by a block.
"""

from __future__ import annotations

import jax.numpy as jnp

from ..blocks import StateDeriv, Wrench, block
from .quaternion import quat_to_dcm

__all__ = ["gravity", "rigid_body"]


@block
def rigid_body(v_b, w_b, e_bi, f_b, m_b, mass, J_b) -> StateDeriv:
    """Rigid-body derivatives; reads scalar ``mass`` and inertia ``J_b``."""
    inertia_inv = jnp.linalg.inv(J_b)
    dv_b = f_b / mass - jnp.cross(w_b, v_b)
    dw_b = inertia_inv @ (m_b - jnp.cross(w_b, J_b @ w_b))

    p, q, r = w_b[0], w_b[1], w_b[2]
    zero = jnp.zeros_like(p)
    omega = jnp.stack([
        jnp.stack([zero, -p, -q, -r]),
        jnp.stack([p, zero, r, -q]),
        jnp.stack([q, -r, zero, p]),
        jnp.stack([r, q, -p, zero]),
    ], axis=0)
    de_bi = 0.5 * omega @ e_bi

    dp_i = quat_to_dcm(e_bi) @ v_b
    return StateDeriv(dp_i=dp_i, dv_b=dv_b, dw_b=dw_b, de_bi=de_bi)


@block
def gravity(e_bi, mass, gravity_accel) -> Wrench:
    """Constant NED gravity load; reads scalar ``mass`` and ``gravity_accel``."""
    g = mass * gravity_accel
    weight_i = jnp.stack([jnp.zeros_like(g), jnp.zeros_like(g), g])
    f_b = quat_to_dcm(e_bi).T @ weight_i
    return Wrench(f_b=f_b, m_b=jnp.zeros_like(weight_i))
