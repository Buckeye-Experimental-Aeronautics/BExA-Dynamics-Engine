"""Pure-function 6DOF physics blocks.

Block configuration is captured in factory closures because ``@block`` only
decorates zero-extra-argument functions. State integration is owned by the
simulation RK4 solver, not by a block.
"""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, Float

from ..blocks import StateDeriv, Wrench, block
from .quaternion import quat_to_dcm

__all__ = ["make_gravity", "make_rigid_body"]


def make_rigid_body(mass: float, J_b: Float[Array, "3 3"]):
    """Build the rigid-body derivative block for the given mass/inertia."""
    mass_arr = jnp.asarray(mass)
    inertia = jnp.asarray(J_b)
    inertia_inv = jnp.linalg.inv(inertia)

    @block
    def rigid_body(v_b, w_b, e_bi, f_b, m_b) -> StateDeriv:
        dv_b = f_b / mass_arr - jnp.cross(w_b, v_b)
        dw_b = inertia_inv @ (m_b - jnp.cross(w_b, inertia @ w_b))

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

    return rigid_body


def make_gravity(mass: float, g: float = 9.81):
    """Build a constant NED gravity load block returning body-frame Wrench."""
    weight_i = jnp.array([0.0, 0.0, jnp.asarray(mass) * g])

    @block
    def gravity(e_bi) -> Wrench:
        f_b = quat_to_dcm(e_bi).T @ weight_i
        return Wrench(f_b=f_b, m_b=jnp.zeros_like(weight_i))

    return gravity
