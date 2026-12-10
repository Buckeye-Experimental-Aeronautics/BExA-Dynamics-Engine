import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from .quaternion import *

# CONVENTION:
# we use roll pitch yaw for orientation
# quanternions are scalar first

# NOTATION:
# frames:
# i: inertial world frame
# b: body frame
# two letters show a mapping, R_ib: a rotation matrix mapping i -> b 
# these are ripped from small unmanned aircraft


class State(eqx.Module):
    """Physical kinematic state of the plane"""

    p_i: Float[Array, "*batch 3"]  # [p_n, p_e, p_d]
    v_b: Float[Array, "*batch 3"]  # [u, v, w]
    w_b: Float[Array, "*batch 3"]  # [p, q, r]
    e_bi: Float[Array, "*batch 4"] # [e0, ex, ey, ez]

    def __init__(self, p, v, w, e):
        self.p_i = p
        self.v_i = v
        self.e_bi = e
        self.w_b = w


# TODO:
# properties can hold a LOT more things. we can model physical props as well, ie:
# - air density
# - gravity
# - wind?
# - aerodynamic coefficients
# for this, I will keep it simplistic
class Properties(eqx.Module):
    # scalar value
    mass: Float[Array, "*batch"]

    # inertia matrix,
    # [
    #   [Jx,  Jxy, Jxz],
    #   [Jyx, Jy,  Jyz],
    #   [Jzx, Jzy, Jz ],
    # ]
    J_b: Float[Array, "*batch 3 3"]
    # TODO: this is easily computable off of J, perhaps provide a helper to do so
    J_b_inv: Float[Array, "*batch 3 3"]

    f_b: Float[Array, "*batch 3"] # [fx, fy, fz]
    m_b: Float[Array, "*batch 3"] # [L, M, N]


# typical value of h range from 0.01 to 0.05.
# this should be tested by repeatedly halving the value of h until the amount that the previous error decreases by is negligible
@jax.jit
def rk4(f, t: float, y: Float[Array, "*batch n"], dt: float):
    """Estimate y_{n+1} given initial state (t_n, y_n) and step size h > 0, where y' = f(t, y)."""
    k1 = f(t, y)
    k2 = f(t + dt/2, y + k1 * dt/2)
    k3 = f(t + dt/2, y + k2 * dt/2)
    k4 = f(t + dt, y + dt * k3)
    return y + (dt/6) * (k1 + 2*k2 + 2*k3 + k4)


# TODO: this relaly should be a batch of states and a batch of properties
@jax.jit
def derivatives(state: State, prop: Properties):
    # vdot = f/m - w x v
    vdot = prop.f_b / prop.mass - jnp.cross(state.w_b, state.v_b)

    # wdot = J^-1(m - w x (Jw))
    wdot = prop.J_b_inv @ (prop.m_b - jnp.cross(state.w_b, prop.J_b @ state.w_b))

    [p, q, r] = state.w_b

    # (*batch, 4, 4)
    omega = jnp.stack([
        jnp.stack([0, -p, -q, -r], axis=-1),
        jnp.stack([p, 0, r, -q], axis=-1),
        jnp.stack([q, -r, 0, p], axis=-1),
        jnp.stack([r, q, -p, 0], axis=-1)
    ], axis=-2)

    # edot = 1/2 Omega(w) * e
    edot = 0.5 * omega @ state.e_bi

    # xdot = R_b->i(e) * v
    xdot = quat_to_dcm(state.e_bi) @ state.v_b


def step(state: State, t: float) -> State:
    return state;
