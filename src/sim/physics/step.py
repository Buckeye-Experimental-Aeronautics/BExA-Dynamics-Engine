import equinox as eqx
import jax
from jaxtyping import Array, Float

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
    q_ib: Float[Array, "*batch 4"] # [q0, qx, qy, qz]
    w_b: Float[Array, "*batch 3"]  # [p, q, r]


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
    #   [Ixx, Ixy, Ixz],
    #   [Iyx, Iyy, Iyz],
    #   [Izx, Izy, Izz],
    # ]
    I_B: Float[Array, "*batch 3 3"]


# typical value of h range from 0.01 to 0.05.
# this should be tested by repeatedly halving the value of h until the amount that the previous error decreases by is negligible
@jax.jit
def rk4(f, t: float, y: float, h: float):
    """Estimate y_{n+1} given initial state (t_n, y_n) and step size h > 0, where y' = f(t, y)."""
    k1 = f(t, y)
    k2 = f(t + h / 2, y + k1 * h / 2)
    k3 = f(t + h / 2, y + k2 * h / 2)
    k4 = f(t + h, y + h * k3)
    return y + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

# def step(state: State, t: float) -> State:
#     return state;
