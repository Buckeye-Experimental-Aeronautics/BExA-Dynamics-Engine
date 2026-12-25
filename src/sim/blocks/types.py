"""Shared record types for block inputs and outputs.

All records are NamedTuples, which makes them JAX pytrees without any extra
registration. Blocks should reuse these types instead of defining a new
record type per block.
"""

from typing import NamedTuple

from jaxtyping import Array, Float


class State(NamedTuple):
    """Persistent rigid-body state at the start of a tick."""

    p_i: Float[Array, "3"]  # inertial position [p_n, p_e, p_d], m
    v_b: Float[Array, "3"]  # body-frame velocity [u, v, w], m/s
    w_b: Float[Array, "3"]  # body-frame angular velocity [p, q, r], rad/s
    e_bi: Float[Array, "4"]  # scalar-first attitude quaternion [e0, ex, ey, ez]


class StateDeriv(NamedTuple):
    """Time derivatives of the fields in :class:`State`.

    Field names intentionally differ from ``State`` so derivative signals are
    never mistaken for next-tick state updates.
    """

    dp_i: Float[Array, "3"]  # inertial velocity, m/s
    dv_b: Float[Array, "3"]  # body-frame acceleration, m/s^2
    dw_b: Float[Array, "3"]  # body-frame angular acceleration, rad/s^2
    de_bi: Float[Array, "4"]  # attitude quaternion rate


class Wrench(NamedTuple):
    """Body-frame force and moment acting on the rigid body."""

    f_b: Float[Array, "3"]  # force [fx, fy, fz], N
    m_b: Float[Array, "3"]  # moment [L, M, N], N*m
