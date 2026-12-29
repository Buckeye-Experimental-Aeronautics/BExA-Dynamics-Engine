"""Pure JAX quaternion helpers (scalar-first quaternions)."""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, Float


def quat_to_dcm(e: Float[Array, "4"]) -> Float[Array, "3 3"]:
    e0, ex, ey, ez = e[0], e[1], e[2], e[3]
    return jnp.stack([
        jnp.stack([e0**2 + ex**2 - ey**2 - ez**2, 2*(ex*ey - e0*ez), 2*(ex*ez + e0*ey)], axis=-1),
        jnp.stack([2*(ex*ey + e0*ez), e0**2 - ex**2 + ey**2 - ez**2, 2*(ey*ez - e0*ex)], axis=-1),
        jnp.stack([2*(ex*ez - e0*ey), 2*(ey*ez + e0*ex), e0**2 - ex**2 - ey**2 + ez**2], axis=-1),
    ], axis=-2)


def quat_mul(a: Float[Array, "4"], b: Float[Array, "4"]) -> Float[Array, "4"]:
    """Hamilton product of two scalar-first quaternions."""
    a0, ax, ay, az = a[0], a[1], a[2], a[3]
    b0, bx, by, bz = b[0], b[1], b[2], b[3]
    return jnp.stack([
        a0*b0 - ax*bx - ay*by - az*bz,
        a0*bx + ax*b0 + ay*bz - az*by,
        a0*by - ax*bz + ay*b0 + az*bx,
        a0*bz + ax*by - ay*bx + az*b0,
    ])


def euler_to_quat(
    yaw: Float[Array, ""],
    pitch: Float[Array, ""],
    roll: Float[Array, ""],
) -> Float[Array, "4"]:
    """Convert 3-2-1 (yaw-pitch-roll) Euler angles in radians to a quaternion."""
    y, p, r = 0.5 * yaw, 0.5 * pitch, 0.5 * roll
    cy, sy = jnp.cos(y), jnp.sin(y)
    cp, sp = jnp.cos(p), jnp.sin(p)
    cr, sr = jnp.cos(r), jnp.sin(r)
    return jnp.stack([
        cr*cp*cy + sr*sp*sy,
        sr*cp*cy - cr*sp*sy,
        cr*sp*cy + sr*cp*sy,
        cr*cp*sy - sr*sp*cy,
    ])


def normalize(e: Float[Array, "4"]) -> Float[Array, "4"]:
    return e / jnp.linalg.norm(e, axis=-1, keepdims=True)
