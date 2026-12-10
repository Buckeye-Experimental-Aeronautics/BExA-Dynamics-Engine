import jax
import math
import jax.numpy as jnp
from jaxtyping import Array, Float

@jax.jit
def quat_to_dcm(e: Float[Array, "*batch 4"]) -> Float[Array, "*batch 3 3"]:
    e0 = e[0]
    ex = e[1]
    ey = e[2]
    ez = e[3]

    # jnp.stack lets us put the output where we want, which lets us put batch first
    # letting us use jax.vmap!
    return jnp.stack([
        jnp.stack([e0**2 + ex**2 - ey**2 - ez**2, 2*(ex*ey - e0*ez), 2*(ex*ez + e0*ey)], axis=-1),
        jnp.stack([2*(ex*ey + e0*ez), e0**2 - ex**2 + ey**2 - ez**2, 2*(ey*ez - e0*ex)], axis=-1),
        jnp.stack([2*(ex*ez - e0*ey), 2*(ey*ez + e0*ex), e0**2 - ex**2 - ey**2 + ez**2], axis=-1)
    ], axis=-2)


@jax.jit
def quat_to_euler(e: Float[Array, "*batch 4"]) -> Float[Array, "*batch 3"]:
    e0 = e[0]
    ex = e[1]
    ey = e[2]
    ez = e[3]

    return jnp.stack([
        jnp.atan2(2*(e0*ex + ey*ez), (e0**2 + ez**2 - ex**2 - ey**2)),
        jnp.asin(2*(e0*ey - ex*ez)),
        jnp.atan2(2*(e0*ez + ex*ey), (e0**2 + ex**2 - ey**2 - ez**2)),
    ], axis=-1)

@jax.jit
def normalize(e: Float[Array, "*batch 4"]) -> Float[Array, "*batch 4"]:
    magnitude = math.sqrt(e[0]**2 + e[1]**2 + e[2]**2 + e[3]**2)
    return e / magnitude
