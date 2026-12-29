"""NASA NESC 2015 Atmospheric Case 02 tumbling-brick model.

The harness is flat-Earth, so this model uses constant NED gravity. NASA's
Case 02 is dragless with no aerodynamic moments, so its rotational dynamics
are torque-free and can be compared independently of the Earth model.
"""

from __future__ import annotations

import jax.numpy as jnp

from sim import State

FT_TO_M = 0.3048
SLUG_TO_KG = 14.593902937206365
SLUG_FT2_TO_KG_M2 = SLUG_TO_KG * FT_TO_M**2

# NASA NESC 2015 brick mass properties.
MASS = 0.155404754 * SLUG_TO_KG
INERTIA = jnp.diag(
    jnp.array([0.001894220, 0.006211019, 0.007194665]) * SLUG_FT2_TO_KG_M2
)

INITIAL_ALTITUDE = 30_000.0 * FT_TO_M
GRAVITY_ACCEL = 9.80665

# Body-axis rates relative to the Earth-inertial frame. NASA's Case 02 page
# lists [9.995821927, 20, 30] deg/s relative to the local frame; the reference
# CSV reports bodyAngularRateWrtEi, whose initial values are [10, 20, 30].
INITIAL_BODY_RATES = jnp.deg2rad(jnp.array([10.0, 20.0, 30.0]))

INITIAL_STATE = State(
    p_i=jnp.array([0.0, 0.0, -INITIAL_ALTITUDE]),
    v_b=jnp.zeros(3),
    w_b=INITIAL_BODY_RATES,
    e_bi=jnp.array([1.0, 0.0, 0.0, 0.0]),
)

PARAMS = {
    "mass": jnp.array(MASS),
    "J_b": INERTIA,
    "gravity_accel": jnp.array(GRAVITY_ACCEL),
}
