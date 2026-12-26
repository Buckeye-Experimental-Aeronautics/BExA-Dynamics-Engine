"""Falling-ball proof of concept for the RK4 solver and 6DOF blocks.

Convention follows the existing physics code: NED inertial frame with positive
p_d downward, body-frame velocity/angular rates, scalar-first quaternion.
"""

import jax.numpy as jnp

from sim import Sim, State
from sim.physics import gravity, rigid_body

G = 9.81
DT = 0.01
TICKS = 100
T = DT * TICKS
RTOL = 1e-5
ATOL = 1e-5


def _initial_state():
    return State(
        p_i=jnp.zeros(3),
        v_b=jnp.zeros(3),
        w_b=jnp.zeros(3),
        e_bi=jnp.array([1.0, 0.0, 0.0, 0.0]),
    )


def test_falling_ball_matches_analytic_solution():
    state0 = _initial_state()
    params = {
        "mass": jnp.array(1.0),
        "J_b": jnp.eye(3),
        "gravity_accel": jnp.array(G),
    }
    sim = Sim(
        state0,
        [gravity, rigid_body],
        params=params,
        end=TICKS,
        dt=DT,
        name="falling_ball",
    )

    plan = sim.plan()
    assert plan.valid
    assert plan.issues == ()
    assert [(n.name, n.layer) for n in plan.blocks] == [
        ("gravity", 0),
        ("rigid_body", 1),
    ]
    assert [(e.source, e.target, e.signal) for e in plan.edges] == [
        ("gravity", "rigid_body", "f_b"),
        ("gravity", "rigid_body", "m_b"),
    ]
    assert plan.external == ("J_b", "gravity_accel", "mass")

    final, history = sim.run(record=True)
    assert history.p_i.shape == (TICKS, 3)
    assert history.v_b.shape == (TICKS, 3)
    assert history.w_b.shape == (TICKS, 3)
    assert history.e_bi.shape == (TICKS, 4)

    t = DT * jnp.arange(1, TICKS + 1)
    expected_p_d = 0.5 * G * t**2
    expected_v_z = G * t

    assert jnp.allclose(history.p_i[:, 2], expected_p_d, rtol=RTOL, atol=ATOL)
    assert jnp.allclose(history.v_b[:, 2], expected_v_z, rtol=RTOL, atol=ATOL)
    assert jnp.allclose(history.p_i[:, :2], 0.0, atol=1e-7)
    assert jnp.allclose(history.v_b[:, :2], 0.0, atol=1e-7)
    assert jnp.allclose(history.w_b, 0.0, atol=1e-7)

    expected_quat = jnp.broadcast_to(
        jnp.array([1.0, 0.0, 0.0, 0.0]), history.e_bi.shape
    )
    assert jnp.allclose(history.e_bi, expected_quat, atol=1e-7)
    assert jnp.allclose(jnp.linalg.norm(history.e_bi, axis=-1), 1.0, rtol=1e-5, atol=1e-5)

    for field in ("p_i", "v_b", "w_b", "e_bi"):
        assert jnp.allclose(getattr(final, field), getattr(history, field)[-1], rtol=RTOL, atol=ATOL)

    # Gravity force and rigid-body inertia both scale with mass, so the
    # acceleration (and therefore the trajectory) must be mass-independent.
    heavy_params = {**params, "mass": jnp.array(2.5)}
    final_heavy = sim.run(params=heavy_params)
    assert jnp.allclose(final_heavy.p_i, final.p_i, rtol=RTOL, atol=ATOL)
    assert jnp.allclose(final_heavy.v_b, final.v_b, rtol=RTOL, atol=ATOL)
