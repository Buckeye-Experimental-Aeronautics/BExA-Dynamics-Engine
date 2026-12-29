"""NASA NESC 2015 Atmospheric Case 02 tumbling-brick verification.

Compares the flat-Earth harness against NASA's dragless, undamped tumbling
brick check-case. Rotational dynamics are torque-free, so they are independent
of the Earth/atmosphere model; translational consistency is checked against
the flat-Earth constant-gravity analytic solution instead of NASA's rotating
WGS-84 trajectory.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from sim import Sim
from sim.physics import gravity, rigid_body

from model import (
    GRAVITY_ACCEL,
    INITIAL_ALTITUDE,
    INITIAL_STATE,
    INERTIA,
    PARAMS,
)

DT = 0.01
TICKS = 3000
REFERENCE_PATH = Path(__file__).parent / "reference" / "atmos_02_sim_01.csv"
EARTH_ROTATION_RATE = 7.2921150e-5  # WGS-84 rad/s


def _load_reference():
    with REFERENCE_PATH.open(newline="", encoding="utf-8") as fh:
        rows = list(
            csv.DictReader(line for line in fh if not line.startswith("#"))
        )
    times = np.array([float(row["time"]) for row in rows])
    body_rates = np.array(
        [
            [
                float(row["roll_rate_deg_s"]),
                float(row["pitch_rate_deg_s"]),
                float(row["yaw_rate_deg_s"]),
            ]
            for row in rows
        ]
    )
    euler = np.array(
        [
            [
                float(row["euler_yaw_deg"]),
                float(row["euler_pitch_deg"]),
                float(row["euler_roll_deg"]),
            ]
            for row in rows
        ]
    )
    return times, body_rates, euler


def _quat_from_euler_321(yaw: float, pitch: float, roll: float) -> np.ndarray:
    y, p, r = np.deg2rad([yaw, pitch, roll]) / 2.0
    cy, sy = np.cos(y), np.sin(y)
    cp, sp = np.cos(p), np.sin(p)
    cr, sr = np.cos(r), np.sin(r)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
    )


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a0, ax, ay, az = a
    b0, bx, by, bz = b
    return np.array(
        [
            a0 * b0 - ax * bx - ay * by - az * bz,
            a0 * bx + ax * b0 + ay * bz - az * by,
            a0 * by - ax * bz + ay * b0 + az * bx,
            a0 * bz + ax * by - ay * bx + az * b0,
        ]
    )


@pytest.fixture(scope="module")
def simulation():
    sim = Sim(
        INITIAL_STATE,
        [gravity, rigid_body],
        params=PARAMS,
        end=TICKS,
        dt=DT,
        name="nasa_case02_brick",
    )
    final, history = sim.run(record=True)
    return sim, final, history


def _history_indices(times: np.ndarray) -> np.ndarray:
    indices = np.rint(times / DT).astype(int) - 1
    assert np.allclose(times, (indices + 1) * DT, atol=1e-9)
    return indices


def test_case02_plan_is_valid(simulation):
    sim, _, _ = simulation
    plan = sim.plan()
    assert plan.valid
    assert plan.errors == ()
    assert tuple(node.name for node in plan.blocks) == ("gravity", "rigid_body")


def test_case02_body_rates_match_nasa_reference(simulation):
    _, _, history = simulation
    times, reference_rates, _ = _load_reference()
    mask = times >= DT
    indices = _history_indices(times[mask])
    body_rates = np.rad2deg(np.asarray(history.w_b)[indices])

    # Tolerance covers the spread between NASA's participating tools plus
    # float32 RK4 error.
    np.testing.assert_allclose(
        body_rates,
        reference_rates[mask],
        rtol=0.0,
        atol=0.01,
    )


def test_case02_attitude_matches_nasa_reference(simulation):
    _, _, history = simulation
    times, _, reference_euler = _load_reference()
    mask = times >= DT
    indices = _history_indices(times[mask])
    quaternions = np.asarray(history.e_bi)[indices]

    errors_deg = []
    for time, euler, actual_quat in zip(
        times[mask], reference_euler[mask], quaternions
    ):
        # NASA's Euler angles are body-relative-to-NED. In the flat-Earth
        # harness, the inertial frame is fixed at t=0; NED rotates about the
        # north axis at Earth's rate relative to that frame.
        q_ned = _quat_from_euler_321(*euler)
        half_angle = 0.5 * EARTH_ROTATION_RATE * time
        q_earth = np.array([np.cos(half_angle), np.sin(half_angle), 0.0, 0.0])
        expected_quat = _quat_mul(q_earth, q_ned)

        dot = np.clip(abs(np.dot(expected_quat, actual_quat)), 0.0, 1.0)
        errors_deg.append(np.rad2deg(2.0 * np.arccos(dot)))

    assert max(errors_deg) < 0.25


def test_case02_conserves_rotational_invariants(simulation):
    _, _, history = simulation
    omega = np.asarray(history.w_b)
    inertia = np.asarray(INERTIA)
    quaternions = np.asarray(history.e_bi)

    kinetic_energy = 0.5 * np.einsum("ni,ij,nj->n", omega, inertia, omega)
    angular_momentum = np.einsum("ij,nj->ni", inertia, omega)
    momentum_magnitude = np.linalg.norm(angular_momentum, axis=1)

    energy_drift = (kinetic_energy.max() - kinetic_energy.min()) / kinetic_energy[0]
    momentum_drift = (
        momentum_magnitude.max() - momentum_magnitude.min()
    ) / momentum_magnitude[0]
    norm_error = np.max(np.abs(np.linalg.norm(quaternions, axis=1) - 1.0))

    assert energy_drift < 1e-4
    assert momentum_drift < 1e-4
    assert norm_error < 1e-5


def test_case02_flat_earth_free_fall(simulation):
    _, _, history = simulation
    times = DT * np.arange(1, TICKS + 1)
    positions = np.asarray(history.p_i)

    expected_down = -INITIAL_ALTITUDE + 0.5 * GRAVITY_ACCEL * times**2
    assert np.max(np.abs(positions[:, 2] - expected_down)) < 0.1
    assert np.max(np.abs(positions[:, :2])) < 0.05
