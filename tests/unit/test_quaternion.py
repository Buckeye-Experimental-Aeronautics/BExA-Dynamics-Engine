"""Quaternion helper tests."""

import jax.numpy as jnp
import numpy as np

from sim.physics import euler_to_quat, quat_mul, quat_to_dcm


def test_quat_mul_matches_dcm_composition():
    q1 = euler_to_quat(0.3, -0.2, 0.5)
    q2 = euler_to_quat(-0.4, 0.1, 0.7)

    product_dcm = np.asarray(quat_to_dcm(quat_mul(q1, q2)))
    expected_dcm = np.asarray(quat_to_dcm(q1)) @ np.asarray(quat_to_dcm(q2))

    np.testing.assert_allclose(product_dcm, expected_dcm, atol=1e-6)


def test_euler_to_quat_known_rotation():
    quat = euler_to_quat(jnp.pi / 2, 0.0, 0.0)

    np.testing.assert_allclose(
        np.asarray(quat),
        [np.sqrt(2.0) / 2.0, 0.0, 0.0, np.sqrt(2.0) / 2.0],
        atol=1e-6,
    )
    rotated = np.asarray(quat_to_dcm(quat) @ jnp.array([1.0, 0.0, 0.0]))
    np.testing.assert_allclose(rotated, [0.0, 1.0, 0.0], atol=1e-6)
