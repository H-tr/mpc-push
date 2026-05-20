"""Unit tests for the pusher primitive decoder."""
import jax, jax.numpy as jnp
import numpy as np

from model_push.physics.pusher_primitive import (
    PrimitiveConfig, decode_primitive, quat_to_yaw
)


def _make_box_polygon():
    # A simple 4-side square polygon at +-0.05.
    p = jnp.array([
        [0.05, 0.0], [0.0, 0.05], [-0.05, 0.0], [0.0, -0.05],
    ])
    n = jnp.array([
        [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0],
    ])
    # Normalize
    n = n / jnp.linalg.norm(n, axis=1, keepdims=True)
    return p, n


def test_primitive_shape_and_phases():
    cfg = PrimitiveConfig()
    p, n = _make_box_polygon()
    action = jnp.array([0.0, 0.0, 0.02])  # s=0, theta=0, d=2cm
    obj_xy = jnp.zeros(2)
    obj_yaw = jnp.array(0.0)
    wp = decode_primitive(action, obj_xy, obj_yaw, p, n, cfg)
    assert wp.shape == (cfg.total_steps, 3)
    # First waypoint should be near safe_z
    assert wp[0, 2] > cfg.push_z
    # Last waypoint should be back near safe_z
    assert wp[-1, 2] > cfg.push_z
    # Mid-push should be at push_z
    mid = cfg.T_lower + cfg.T_push // 2
    assert abs(float(wp[mid, 2]) - cfg.push_z) < 1e-5


def test_primitive_object_frame_invariance():
    """Object-frame action must give world waypoints that rotate with object yaw."""
    cfg = PrimitiveConfig()
    p, n = _make_box_polygon()
    action = jnp.array([0.0, 0.0, 0.01])  # any action
    wp0 = decode_primitive(action, jnp.zeros(2), jnp.array(0.0), p, n, cfg)
    yaw1 = jnp.pi / 2
    wp1 = decode_primitive(action, jnp.zeros(2), jnp.array(yaw1), p, n, cfg)
    # The xy waypoints at yaw=pi/2 should be the yaw=0 waypoints rotated by yaw1
    c, s = float(jnp.cos(yaw1)), float(jnp.sin(yaw1))
    R = np.array([[c, -s], [s, c]])
    expected_xy = (R @ np.array(wp0[:, :2]).T).T
    assert np.allclose(np.array(wp1[:, :2]), expected_xy, atol=1e-5), \
        f"max err: {np.max(np.abs(np.array(wp1[:, :2]) - expected_xy))}"
    # z components should be identical
    assert np.allclose(np.array(wp0[:, 2]), np.array(wp1[:, 2]), atol=1e-6)


def test_primitive_translation_invariance():
    """Translating the object should translate world waypoints by the same amount."""
    cfg = PrimitiveConfig()
    p, n = _make_box_polygon()
    action = jnp.array([0.3, 0.0, 0.01])
    wp0 = decode_primitive(action, jnp.zeros(2), jnp.array(0.0), p, n, cfg)
    delta = jnp.array([0.3, -0.2])
    wp1 = decode_primitive(action, delta, jnp.array(0.0), p, n, cfg)
    assert np.allclose(np.array(wp1[:, :2]), np.array(wp0[:, :2]) + np.array(delta),
                       atol=1e-6)


def test_quat_to_yaw():
    # Identity quat -> yaw=0
    assert abs(float(quat_to_yaw(jnp.array([1.0, 0, 0, 0])))) < 1e-6
    # 90° about z
    q = jnp.array([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])
    assert abs(float(quat_to_yaw(q)) - np.pi / 2) < 1e-5
