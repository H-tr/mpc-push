"""Unit tests for the trajectory cost."""
import jax, jax.numpy as jnp
import numpy as np

from model_push.planning.cost import CostConfig, trajectory_cost


def _make_qpos_seq(xy_traj, z=0.05, yaw=0.0):
    """Build (T, 7) qpos: xyz + wxyz with given yaw."""
    T = len(xy_traj)
    out = np.zeros((T, 7))
    out[:, 0:2] = xy_traj
    out[:, 2] = z
    out[:, 3] = np.cos(yaw / 2)
    out[:, 6] = np.sin(yaw / 2)
    return jnp.asarray(out, dtype=jnp.float32)


def test_cost_zero_at_goal():
    """If trajectory ends at goal with no tipping, cost should be small."""
    cfg = CostConfig(z_settled=0.05, w_d_reg=0.0)
    goal_xy = jnp.array([0.1, 0.0])
    goal_yaw = jnp.array(0.0)
    # Trajectory of all goal positions
    qpos = _make_qpos_seq(np.tile([0.1, 0.0], (4, 1)), z=0.05, yaw=0.0)
    actions = jnp.zeros((3, 3))
    c = trajectory_cost(qpos, actions, goal_xy, goal_yaw, cfg)
    assert float(c) < 1e-2


def test_cost_increases_with_distance():
    cfg = CostConfig(z_settled=0.05, w_d_reg=0.0)
    goal = jnp.array([0.0, 0.0])
    yaw_goal = jnp.array(0.0)
    actions = jnp.zeros((3, 3))
    c1 = trajectory_cost(_make_qpos_seq(np.tile([0.05, 0], (4, 1)), z=0.05),
                         actions, goal, yaw_goal, cfg)
    c2 = trajectory_cost(_make_qpos_seq(np.tile([0.10, 0], (4, 1)), z=0.05),
                         actions, goal, yaw_goal, cfg)
    c3 = trajectory_cost(_make_qpos_seq(np.tile([0.20, 0], (4, 1)), z=0.05),
                         actions, goal, yaw_goal, cfg)
    assert float(c1) < float(c2) < float(c3)


def test_cost_yaw_symmetric():
    """Cost should be symmetric in yaw error sign."""
    cfg = CostConfig(z_settled=0.05, w_d_reg=0.0)
    goal = jnp.array([0.0, 0.0])
    actions = jnp.zeros((3, 3))
    c_pos = trajectory_cost(_make_qpos_seq(np.zeros((4, 2)), z=0.05, yaw=+0.3),
                            actions, goal, jnp.array(0.0), cfg)
    c_neg = trajectory_cost(_make_qpos_seq(np.zeros((4, 2)), z=0.05, yaw=-0.3),
                            actions, goal, jnp.array(0.0), cfg)
    assert abs(float(c_pos) - float(c_neg)) < 1e-5


def test_cost_nan_handled():
    cfg = CostConfig(z_settled=0.05)
    goal = jnp.array([0.1, 0.0])
    qpos = _make_qpos_seq(np.tile([0.0, 0.0], (4, 1)), z=0.05)
    # Inject NaN
    qpos = qpos.at[2, 0].set(jnp.nan)
    actions = jnp.zeros((3, 3))
    c = trajectory_cost(qpos, actions, goal, jnp.array(0.0), cfg)
    # Should return huge cost, not NaN
    assert jnp.isfinite(c)
    assert float(c) > 1e3
