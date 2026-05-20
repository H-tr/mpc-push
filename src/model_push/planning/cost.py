"""SE(2) goal cost over a rollout trajectory.

The rollout returns object qpos of shape (H+1, 7) = (xyz + wxyz). The cost
projects to SE(2): xy distance + yaw error, with auxiliary terms penalizing:
- tipping (z far from resting height; |cos(roll)|+|cos(pitch)| large)
- catastrophic blowups (object xy moved more than per-step bound)
- workspace exit
- push-distance regularization (prefer shorter pushes when ties)
"""
from __future__ import annotations
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from ..physics.pusher_primitive import quat_to_yaw


@dataclass(frozen=True)
class CostConfig:
    w_pos: float = 50.0           # weight on per-step xy distance to goal
    w_pos_terminal: float = 200.0 # extra weight on terminal xy distance
    w_yaw: float = 15.0           # weight on per-step (1 - cos(yaw_err))
    w_yaw_terminal: float = 60.0  # extra terminal
    w_tipping: float = 30.0       # penalty for object leaving upright (large roll/pitch)
    w_z: float = 200.0            # penalty for z above max allowed
    z_settled: float = 0.0        # auto-set at runtime to the settled object z
    z_max_extra: float = 0.03     # m above z_settled before penalty triggers
    w_workspace: float = 200.0    # penalty for leaving workspace radius
    workspace_radius: float = 0.45
    w_d_reg: float = 0.02         # mild push-distance regularizer
    w_blowup: float = 1e4         # huge penalty if rollout diverged (NaN or |xy|>5m)


def _yaw_err(yaw: jax.Array, yaw_goal: float) -> jax.Array:
    """Returns 1 - cos(yaw - yaw_goal). Bounded in [0, 2], smooth, no wrap."""
    return 1.0 - jnp.cos(yaw - yaw_goal)


def _tipping_score(quat: jax.Array) -> jax.Array:
    """For an upright object, the z-axis (in body frame) maps to (0,0,1) in
    world frame. We compute the world-frame z-component of body z-axis; if
    the object stays upright, this is 1; tipped on its side, ~0.
    Return 1 - that, so larger = more tipped."""
    w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    body_z_in_world_z = 1.0 - 2.0 * (x * x + y * y)
    return jnp.clip(1.0 - body_z_in_world_z, 0.0, 2.0)


def trajectory_cost(
    qpos_seq: jax.Array,  # (H+1, 7) — object qpos snapshots
    action_seq: jax.Array,  # (H, 3) — actions used
    goal_xy: jax.Array,  # (2,)
    goal_yaw: jax.Array,  # scalar
    cfg: CostConfig,
) -> jax.Array:
    """Returns scalar trajectory cost."""
    xy = qpos_seq[:, :2]       # (H+1, 2)
    z = qpos_seq[:, 2]         # (H+1,)
    quat = qpos_seq[:, 3:7]    # (H+1, 4)
    yaw = quat_to_yaw(quat)    # (H+1,)

    # Detect divergence: NaN or |xy| > 5m or |z| > 5m. Apply huge cost if so.
    diverged = (
        jnp.isnan(qpos_seq).any() | (jnp.abs(xy).max() > 5.0) | (jnp.abs(z).max() > 5.0)
    )

    # Per-step xy distance, plus extra for terminal step
    pos_err = jnp.linalg.norm(xy - goal_xy[None, :], axis=1)  # (H+1,)
    pos_cost = cfg.w_pos * pos_err[1:].mean() + cfg.w_pos_terminal * pos_err[-1] ** 2

    # Per-step yaw error
    yerr = _yaw_err(yaw, goal_yaw)  # (H+1,)
    yaw_cost = cfg.w_yaw * yerr[1:].mean() + cfg.w_yaw_terminal * yerr[-1]

    # Tipping penalty (sum across timesteps)
    tip = _tipping_score(quat)  # (H+1,)
    tip_cost = cfg.w_tipping * tip[1:].mean()

    # Z penalty: only the excess above z_settled + tolerance
    z_excess = jnp.clip(z - (cfg.z_settled + cfg.z_max_extra), 0.0, None)
    z_cost = cfg.w_z * (z_excess ** 2).mean()

    # Workspace
    out = jnp.clip(jnp.linalg.norm(xy, axis=1) - cfg.workspace_radius, 0.0, None)
    ws_cost = cfg.w_workspace * (out ** 2).mean()

    # Push-distance regularizer (prefer smaller d when otherwise tied)
    d_cost = cfg.w_d_reg * (action_seq[:, 2] ** 2).mean()

    total = pos_cost + yaw_cost + tip_cost + z_cost + ws_cost + d_cost
    total = jnp.where(diverged, cfg.w_blowup, total)
    # Replace NaN explicitly with the divergence cost
    total = jnp.where(jnp.isnan(total), cfg.w_blowup, total)
    return total


def batched_cost(
    qpos_batch: jax.Array,   # (K, H+1, 7)
    action_batch: jax.Array, # (K, H, 3)
    goal_xy: jax.Array,
    goal_yaw: jax.Array,
    cfg: CostConfig,
) -> jax.Array:
    """Returns (K,) cost array."""
    return jax.vmap(trajectory_cost, in_axes=(0, 0, None, None, None))(
        qpos_batch, action_batch, goal_xy, goal_yaw, cfg
    )
