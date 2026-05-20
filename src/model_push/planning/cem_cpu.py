"""Pure-numpy CEM optimizer using CPU MuJoCo rollouts.

Drop-in alternative to planning/cem.py that doesn't go through JAX/MJX at
all. Use this when the MJX rollout gives degenerate physics (e.g. raw YCB
collision meshes that trigger MJX's coplanar-face bug).

The algorithm is identical to cem.py — uniform initial iter, elite Gaussian
refit subsequent iters, running best tracker — just running in pure Python on
the CPU thread-pool rollout.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import NamedTuple

import mujoco
import numpy as np

from ..physics.cpu_rollout import CpuBatchRollout
from ..physics.pusher_primitive import PrimitiveConfig
from .cem import CemConfig


def _yaw_from_quat_np(q: np.ndarray) -> float:
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def _trajectory_cost_np(qpos_seq: np.ndarray, action: np.ndarray,
                         goal_xy: np.ndarray, goal_yaw: float,
                         z_settled: float,
                         w_pos: float, w_pos_terminal: float,
                         w_yaw: float, w_yaw_terminal: float,
                         w_tipping: float, w_z: float, z_max_extra: float,
                         w_workspace: float, workspace_radius: float,
                         w_d_reg: float, w_blowup: float) -> float:
    """Numpy mirror of planning.cost.trajectory_cost.

    qpos_seq: (T, 7) — object qpos snapshots (here T=2: start + after-push)
    action: (3,)
    """
    if np.isnan(qpos_seq).any() or np.abs(qpos_seq[:, :2]).max() > 5.0 \
            or np.abs(qpos_seq[:, 2]).max() > 5.0:
        return w_blowup
    xy = qpos_seq[:, :2]
    z = qpos_seq[:, 2]
    quat = qpos_seq[:, 3:7]
    yaw = np.array([_yaw_from_quat_np(quat[i]) for i in range(qpos_seq.shape[0])])

    pos_err = np.linalg.norm(xy - goal_xy[None, :], axis=1)
    pos_cost = w_pos * pos_err[1:].mean() + w_pos_terminal * pos_err[-1] ** 2

    yerr = 1.0 - np.cos(yaw - goal_yaw)
    yaw_cost = w_yaw * yerr[1:].mean() + w_yaw_terminal * yerr[-1]

    # Tipping: 1 - (body-frame z-axis ⋅ world z-axis)
    bz_world_z = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    tip = np.clip(1.0 - bz_world_z, 0.0, 2.0)
    tip_cost = w_tipping * tip[1:].mean()

    z_excess = np.clip(z - (z_settled + z_max_extra), 0.0, None)
    z_cost = w_z * (z_excess ** 2).mean()

    out = np.clip(np.linalg.norm(xy, axis=1) - workspace_radius, 0.0, None)
    ws_cost = w_workspace * (out ** 2).mean()

    # action is shape (H, 3) — the action_seq for this trajectory
    d_cost = w_d_reg * (action[:, 2] ** 2).mean()

    return float(pos_cost + yaw_cost + tip_cost + z_cost + ws_cost + d_cost)


def _batched_cost_np(qpos_batch: np.ndarray, action_batch: np.ndarray,
                     goal_xy: np.ndarray, goal_yaw: float,
                     cost_cfg) -> np.ndarray:
    K = qpos_batch.shape[0]
    return np.array([
        _trajectory_cost_np(
            qpos_batch[k], action_batch[k], goal_xy, goal_yaw,
            cost_cfg.z_settled,
            cost_cfg.w_pos, cost_cfg.w_pos_terminal,
            cost_cfg.w_yaw, cost_cfg.w_yaw_terminal,
            cost_cfg.w_tipping, cost_cfg.w_z, cost_cfg.z_max_extra,
            cost_cfg.w_workspace, cost_cfg.workspace_radius,
            cost_cfg.w_d_reg, cost_cfg.w_blowup,
        )
        for k in range(K)
    ])


@dataclass
class CemCpuInfo:
    best_action: np.ndarray   # (3,)
    best_cost: float
    best_qpos_seq: np.ndarray  # (2, 7) start + after-push
    cost_history: np.ndarray   # (N_iter,) running-best cost per iter
    iter_wall_times: np.ndarray  # (N_iter,)


def cem_cpu_single_push(mj_model: mujoco.MjModel,
                         init_data: mujoco.MjData,
                         poly_xy: np.ndarray, poly_n: np.ndarray,
                         prim_cfg: PrimitiveConfig,
                         mocap_id: int, object_qpos_adr: int,
                         goal_xy: np.ndarray, goal_yaw: float, cost_cfg,
                         cem_cfg: CemConfig, seed: int = 0,
                         nthread: int = 16) -> CemCpuInfo:
    """Run CEM for one push primitive using CPU MuJoCo rollouts."""
    import time as _time
    rng = np.random.default_rng(seed)
    pool = CpuBatchRollout(mj_model, nthread=nthread)
    K = cem_cfg.K
    n_elite = max(2, int(K * cem_cfg.elite_frac))
    n_uniform = max(1, int(K * cem_cfg.uniform_mix))
    min_std = np.array([cem_cfg.min_std_s, cem_cfg.min_std_theta, cem_cfg.min_std_d])

    mean = np.array([(cem_cfg.s_low + cem_cfg.s_high) / 2,
                     (cem_cfg.theta_low + cem_cfg.theta_high) / 2,
                     (cem_cfg.d_low + cem_cfg.d_high) / 2])
    std = np.array([(cem_cfg.s_high - cem_cfg.s_low) / 2,
                    (cem_cfg.theta_high - cem_cfg.theta_low) / 2,
                    (cem_cfg.d_high - cem_cfg.d_low) / 2])

    best_action = mean.copy()
    best_cost = float("inf")
    best_qpos = np.zeros((2, 7))
    cost_history = np.zeros(cem_cfg.N_iter)
    wall_times = np.zeros(cem_cfg.N_iter)

    try:
        for it in range(cem_cfg.N_iter):
            t0 = _time.time()
            if it == 0:
                # Pure uniform sampling — no prior
                s = rng.uniform(cem_cfg.s_low, cem_cfg.s_high, K)
                th = rng.uniform(cem_cfg.theta_low, cem_cfg.theta_high, K)
                d = rng.uniform(cem_cfg.d_low, cem_cfg.d_high, K)
                actions = np.stack([s, th, d], axis=1)
            else:
                # Mix uniform + Gaussian around elite-refit mean
                s_u = rng.uniform(cem_cfg.s_low, cem_cfg.s_high, n_uniform)
                th_u = rng.uniform(cem_cfg.theta_low, cem_cfg.theta_high, n_uniform)
                d_u = rng.uniform(cem_cfg.d_low, cem_cfg.d_high, n_uniform)
                uni = np.stack([s_u, th_u, d_u], axis=1)
                n_g = K - n_uniform
                gauss = mean + std * rng.standard_normal((n_g, 3))
                gauss = np.clip(gauss,
                                [cem_cfg.s_low, cem_cfg.theta_low, cem_cfg.d_low],
                                [cem_cfg.s_high, cem_cfg.theta_high, cem_cfg.d_high])
                actions = np.concatenate([uni, gauss], axis=0)

            # Run all K rollouts in parallel on CPU
            qpos_batch = pool.batched_rollout_h1(
                init_data, actions, poly_xy, poly_n, prim_cfg,
                mocap_id, object_qpos_adr
            )  # (K, 2, 7)

            # Cost (single-threaded numpy — small compared to rollout)
            action_seq_batch = actions[:, None, :]
            costs = _batched_cost_np(qpos_batch, action_seq_batch, goal_xy, goal_yaw, cost_cfg)

            # Update running best
            argmin = int(np.argmin(costs))
            if costs[argmin] < best_cost:
                best_cost = float(costs[argmin])
                best_action = actions[argmin].copy()
                best_qpos = qpos_batch[argmin].copy()

            # Elite refit
            elite_idx = np.argsort(costs)[:n_elite]
            elites = actions[elite_idx]
            mean = elites.mean(0)
            std = np.maximum(elites.std(0), min_std)

            cost_history[it] = best_cost
            wall_times[it] = _time.time() - t0
    finally:
        pool.shutdown()

    return CemCpuInfo(
        best_action=best_action,
        best_cost=best_cost,
        best_qpos_seq=best_qpos,
        cost_history=cost_history,
        iter_wall_times=wall_times,
    )
