"""Execute a single push primitive in native (CPU) MuJoCo, capturing every
physics substep for visualization. This is what a "real robot" would do; the
MJX rollout is the planner's predictive model."""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np
import mujoco

from .pusher_primitive import PrimitiveConfig


def _quat_to_yaw_np(q):
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def _interp_polygon_np(s, poly_xy, poly_n):
    N = poly_xy.shape[0]
    s_mod = s % 1.0
    scaled = s_mod * N
    i = int(np.floor(scaled)) % N
    t = scaled - np.floor(scaled)
    j = (i + 1) % N
    p = (1 - t) * poly_xy[i] + t * poly_xy[j]
    nn = (1 - t) * poly_n[i] + t * poly_n[j]
    nn = nn / max(np.linalg.norm(nn), 1e-9)
    return p, nn


def _rot2d_np(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def decode_primitive_np(action, obj_xy, obj_yaw, poly_xy, poly_n, cfg: PrimitiveConfig):
    """Numpy mirror of decode_primitive. Returns (T_total, 3)."""
    s, theta, d = float(action[0]), float(action[1]), float(action[2])
    d = float(np.clip(d, 0.0, cfg.d_max))
    theta = float(np.clip(theta, -np.pi / 2 + 1e-3, np.pi / 2 - 1e-3))
    contact_obj, outward_obj = _interp_polygon_np(s, poly_xy, poly_n)
    inward_obj = -outward_obj
    R_th = _rot2d_np(theta)
    push_dir_obj = R_th @ inward_obj
    push_dir_obj = push_dir_obj / max(np.linalg.norm(push_dir_obj), 1e-9)
    R_yaw = _rot2d_np(obj_yaw)
    contact_world = R_yaw @ contact_obj + obj_xy
    push_dir_world = R_yaw @ push_dir_obj
    sphere_first_contact_xy = contact_world - cfg.sphere_radius * push_dir_world
    end_xy = sphere_first_contact_xy + d * push_dir_world
    approach_xy = sphere_first_contact_xy - cfg.approach_distance * push_dir_world
    T_l, T_p, T_li = cfg.T_lower, cfg.T_push, cfg.T_lift
    safe_z, push_z = cfg.safe_z, cfg.push_z
    # Phase 1
    frac_l = (np.arange(T_l) + 1.0) / T_l
    wp1 = np.column_stack([
        np.full(T_l, approach_xy[0]),
        np.full(T_l, approach_xy[1]),
        safe_z + (push_z - safe_z) * frac_l,
    ])
    # Phase 2
    frac_p = (np.arange(T_p) + 1.0) / T_p
    wp2 = np.column_stack([
        approach_xy[0] + frac_p * (end_xy[0] - approach_xy[0]),
        approach_xy[1] + frac_p * (end_xy[1] - approach_xy[1]),
        np.full(T_p, push_z),
    ])
    # Phase 3
    frac_li = (np.arange(T_li) + 1.0) / T_li
    wp3 = np.column_stack([
        np.full(T_li, end_xy[0]),
        np.full(T_li, end_xy[1]),
        push_z + (safe_z - push_z) * frac_li,
    ])
    return np.concatenate([wp1, wp2, wp3], axis=0), (
        contact_world, push_dir_world, d
    )


@dataclass
class ExecutionRecord:
    qpos_seq: np.ndarray   # (T, nq) — every substep's full qpos
    mocap_seq: np.ndarray  # (T, nmocap, 3)
    contact_world: np.ndarray  # (2,) — chosen contact in world xy
    push_dir_world: np.ndarray  # (2,)
    d: float


def execute_primitive(mj_model: mujoco.MjModel, mj_data: mujoco.MjData,
                      action: np.ndarray, poly_xy: np.ndarray, poly_n: np.ndarray,
                      prim_cfg: PrimitiveConfig, mocap_id: int,
                      object_qpos_adr: int) -> ExecutionRecord:
    """Run one push primitive in native MuJoCo, recording every substep."""
    obj_xy = mj_data.qpos[object_qpos_adr : object_qpos_adr + 2].copy()
    obj_quat = mj_data.qpos[object_qpos_adr + 3 : object_qpos_adr + 7].copy()
    obj_yaw = _quat_to_yaw_np(obj_quat)
    mocap_traj, (contact_world, push_dir_world, d_clipped) = decode_primitive_np(
        action, obj_xy, obj_yaw, poly_xy, poly_n, prim_cfg
    )
    T = mocap_traj.shape[0]
    qpos_hist = np.zeros((T, mj_model.nq))
    mocap_hist = np.zeros((T, mj_model.nmocap, 3))
    for i in range(T):
        mj_data.mocap_pos[mocap_id] = mocap_traj[i]
        mujoco.mj_step(mj_model, mj_data)
        qpos_hist[i] = mj_data.qpos.copy()
        mocap_hist[i] = mj_data.mocap_pos.copy()
    return ExecutionRecord(
        qpos_seq=qpos_hist, mocap_seq=mocap_hist,
        contact_world=contact_world, push_dir_world=push_dir_world, d=float(d_clipped)
    )
