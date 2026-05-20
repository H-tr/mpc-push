"""MuJoCo + MJX model compilation and index discovery."""
from __future__ import annotations
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import mujoco
import mujoco.mjx as mjx
import numpy as np


@dataclass(frozen=True)
class WorldHandles:
    """Bundles the native model, MJX model, MJX template data, and index info
    needed to build/observe MJX rollouts. Pytree-incompatible — keep on host.

    mjx_model and mjx_data_template are device arrays / pytrees that get
    referenced by rollout functions.
    """
    mj_model: mujoco.MjModel
    mjx_model: mjx.Model
    mjx_data_template: mjx.Data  # initial settled data, ready to be batched
    object_qpos_adr: int         # index into qpos where object's freejoint starts (7 dofs)
    object_qvel_adr: int         # index into qvel where object's freejoint starts (6 dofs)
    object_body_id: int
    pusher_body_id: int
    mocap_id: int                # index into mocap_pos
    timestep: float


def build_world(xml: str, settle_steps: int = 200) -> WorldHandles:
    """Compile the XML, settle the scene (let the object fall to rest on the
    table), and return WorldHandles with everything indexed.

    The pusher is placed far from the object so it doesn't interact during
    the settle phase."""
    mj_model = mujoco.MjModel.from_xml_string(xml)
    object_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "object")
    pusher_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "pusher")
    if object_body_id < 0 or pusher_body_id < 0:
        raise RuntimeError("scene must define bodies 'object' and 'pusher'")
    # Object has a freejoint; find its qpos / qvel address.
    object_jnt_id = mj_model.body_jntadr[object_body_id]
    if object_jnt_id < 0 or mj_model.jnt_type[object_jnt_id] != mujoco.mjtJoint.mjJNT_FREE:
        raise RuntimeError("'object' body must have a freejoint as its first joint")
    object_qpos_adr = int(mj_model.jnt_qposadr[object_jnt_id])
    object_qvel_adr = int(mj_model.jnt_dofadr[object_jnt_id])
    # Mocap id of pusher
    mocap_id = int(mj_model.body_mocapid[pusher_body_id])
    if mocap_id < 0:
        raise RuntimeError("'pusher' body must be a mocap body")

    # Settle the scene under gravity (native MuJoCo for setup is fine).
    data = mujoco.MjData(mj_model)
    for _ in range(settle_steps):
        mujoco.mj_step(mj_model, data)

    mjx_model = mjx.put_model(mj_model)
    mjx_data_template = mjx.put_data(mj_model, data)

    return WorldHandles(
        mj_model=mj_model,
        mjx_model=mjx_model,
        mjx_data_template=mjx_data_template,
        object_qpos_adr=object_qpos_adr,
        object_qvel_adr=object_qvel_adr,
        object_body_id=object_body_id,
        pusher_body_id=pusher_body_id,
        mocap_id=mocap_id,
        timestep=float(mj_model.opt.timestep),
    )


def sanity_check_mjx_vs_cpu(handles: WorldHandles, contact_xy: tuple[float, float],
                             push_xy: tuple[float, float], n_steps: int = 100,
                             tol_xy: float = 0.005) -> dict:
    """Run one canned push (linear mocap motion through contact_xy then
    push_xy at push_z=0.025) in both CPU MuJoCo and MJX, compare final object
    qpos[:2]. Print a warning if the disagreement exceeds tol_xy (m).

    This catches the MJX degenerate-mesh-contact bug at scene-build time
    instead of after a wasted CEM run."""
    push_z = 0.025
    half = n_steps // 2
    mocap_traj = np.zeros((n_steps, 3), dtype=np.float64)
    # Phase 1: approach contact point from a safe height
    mocap_traj[:half, 0] = np.linspace(contact_xy[0], contact_xy[0], half)
    mocap_traj[:half, 1] = np.linspace(contact_xy[1], contact_xy[1], half)
    mocap_traj[:half, 2] = np.linspace(0.20, push_z, half)
    # Phase 2: push linearly to push_xy
    mocap_traj[half:, 0] = np.linspace(contact_xy[0], push_xy[0], n_steps - half)
    mocap_traj[half:, 1] = np.linspace(contact_xy[1], push_xy[1], n_steps - half)
    mocap_traj[half:, 2] = push_z

    # CPU rollout
    mj = handles.mj_model
    d = mujoco.MjData(mj)
    d.qpos[:] = np.array(handles.mjx_data_template.qpos)
    d.qvel[:] = np.array(handles.mjx_data_template.qvel)
    d.mocap_pos[:] = np.array(handles.mjx_data_template.mocap_pos)
    mujoco.mj_forward(mj, d)
    for i in range(n_steps):
        d.mocap_pos[handles.mocap_id] = mocap_traj[i]
        mujoco.mj_step(mj, d)
    cpu_final = d.qpos[handles.object_qpos_adr : handles.object_qpos_adr + 7].copy()

    # MJX rollout — small jitted function
    @jax.jit
    def mjx_roll(mjd, traj):
        def body(mjd, mocap):
            mjd = mjd.replace(mocap_pos=mjd.mocap_pos.at[handles.mocap_id].set(mocap))
            return mjx.step(handles.mjx_model, mjd), None
        mjd, _ = jax.lax.scan(body, mjd, traj)
        return mjd
    mjd_out = mjx_roll(handles.mjx_data_template, jnp.asarray(mocap_traj))
    mjx_final = np.array(mjd_out.qpos[handles.object_qpos_adr : handles.object_qpos_adr + 7])

    xy_gap = float(np.linalg.norm(cpu_final[:2] - mjx_final[:2]))
    z_gap = float(abs(cpu_final[2] - mjx_final[2]))
    result = {
        "cpu_final_xy": cpu_final[:2].tolist(),
        "mjx_final_xy": mjx_final[:2].tolist(),
        "xy_gap_m": xy_gap,
        "z_gap_m": z_gap,
        "ok": xy_gap < tol_xy,
    }
    if not result["ok"]:
        print(f"  WARNING: MJX vs CPU disagreement on canned push: "
              f"xy_gap={xy_gap*1000:.1f} mm (tol {tol_xy*1000:.0f} mm). "
              f"CPU final xy=({cpu_final[0]:+.4f},{cpu_final[1]:+.4f}) vs "
              f"MJX ({mjx_final[0]:+.4f},{mjx_final[1]:+.4f}). "
              f"Likely cause: MJX degenerate contact on raw collision mesh. "
              f"Try convex_hull_collision=True in build_scene_xml.")
    else:
        print(f"  MJX-CPU sanity OK: xy_gap={xy_gap*1000:.2f} mm "
              f"(CPU pushed object by {np.linalg.norm(cpu_final[:2]):.4f} m, "
              f"MJX by {np.linalg.norm(mjx_final[:2]):.4f} m)")
    return result
