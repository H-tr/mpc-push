"""Verification: does the rollout actually move the object?

The main scaling diagnostic showed every push produces an identical cost of
4.3729, with d converging to ~0.0003. This either means:
  (a) the rollout truly doesn't move the object when d is small, but should
      when d is large, OR
  (b) the cost is buggy/clipped to a constant, OR
  (c) the rollout itself never moves the object regardless of action.

This script tests by:
  1. Hand-crafting 6 specific actions (large d, various theta/s)
  2. Running each through the rollout and reporting full final pose
  3. Also runs the same actions via the native MuJoCo execute_primitive
     for ground truth comparison.
"""
from __future__ import annotations
from dataclasses import replace

import jax
import jax.numpy as jnp
import mujoco
import mujoco.mjx as mjx
import numpy as np

from model_push.assets.mesh_utils import load_mesh, support_polygon
from model_push.assets.scene_xml import build_scene_xml
from model_push.assets.ycb import load_object
from model_push.config import CLI
from model_push.physics.mjx_world import build_world
from model_push.physics.rollout import make_rollout_fn
from model_push.physics.execute import execute_primitive
from model_push.planning.cost import batched_cost


def main():
    cfg = CLI()
    cfg.scene = replace(cfg.scene, object="021_bleach_cleanser",
                        density_override=300.0, n_polygon_points=64,
                        settle_steps=300)
    cfg.run = replace(cfg.run, goal_xy=(0.020, 0.012), goal_yaw=0.25)

    obj = load_object(cfg.scene.object)
    mesh = load_mesh(obj.collision_mesh, scale=obj.scale)
    poly = support_polygon(mesh, z_offset=cfg.scene.polygon_z_offset,
                           n_points=cfg.scene.n_polygon_points)
    print(f"  polygon: n={poly.n}, perimeter={poly.perimeter:.4f} m, "
          f"z_slice={poly.z_slice:.4f}")
    print(f"  poly.points first 4 (object frame):")
    for p in poly.points[:4]:
        print(f"     {p}")
    print(f"  poly.normals first 4:")
    for n in poly.normals[:4]:
        print(f"     {n}")

    xml = build_scene_xml(
        obj,
        initial_pos=(0.0, 0.0, obj.extent[2] / 2 + 0.005),
        density_override=cfg.scene.density_override,
        pusher_radius=cfg.scene.pusher_radius,
        timestep=0.002,
    )
    W = build_world(xml, settle_steps=cfg.scene.settle_steps)

    print(f"\n  Settled state:")
    print(f"    qpos[obj]: {np.array(W.mjx_data_template.qpos[W.object_qpos_adr:W.object_qpos_adr+7])}")
    print(f"    mocap_pos: {np.array(W.mjx_data_template.mocap_pos)}")
    print(f"    timestep:  {W.timestep}")
    print(f"    object extent: {obj.extent}")
    print(f"    object body_id={W.object_body_id}  pusher_body_id={W.pusher_body_id}  mocap_id={W.mocap_id}")
    print(f"    mass={float(W.mj_model.body_mass[W.object_body_id]):.4f}kg")
    z_settled = float(W.mjx_data_template.qpos[W.object_qpos_adr + 2])

    # Build rollout
    _, batched_rollout = make_rollout_fn(W.mjx_model, cfg.primitive,
                                          W.object_qpos_adr, W.mocap_id)
    poly_xy = jnp.asarray(poly.points)
    poly_n = jnp.asarray(poly.normals)
    cost_cfg = replace(cfg.cost, z_settled=z_settled)

    # Hand-craft actions covering a range of contacts and distances
    # NOTE: s ∈ [0,1), θ ∈ [-π/2, π/2], d ∈ [0, d_max=0.025]
    actions_list = [
        # (s, theta, d, label)
        (0.00, 0.0,  0.025, "s=0.0 head-on max d"),
        (0.25, 0.0,  0.025, "s=0.25 head-on max d"),
        (0.50, 0.0,  0.025, "s=0.5 head-on max d"),
        (0.75, 0.0,  0.025, "s=0.75 head-on max d"),
        (0.00, 0.5,  0.025, "s=0.0 +0.5rad max d"),
        (0.00, -0.5, 0.025, "s=0.0 -0.5rad max d"),
        (0.00, 0.0,  0.000, "s=0.0 head-on d=0 (no-op)"),
        (0.00, 0.0,  0.010, "s=0.0 head-on d=0.010"),
        (0.50, 0.0,  0.005, "s=0.5 head-on d=0.005"),
    ]
    actions = jnp.array([[a[0], a[1], a[2]] for a in actions_list])  # (N, 3)
    labels = [a[3] for a in actions_list]

    # Single sample rollout test - run via MJX batched_rollout with N samples
    action_seq = actions[:, None, :]  # (N, 1, 3)
    mjx_data_now = mjx.put_data(W.mj_model, mujoco.MjData(W.mj_model))
    # Restore qpos from settled state
    mj_data = mujoco.MjData(W.mj_model)
    mj_data.qpos[:] = np.array(W.mjx_data_template.qpos)
    mj_data.qvel[:] = np.array(W.mjx_data_template.qvel)
    mj_data.mocap_pos[:] = np.array(W.mjx_data_template.mocap_pos)
    mujoco.mj_forward(W.mj_model, mj_data)
    mjx_data_now = mjx.put_data(W.mj_model, mj_data)

    print("\n=== MJX batched_rollout ===")
    qpos_seq = batched_rollout(mjx_data_now, action_seq, poly_xy, poly_n)
    qpos_seq.block_until_ready()
    qpos_np = np.array(qpos_seq)
    goal_xy_j = jnp.array((0.020, 0.012))
    goal_yaw_j = jnp.array(0.25)
    costs = batched_cost(qpos_seq, action_seq, goal_xy_j, goal_yaw_j, cost_cfg)
    costs_np = np.array(costs)
    init_xy = qpos_np[0, 0, :2]
    init_yaw = float(np.arctan2(
        2*(qpos_np[0,0,3]*qpos_np[0,0,6] + qpos_np[0,0,4]*qpos_np[0,0,5]),
        1 - 2*(qpos_np[0,0,5]**2 + qpos_np[0,0,6]**2)
    ))
    print(f"  init xy=({init_xy[0]:+.4f},{init_xy[1]:+.4f})  yaw={init_yaw:+.4f}")
    for i, lbl in enumerate(labels):
        fin = qpos_np[i, 1]
        fxy = fin[:2]
        fyaw = float(np.arctan2(
            2*(fin[3]*fin[6] + fin[4]*fin[5]),
            1 - 2*(fin[5]**2 + fin[6]**2)
        ))
        dxy = fxy - init_xy
        dyaw = fyaw - init_yaw
        print(f"  [{i}] {lbl:>35s}  cost={costs_np[i]:8.4f}  "
              f"final xy=({fxy[0]:+.4f},{fxy[1]:+.4f}) yaw={fyaw:+.4f}  "
              f"Δxy=({dxy[0]:+.4f},{dxy[1]:+.4f}) Δyaw={dyaw:+.4f}")

    print("\n=== Native MuJoCo execute_primitive (ground truth) ===")
    for i, lbl in enumerate(labels):
        # reset mj_data
        mj_data = mujoco.MjData(W.mj_model)
        mj_data.qpos[:] = np.array(W.mjx_data_template.qpos)
        mj_data.qvel[:] = np.array(W.mjx_data_template.qvel)
        mj_data.mocap_pos[:] = np.array(W.mjx_data_template.mocap_pos)
        mujoco.mj_forward(W.mj_model, mj_data)
        action = np.array([actions_list[i][0], actions_list[i][1], actions_list[i][2]])
        rec = execute_primitive(W.mj_model, mj_data, action,
                                poly.points, poly.normals, cfg.primitive,
                                W.mocap_id, W.object_qpos_adr)
        fxy = np.array(mj_data.qpos[W.object_qpos_adr:W.object_qpos_adr+2])
        fquat = np.array(mj_data.qpos[W.object_qpos_adr+3:W.object_qpos_adr+7])
        fyaw = float(np.arctan2(
            2*(fquat[0]*fquat[3] + fquat[1]*fquat[2]),
            1 - 2*(fquat[2]**2 + fquat[3]**2)
        ))
        dxy = fxy - init_xy
        dyaw = fyaw - init_yaw
        print(f"  [{i}] {lbl:>35s}  "
              f"contact_world=({rec.contact_world[0]:+.4f},{rec.contact_world[1]:+.4f}) "
              f"push_dir=({rec.push_dir_world[0]:+.4f},{rec.push_dir_world[1]:+.4f}) d={rec.d:.4f}\n"
              f"      final xy=({fxy[0]:+.4f},{fxy[1]:+.4f}) yaw={fyaw:+.4f}  "
              f"Δxy=({dxy[0]:+.4f},{dxy[1]:+.4f}) Δyaw={dyaw:+.4f}")


if __name__ == "__main__":
    main()
