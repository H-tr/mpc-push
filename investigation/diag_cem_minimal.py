"""Minimal MJX rollout test: verify that the rollout uses the action.

We bypass make_rollout_fn entirely. Build a fresh rollout with very
specific actions and trace through to see what's happening.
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
from model_push.physics.pusher_primitive import decode_primitive, quat_to_yaw


def main():
    cfg = CLI()
    cfg.scene = replace(cfg.scene, object="021_bleach_cleanser",
                        density_override=300.0, n_polygon_points=64,
                        settle_steps=300)

    obj = load_object(cfg.scene.object)
    mesh = load_mesh(obj.collision_mesh, scale=obj.scale)
    poly = support_polygon(mesh, z_offset=cfg.scene.polygon_z_offset,
                           n_points=cfg.scene.n_polygon_points)
    xml = build_scene_xml(
        obj,
        initial_pos=(0.0, 0.0, obj.extent[2] / 2 + 0.005),
        density_override=cfg.scene.density_override,
        pusher_radius=cfg.scene.pusher_radius,
        timestep=0.002,
    )
    W = build_world(xml, settle_steps=cfg.scene.settle_steps)

    poly_xy = jnp.asarray(poly.points)
    poly_n = jnp.asarray(poly.normals)
    print(f"settled qpos[obj] = {np.array(W.mjx_data_template.qpos[W.object_qpos_adr:W.object_qpos_adr+7])}")
    print(f"settled mocap_pos = {np.array(W.mjx_data_template.mocap_pos)}")
    obj_xy = jnp.array(W.mjx_data_template.qpos[W.object_qpos_adr:W.object_qpos_adr+2])
    obj_quat = jnp.array(W.mjx_data_template.qpos[W.object_qpos_adr+3:W.object_qpos_adr+7])
    obj_yaw = quat_to_yaw(obj_quat)

    # Decode 3 different actions outside any vmap and inspect mocap_seq
    actions_to_test = [
        jnp.array([0.0, 0.0, 0.025]),
        jnp.array([0.5, 0.0, 0.025]),
        jnp.array([0.0, 0.0, 0.000]),
    ]
    print("\n=== decode_primitive (no vmap) ===")
    for i, a in enumerate(actions_to_test):
        wps = decode_primitive(a, obj_xy, obj_yaw, poly_xy, poly_n, cfg.primitive)
        # show first, mid, last waypoints
        print(f"  action[{i}]={a}  mocap_seq.shape={wps.shape}")
        print(f"    wp[0]   = {np.array(wps[0])}  (phase 1 start)")
        T_l = cfg.primitive.T_lower
        T_p = cfg.primitive.T_push
        print(f"    wp[{T_l-1}]   = {np.array(wps[T_l-1])}  (end of descend)")
        print(f"    wp[{T_l}]   = {np.array(wps[T_l])}  (push start)")
        print(f"    wp[{T_l+T_p-1}]  = {np.array(wps[T_l+T_p-1])}  (push end)")
        print(f"    wp[-1]  = {np.array(wps[-1])}  (lift end)")

    # Now do a rollout manually for 3 actions and compare final pose
    print("\n=== Manual MJX rollout for 3 actions ===")
    mj_data = mujoco.MjData(W.mj_model)
    mj_data.qpos[:] = np.array(W.mjx_data_template.qpos)
    mj_data.qvel[:] = np.array(W.mjx_data_template.qvel)
    mj_data.mocap_pos[:] = np.array(W.mjx_data_template.mocap_pos)
    mujoco.mj_forward(W.mj_model, mj_data)
    mjd_init = mjx.put_data(W.mj_model, mj_data)

    def rollout_one(action):
        wps = decode_primitive(action, obj_xy, obj_yaw, poly_xy, poly_n, cfg.primitive)
        def sub_step(mjd, mocap):
            new_mocap = mjd.mocap_pos.at[W.mocap_id].set(mocap)
            mjd = mjd.replace(mocap_pos=new_mocap)
            return mjx.step(W.mjx_model, mjd), None
        mjd_out, _ = jax.lax.scan(sub_step, mjd_init, wps)
        return mjd_out.qpos[W.object_qpos_adr:W.object_qpos_adr+7]

    rollout_one_jit = jax.jit(rollout_one)
    # Run separately (no vmap)
    for i, a in enumerate(actions_to_test):
        q = rollout_one_jit(a)
        q = np.array(q)
        print(f"  action[{i}] no-vmap  q_final = {q}")

    # Now vmap
    print("\n=== Vmapped MJX rollout for 3 actions ===")
    rollout_vmap = jax.jit(jax.vmap(rollout_one))
    actions_stack = jnp.stack(actions_to_test, axis=0)  # (3, 3)
    qs = rollout_vmap(actions_stack)
    qs = np.array(qs)
    for i in range(3):
        print(f"  action[{i}] vmap    q_final = {qs[i]}")

    # Now check: do the no-vmap and vmap results agree?
    print("\n=== Agreement check ===")
    q0 = np.array(rollout_one_jit(actions_to_test[0]))
    print(f"  no-vmap action[0] = {q0}")
    print(f"  vmap    action[0] = {qs[0]}")
    print(f"  match: {np.allclose(q0, qs[0], atol=1e-5)}")


if __name__ == "__main__":
    main()
