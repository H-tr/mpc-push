"""Test bleach cleanser with the DEFAULT goal (0.1, 0.0, yaw=0) to see if
the user's observed ~0.7% descent matches."""
from __future__ import annotations
from dataclasses import replace
import time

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
from model_push.planning.cem import CemConfig, make_cem_solver


def main():
    cfg = CLI()
    cfg.scene = replace(cfg.scene, object="021_bleach_cleanser",
                        density_override=300.0, n_polygon_points=64,
                        settle_steps=300)
    cfg.run = replace(cfg.run, goal_xy=(0.1, 0.0), goal_yaw=0.0)  # DEFAULT GOAL

    obj = load_object(cfg.scene.object)
    mesh = load_mesh(obj.collision_mesh, scale=obj.scale)
    poly = support_polygon(mesh, z_offset=cfg.scene.polygon_z_offset,
                           n_points=cfg.scene.n_polygon_points)
    xml = build_scene_xml(
        obj, initial_pos=(0.0, 0.0, obj.extent[2] / 2 + 0.005),
        density_override=cfg.scene.density_override,
        pusher_radius=cfg.scene.pusher_radius, timestep=0.002,
    )
    W = build_world(xml, settle_steps=cfg.scene.settle_steps)
    z_settled = float(W.mjx_data_template.qpos[W.object_qpos_adr+2])
    cost_cfg = replace(cfg.cost, z_settled=z_settled)
    mj_data = mujoco.MjData(W.mj_model)
    mj_data.qpos[:] = np.array(W.mjx_data_template.qpos)
    mj_data.qvel[:] = np.array(W.mjx_data_template.qvel)
    mj_data.mocap_pos[:] = np.array(W.mjx_data_template.mocap_pos)
    mujoco.mj_forward(W.mj_model, mj_data)
    mjd = mjx.put_data(W.mj_model, mj_data)
    poly_xy = jnp.asarray(poly.points)
    poly_n = jnp.asarray(poly.normals)
    print(f"GOAL: xy={cfg.run.goal_xy} yaw={cfg.run.goal_yaw}")
    print(f"Initial xy={np.array(mj_data.qpos[W.object_qpos_adr:W.object_qpos_adr+2])}")
    init_pos_err = float(np.linalg.norm(
        np.array(mj_data.qpos[W.object_qpos_adr:W.object_qpos_adr+2]) - np.array(cfg.run.goal_xy)
    ))
    print(f"Initial pos_err={init_pos_err:.4f}")

    _, batched_rollout = make_rollout_fn(W.mjx_model, cfg.primitive,
                                          W.object_qpos_adr, W.mocap_id)
    cem_cfg = CemConfig(K=2048, N_iter=12)
    solver = make_cem_solver(batched_rollout, cem_cfg, cost_cfg)
    info_w = solver(mjd, poly_xy, poly_n,
                    jnp.array(cfg.run.goal_xy), jnp.array(cfg.run.goal_yaw),
                    jax.random.PRNGKey(99))
    info_w.best_cost.block_until_ready()
    for s in range(3):
        info = solver(mjd, poly_xy, poly_n,
                      jnp.array(cfg.run.goal_xy), jnp.array(cfg.run.goal_yaw),
                      jax.random.PRNGKey(s))
        info.best_cost.block_until_ready()
        hist = np.array(info.cost_history)
        action = np.array(info.best_action)
        final_q = np.array(info.best_qpos_seq[-1])
        descent_pct = 100*(hist[0]-hist[-1])/max(hist[0],1e-6)
        print(f"  seed {s}: init={hist[0]:.4f}  final={hist[-1]:.4f}  "
              f"descent={descent_pct:.3f}%  action=(s={action[0]:.3f},θ={action[1]:+.2f},d={action[2]:.4f})  "
              f"final xy=({final_q[0]:+.4f},{final_q[1]:+.4f})")


if __name__ == "__main__":
    main()
