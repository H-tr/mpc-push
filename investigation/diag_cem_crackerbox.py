"""Test if MJX rollout responds to action changes on a different object
(003_cracker_box vs 021_bleach_cleanser)."""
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


def test_object(obj_id, density):
    print(f"\n========== {obj_id} (density={density}) ==========")
    cfg = CLI()
    cfg.scene = replace(cfg.scene, object=obj_id, density_override=density,
                        n_polygon_points=64, settle_steps=300)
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
    z_settled = float(W.mjx_data_template.qpos[W.object_qpos_adr+2])
    print(f"  settled: xy={np.array(W.mjx_data_template.qpos[W.object_qpos_adr:W.object_qpos_adr+2])}  z={z_settled:.4f}")
    print(f"  extent: {obj.extent}")
    mass = float(W.mj_model.body_mass[W.object_body_id])
    print(f"  mass: {mass:.4f} kg")

    # 3 distinctive actions
    actions = jnp.array([
        [0.0, 0.0, 0.025],   # s=0 head-on max d
        [0.5, 0.0, 0.025],   # s=0.5 head-on max d
        [0.0, 0.0, 0.000],   # no-op (d=0)
    ])
    action_seq = actions[:, None, :]  # (3, 1, 3)
    poly_xy = jnp.asarray(poly.points)
    poly_n = jnp.asarray(poly.normals)

    mj_data = mujoco.MjData(W.mj_model)
    mj_data.qpos[:] = np.array(W.mjx_data_template.qpos)
    mj_data.qvel[:] = np.array(W.mjx_data_template.qvel)
    mj_data.mocap_pos[:] = np.array(W.mjx_data_template.mocap_pos)
    mujoco.mj_forward(W.mj_model, mj_data)
    mjd_init = mjx.put_data(W.mj_model, mj_data)

    _, batched_rollout = make_rollout_fn(W.mjx_model, cfg.primitive,
                                          W.object_qpos_adr, W.mocap_id)
    qpos = batched_rollout(mjd_init, action_seq, poly_xy, poly_n)
    qpos = np.array(qpos)
    print(f"  final qpos for action[0] (s=0 max d):   {qpos[0, 1]}")
    print(f"  final qpos for action[1] (s=0.5 max d): {qpos[1, 1]}")
    print(f"  final qpos for action[2] (d=0 no-op):   {qpos[2, 1]}")
    same01 = np.allclose(qpos[0, 1], qpos[1, 1], atol=1e-5)
    same02 = np.allclose(qpos[0, 1], qpos[2, 1], atol=1e-5)
    print(f"  qpos[action0] == qpos[action1]: {same01}")
    print(f"  qpos[action0] == qpos[action2]: {same02}")
    if same01 and same02:
        print("  ** BROKEN: MJX rollout returns identical pose regardless of action **")
    else:
        print("  ** OK: actions produce different poses **")


def main():
    # Default object (cracker box) at default density
    test_object("003_cracker_box", 120.0)
    # User's problem object
    test_object("021_bleach_cleanser", 300.0)
    # Smaller object for comparison
    test_object("005_tomato_soup_can", 150.0)


if __name__ == "__main__":
    main()
