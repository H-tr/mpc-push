"""Render a SET of single-push CEM demos as MP4 videos.

For each demo config: build scene (with goal-pose ghost), settle, run CEM-CPU,
execute the chosen push (capture every substep), render to MP4.
"""
from __future__ import annotations
import os
os.environ.setdefault("MUJOCO_GL", "egl")

import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from model_push.assets.mesh_utils import load_mesh, support_polygon
from model_push.assets.scene_xml import build_scene_xml
from model_push.assets.ycb import load_object
from model_push.pcd import sample_surface
from model_push.physics.execute import execute_primitive
from model_push.physics.mjx_world import build_world
from model_push.physics.pusher_primitive import PrimitiveConfig
from model_push.planning.cem import CemConfig
from model_push.planning.cem_cpu import cem_cpu_single_push
from model_push.planning.cost import CostConfig
from model_push.viz.render_video import CameraSpec, render_trajectory


@dataclass
class Demo:
    name: str
    object_id: str
    density_override: float | None
    goal_xy: tuple[float, float]
    goal_yaw: float
    camera: CameraSpec = field(default_factory=CameraSpec)


DEMOS = [
    Demo(
        name="01_cracker_box_translate_rotate",
        object_id="003_cracker_box",
        density_override=None,  # YCB density (very light, ~120 g)
        goal_xy=(0.045, 0.025),
        goal_yaw=0.35,
        camera=CameraSpec(distance=0.85, azimuth=130, elevation=-32,
                          lookat=(0.025, 0.012, 0.05)),
    ),
    Demo(
        name="02_bleach_cleanser_tall_tippy",
        object_id="021_bleach_cleanser",
        density_override=300.0,
        goal_xy=(0.045, 0.025),
        goal_yaw=0.40,
        camera=CameraSpec(distance=0.95, azimuth=125, elevation=-28,
                          lookat=(0.025, 0.012, 0.10)),
    ),
    Demo(
        name="03_mustard_bottle_curved",
        object_id="006_mustard_bottle",
        density_override=250.0,
        goal_xy=(0.045, 0.020),
        goal_yaw=0.45,
        camera=CameraSpec(distance=0.85, azimuth=120, elevation=-30,
                          lookat=(0.025, 0.010, 0.08)),
    ),
    Demo(
        name="04_tomato_soup_can_pure_translate",
        object_id="005_tomato_soup_can",
        density_override=200.0,
        goal_xy=(0.040, 0.040),
        goal_yaw=0.0,  # yaw invisible on a cylinder
        camera=CameraSpec(distance=0.80, azimuth=135, elevation=-35,
                          lookat=(0.020, 0.020, 0.05)),
    ),
    Demo(
        name="05_banana_irregular",
        object_id="011_banana",
        density_override=500.0,
        goal_xy=(0.035, 0.020),
        goal_yaw=0.50,
        camera=CameraSpec(distance=0.75, azimuth=140, elevation=-40,
                          lookat=(0.018, 0.010, 0.02)),
    ),
    Demo(
        name="06_pitcher_handle_irregular",
        object_id="019_pitcher_base",
        density_override=150.0,  # default would give 1kg, too heavy
        goal_xy=(0.045, 0.030),
        goal_yaw=0.40,
        camera=CameraSpec(distance=1.05, azimuth=125, elevation=-28,
                          lookat=(0.025, 0.015, 0.10)),
    ),
]


def run_one_demo(demo: Demo, out_dir: Path, prim_cfg: PrimitiveConfig,
                  cem_cfg: CemConfig, cost_cfg: CostConfig,
                  nthread: int = 16, seed: int = 0) -> dict:
    print(f"\n>>> Demo: {demo.name} ({demo.object_id})")
    t0 = time.time()
    obj = load_object(demo.object_id)
    mesh = load_mesh(obj.collision_mesh, scale=obj.scale)
    visual_mesh = load_mesh(obj.visual_mesh, scale=obj.scale)
    poly = support_polygon(mesh, n_points=64)

    # Build scene WITH goal ghost so the renderer naturally draws it
    z_initial = obj.extent[2] / 2 + 0.005
    xml = build_scene_xml(
        obj,
        initial_pos=(0.0, 0.0, z_initial),
        density_override=demo.density_override,
        convex_hull_collision=False,
        goal_xy=demo.goal_xy,
        goal_yaw=demo.goal_yaw,
        goal_z=z_initial,
    )
    W = build_world(xml, settle_steps=300)
    z_settled = float(W.mjx_data_template.qpos[W.object_qpos_adr + 2])
    print(f"    Settled z={z_settled:.4f}  mass={W.mj_model.body_mass[W.object_body_id]:.3f}kg")

    # Initial native data
    mj_data = mujoco.MjData(W.mj_model)
    mj_data.qpos[:] = np.array(W.mjx_data_template.qpos)
    mj_data.qvel[:] = np.array(W.mjx_data_template.qvel)
    mj_data.mocap_pos[:] = np.array(W.mjx_data_template.mocap_pos)
    mujoco.mj_forward(W.mj_model, mj_data)

    init_xy = mj_data.qpos[W.object_qpos_adr : W.object_qpos_adr + 2].copy()
    init_pos_err = float(np.linalg.norm(init_xy - np.array(demo.goal_xy)))

    # Sync CEM action box d_high with primitive d_max
    cem_cfg_local = replace(cem_cfg, d_high=prim_cfg.d_max)
    cost_cfg_local = replace(cost_cfg, z_settled=z_settled)

    # Plan
    t_plan = time.time()
    info = cem_cpu_single_push(
        W.mj_model, mj_data, poly.points, poly.normals,
        prim_cfg, W.mocap_id, W.object_qpos_adr,
        np.array(demo.goal_xy), demo.goal_yaw,
        cost_cfg_local, cem_cfg_local, seed=seed, nthread=nthread,
    )
    plan_time = time.time() - t_plan
    print(f"    CEM solve: {plan_time:.1f}s  best_cost={info.best_cost:.3f}")

    # Execute on native MuJoCo (capture every substep)
    rec = execute_primitive(W.mj_model, mj_data, info.best_action,
                            poly.points, poly.normals, prim_cfg,
                            W.mocap_id, W.object_qpos_adr)
    final_xy = mj_data.qpos[W.object_qpos_adr : W.object_qpos_adr + 2].copy()
    final_quat = mj_data.qpos[W.object_qpos_adr + 3 : W.object_qpos_adr + 7].copy()
    final_yaw = float(np.arctan2(
        2 * (final_quat[0] * final_quat[3] + final_quat[1] * final_quat[2]),
        1 - 2 * (final_quat[2] ** 2 + final_quat[3] ** 2)
    ))
    final_pos_err = float(np.linalg.norm(final_xy - np.array(demo.goal_xy)))
    yaw_err = float(abs(((final_yaw - demo.goal_yaw + np.pi) % (2 * np.pi)) - np.pi))
    print(f"    pos_err {init_pos_err*100:.1f} cm → {final_pos_err*100:.1f} cm; "
          f"yaw_err {yaw_err*180/np.pi:.1f}°")

    # Render
    out_mp4 = out_dir / f"{demo.name}.mp4"
    overlay = (
        f"{demo.object_id}\n"
        f"goal: ({demo.goal_xy[0]*100:.1f}, {demo.goal_xy[1]*100:.1f}) cm  "
        f"yaw {demo.goal_yaw*180/np.pi:.0f}°\n"
        f"pos_err {init_pos_err*100:.1f}→{final_pos_err*100:.1f} cm  "
        f"|push|={info.best_action[2]*100:.1f} cm"
    )
    print(f"    Rendering → {out_mp4} ...")
    t_render = time.time()
    render_trajectory(
        W.mj_model,
        qpos_seq=rec.qpos_seq,
        mocap_seq=rec.mocap_seq,
        out_path=out_mp4,
        width=1280, height=720, fps=30,
        physics_dt=W.timestep, slowdown=2.0,
        camera=demo.camera,
        overlay_text=overlay,
    )
    print(f"    Render: {time.time()-t_render:.1f}s   Total: {time.time()-t0:.1f}s")
    return {
        "name": demo.name, "object": demo.object_id,
        "init_pos_err_cm": init_pos_err * 100,
        "final_pos_err_cm": final_pos_err * 100,
        "yaw_err_deg": yaw_err * 180 / np.pi,
        "push_d_cm": float(info.best_action[2] * 100),
        "video": str(out_mp4),
        "plan_time_s": plan_time,
    }


def main():
    out_dir = Path(__file__).resolve().parents[1] / "videos"
    out_dir.mkdir(exist_ok=True)
    prim_cfg = PrimitiveConfig()
    cem_cfg = CemConfig()
    cost_cfg = CostConfig()
    results = []
    for demo in DEMOS:
        try:
            results.append(run_one_demo(demo, out_dir, prim_cfg, cem_cfg, cost_cfg))
        except Exception as e:
            print(f"    !! FAILED: {e}")
            import traceback; traceback.print_exc()
    print("\n=== Summary ===")
    for r in results:
        print(f"  {r['name']:40s}  pos {r['init_pos_err_cm']:.1f}→{r['final_pos_err_cm']:.1f} cm  "
              f"yaw_err {r['yaw_err_deg']:.1f}°  |push|={r['push_d_cm']:.1f} cm  → {r['video']}")


if __name__ == "__main__":
    main()
