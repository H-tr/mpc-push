"""Diagnose MuJoCo physics stability for the tall, tippy 021_bleach_cleanser.

For each (timestep, iterations, friction, settle_steps, cone, T_push) combo,
rebuild the scene, settle, and run 5 canonical push test actions in native
MuJoCo. Record final z / tipping / wall time. Save results as JSON.

Run:  uv run python investigation/diag_physics_stability.py
"""
from __future__ import annotations
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import mujoco

from model_push.assets.mesh_utils import load_mesh, support_polygon
from model_push.assets.scene_xml import build_scene_xml
from model_push.assets.ycb import load_object
from model_push.physics.execute import execute_primitive
from model_push.physics.mjx_world import build_world
from model_push.physics.pusher_primitive import PrimitiveConfig


OBJECT_ID = "021_bleach_cleanser"
DENSITY_OVERRIDE = 300.0  # matches the brief
# Polygon corner index (computed from 64-point support polygon — see investigation)
CORNER_S = 15 / 64  # ≈ 0.2344 (angle ~36deg, sharp corner of the cleanser base)

# Canonical test actions: (name, s, theta, d)
TEST_ACTIONS = {
    "easy":    (0.5, 0.0,                 0.005),
    "med":     (0.5, 0.0,                 0.025),
    "corner":  (CORNER_S, 0.0,            0.020),
    "tangent": (0.5, math.pi / 2 - 0.1,   0.020),
    "offcom":  (0.3, 0.3,                 0.020),
}


def quat_to_rpy(q_wxyz):
    """Convert wxyz quaternion to (roll, pitch, yaw) in radians."""
    w, x, y, z = q_wxyz
    # roll (x), pitch (y), yaw (z)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (w * y - z * x)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.asin(sinp)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def run_one_action(W, action_tuple, poly, prim_cfg):
    """Run a single push action from the settled state. Returns dict."""
    s, theta, d = action_tuple
    action = np.array([s, theta, d], dtype=np.float64)

    # Fresh mj_data starting from the template
    mj_data = mujoco.MjData(W.mj_model)
    mj_data.qpos[:] = np.array(W.mjx_data_template.qpos)
    mj_data.qvel[:] = np.array(W.mjx_data_template.qvel)
    mj_data.mocap_pos[:] = np.array(W.mjx_data_template.mocap_pos)
    mujoco.mj_forward(W.mj_model, mj_data)

    z_settled = float(mj_data.qpos[W.object_qpos_adr + 2])

    t0 = time.perf_counter()
    rec = execute_primitive(W.mj_model, mj_data, action,
                            poly.points, poly.normals, prim_cfg,
                            W.mocap_id, W.object_qpos_adr)
    wall_s = time.perf_counter() - t0

    qpos_seq = rec.qpos_seq
    object_z_seq = qpos_seq[:, W.object_qpos_adr + 2]
    max_z = float(object_z_seq.max())
    final_xy = qpos_seq[-1, W.object_qpos_adr : W.object_qpos_adr + 2].tolist()
    final_quat = qpos_seq[-1, W.object_qpos_adr + 3 : W.object_qpos_adr + 7]
    roll, pitch, yaw = quat_to_rpy(final_quat)
    final_z = float(qpos_seq[-1, W.object_qpos_adr + 2])

    # NaN check
    nan_seen = bool(np.isnan(qpos_seq).any())

    # Stability: z within 5 mm of settled, |roll|<5deg, |pitch|<5deg, no NaN
    stable = (
        not nan_seen
        and abs(final_z - z_settled) < 0.005
        and abs(roll) < math.radians(5)
        and abs(pitch) < math.radians(5)
        and max_z < z_settled + 0.010  # also catch transient tip (10mm above settle)
    )
    tipped = (max_z > z_settled + 0.030) or abs(roll) > math.radians(15) or abs(pitch) > math.radians(15)

    return {
        "wall_s": wall_s,
        "z_settled": z_settled,
        "final_xy": final_xy,
        "final_z": final_z,
        "max_z": max_z,
        "roll_deg": math.degrees(roll),
        "pitch_deg": math.degrees(pitch),
        "yaw_deg": math.degrees(yaw),
        "stable": stable,
        "tipped": tipped,
        "nan": nan_seen,
    }


def build_for_combo(obj, *, timestep, iterations, object_friction, table_friction,
                    settle_steps, cone, density):
    """Build the scene + world handles for one combo."""
    xml = build_scene_xml(
        obj,
        initial_pos=(0.0, 0.0, obj.extent[2] / 2 + 0.005),
        density_override=density,
        pusher_radius=0.02,
        timestep=timestep,
        iterations=iterations,
        object_friction=object_friction,
        table_friction=table_friction,
        cone=cone,
    )
    W = build_world(xml, settle_steps=settle_steps)
    return W


def run_combo(obj, poly, *, combo_id, combo, prim_cfg):
    """Run all 5 test actions for a single physics combo."""
    t_build = time.perf_counter()
    W = build_for_combo(
        obj,
        timestep=combo["timestep"],
        iterations=combo["iterations"],
        object_friction=combo["friction"],
        table_friction=combo["friction"],
        settle_steps=combo["settle_steps"],
        cone=combo["cone"],
        density=DENSITY_OVERRIDE,
    )
    build_s = time.perf_counter() - t_build

    z_settled = float(W.mjx_data_template.qpos[W.object_qpos_adr + 2])
    obj_mass = float(W.mj_model.body_mass[W.object_body_id])

    per_action = {}
    tip_count = 0
    stable_count = 0
    wall_sum = 0.0
    for name, a in TEST_ACTIONS.items():
        res = run_one_action(W, a, poly, prim_cfg)
        per_action[name] = res
        wall_sum += res["wall_s"]
        if res["tipped"] or res["nan"]:
            tip_count += 1
        if res["stable"]:
            stable_count += 1

    return {
        "combo_id": combo_id,
        "combo": {
            "timestep": combo["timestep"],
            "iterations": combo["iterations"],
            "friction": list(combo["friction"]),
            "settle_steps": combo["settle_steps"],
            "cone": combo["cone"],
            "T_push": prim_cfg.T_push,
        },
        "build_s": build_s,
        "z_settled": z_settled,
        "obj_mass_kg": obj_mass,
        "per_action": per_action,
        "tip_count": tip_count,
        "stable_count": stable_count,
        "mean_wall_s_per_action": wall_sum / len(TEST_ACTIONS),
    }


def main():
    out_path = Path("/media/run/Work/brain_storm/model_push/investigation/physics_stability_results.json")
    print(f"OBJECT={OBJECT_ID}, density={DENSITY_OVERRIDE}")

    obj = load_object(OBJECT_ID)
    mesh = load_mesh(obj.collision_mesh, scale=obj.scale)
    poly = support_polygon(mesh, z_offset=0.005, n_points=64)
    print(f"polygon n={poly.n}, perimeter={poly.perimeter:.4f}m, extent={obj.extent}")
    print(f"test actions:")
    for k, v in TEST_ACTIONS.items():
        print(f"  {k}: s={v[0]:.4f} θ={v[1]:+.4f} d={v[2]:.4f}")
    print()

    # ----- PHASE A: Physics sweep with default T_push=140 -----
    timesteps = [0.002, 0.001, 0.0005]
    iter_list = [10, 30, 50]
    friction_list = [(0.4, 0.3, 0.001), (0.6, 0.5, 0.001), (0.8, 0.7, 0.005)]
    settle_list = [300, 1500, 3000]
    cone_list = ["pyramidal", "elliptic"]

    # Full Cartesian product = 3*3*3*3*2 = 162 combos × 5 actions each.
    # That's a lot; do a more targeted sweep instead:
    #   Phase A1: sweep one axis at a time around a "baseline" (current defaults)
    #   Phase A2: targeted combos that look promising
    results = []
    combo_id = 0

    baseline = dict(
        timestep=0.002, iterations=10, friction=(0.6, 0.5, 0.001),
        settle_steps=300, cone="pyramidal",
    )
    default_prim = PrimitiveConfig()  # T_push=140

    print("=== PHASE A1: one-axis sweeps around baseline ===")
    combos: list[dict] = [baseline]
    # Sweep timestep
    for ts in timesteps:
        if ts != baseline["timestep"]:
            combos.append({**baseline, "timestep": ts})
    # Sweep iterations
    for it in iter_list:
        if it != baseline["iterations"]:
            combos.append({**baseline, "iterations": it})
    # Sweep friction
    for fr in friction_list:
        if fr != baseline["friction"]:
            combos.append({**baseline, "friction": fr})
    # Sweep settle
    for st in settle_list:
        if st != baseline["settle_steps"]:
            combos.append({**baseline, "settle_steps": st})
    # Sweep cone
    for cn in cone_list:
        if cn != baseline["cone"]:
            combos.append({**baseline, "cone": cn})

    for c in combos:
        combo_id += 1
        t0 = time.perf_counter()
        r = run_combo(obj, poly, combo_id=combo_id, combo=c, prim_cfg=default_prim)
        dt = time.perf_counter() - t0
        results.append(r)
        print(f"  #{combo_id:02d} ts={c['timestep']:.4f} it={c['iterations']:2d} "
              f"fr={c['friction']} st={c['settle_steps']:4d} cone={c['cone']:9s} "
              f"T_push={default_prim.T_push:3d} "
              f"-> stable={r['stable_count']}/5 tip={r['tip_count']}/5 "
              f"mean_wall={r['mean_wall_s_per_action']*1000:.0f}ms total={dt:.1f}s")

    # ----- PHASE A2: targeted combos that combine likely-good axes -----
    print()
    print("=== PHASE A2: combined-axis combos ===")
    targeted = [
        # Smaller timestep + higher iterations
        dict(timestep=0.001, iterations=30, friction=(0.6, 0.5, 0.001),
             settle_steps=1500, cone="pyramidal"),
        dict(timestep=0.001, iterations=30, friction=(0.6, 0.5, 0.001),
             settle_steps=1500, cone="elliptic"),
        dict(timestep=0.001, iterations=50, friction=(0.6, 0.5, 0.001),
             settle_steps=1500, cone="elliptic"),
        dict(timestep=0.001, iterations=30, friction=(0.8, 0.7, 0.005),
             settle_steps=1500, cone="elliptic"),
        dict(timestep=0.0005, iterations=30, friction=(0.6, 0.5, 0.001),
             settle_steps=1500, cone="elliptic"),
        # Higher friction + elliptic at baseline timestep
        dict(timestep=0.002, iterations=30, friction=(0.8, 0.7, 0.005),
             settle_steps=1500, cone="elliptic"),
    ]
    for c in targeted:
        combo_id += 1
        t0 = time.perf_counter()
        r = run_combo(obj, poly, combo_id=combo_id, combo=c, prim_cfg=default_prim)
        dt = time.perf_counter() - t0
        results.append(r)
        print(f"  #{combo_id:02d} ts={c['timestep']:.4f} it={c['iterations']:2d} "
              f"fr={c['friction']} st={c['settle_steps']:4d} cone={c['cone']:9s} "
              f"T_push={default_prim.T_push:3d} "
              f"-> stable={r['stable_count']}/5 tip={r['tip_count']}/5 "
              f"mean_wall={r['mean_wall_s_per_action']*1000:.0f}ms total={dt:.1f}s")

    # ----- PHASE B: T_push sweep on the best-so-far physics combo -----
    print()
    print("=== PHASE B: T_push sweep (slower pushes) ===")
    # Pick the best physics combo from Phase A based on stable_count then wall time
    def score(r):
        return (-r["stable_count"], r["tip_count"], r["mean_wall_s_per_action"])
    best_so_far = min(results, key=score)
    print(f"  best physics combo: #{best_so_far['combo_id']} "
          f"stable={best_so_far['stable_count']}/5 tip={best_so_far['tip_count']}/5 "
          f"combo={best_so_far['combo']}")

    # Use that physics combo, sweep T_push.
    best_physics = {
        "timestep": best_so_far["combo"]["timestep"],
        "iterations": best_so_far["combo"]["iterations"],
        "friction": tuple(best_so_far["combo"]["friction"]),
        "settle_steps": best_so_far["combo"]["settle_steps"],
        "cone": best_so_far["combo"]["cone"],
    }
    for t_push in [140, 250, 400, 600]:
        combo_id += 1
        prim = replace(default_prim, T_push=t_push)
        t0 = time.perf_counter()
        r = run_combo(obj, poly, combo_id=combo_id, combo=best_physics, prim_cfg=prim)
        dt = time.perf_counter() - t0
        results.append(r)
        print(f"  #{combo_id:02d} ts={best_physics['timestep']:.4f} "
              f"it={best_physics['iterations']:2d} "
              f"fr={best_physics['friction']} st={best_physics['settle_steps']:4d} "
              f"cone={best_physics['cone']:9s} T_push={t_push:3d} "
              f"-> stable={r['stable_count']}/5 tip={r['tip_count']}/5 "
              f"mean_wall={r['mean_wall_s_per_action']*1000:.0f}ms total={dt:.1f}s")

    # ----- PHASE C: pair second-best physics with slower T_push -----
    print()
    print("=== PHASE C: top-3 physics x slower T_push ===")
    sorted_phaseA = sorted(results[: len(combos) + len(targeted)], key=score)
    top_n = 3
    for top in sorted_phaseA[:top_n]:
        for t_push in [400, 600]:
            combo_id += 1
            phys = {
                "timestep": top["combo"]["timestep"],
                "iterations": top["combo"]["iterations"],
                "friction": tuple(top["combo"]["friction"]),
                "settle_steps": top["combo"]["settle_steps"],
                "cone": top["combo"]["cone"],
            }
            prim = replace(default_prim, T_push=t_push)
            t0 = time.perf_counter()
            r = run_combo(obj, poly, combo_id=combo_id, combo=phys, prim_cfg=prim)
            dt = time.perf_counter() - t0
            results.append(r)
            print(f"  #{combo_id:02d} (from #{top['combo_id']}) "
                  f"ts={phys['timestep']:.4f} it={phys['iterations']:2d} "
                  f"fr={phys['friction']} st={phys['settle_steps']:4d} "
                  f"cone={phys['cone']:9s} T_push={t_push:3d} "
                  f"-> stable={r['stable_count']}/5 tip={r['tip_count']}/5 "
                  f"mean_wall={r['mean_wall_s_per_action']*1000:.0f}ms")

    # ----- Final summary -----
    print()
    print("=== FINAL SUMMARY ===")
    # Find best overall by (stable_count desc, tip_count asc, wall asc)
    best = min(results, key=score)
    print(f"BEST: #{best['combo_id']} stable={best['stable_count']}/5 "
          f"tip={best['tip_count']}/5 mean_wall_s={best['mean_wall_s_per_action']:.4f}s")
    print(f"  combo: {best['combo']}")
    print(f"  per-action stable:")
    for name, res in best["per_action"].items():
        flag = "OK" if res["stable"] else ("TIP" if res["tipped"] else "unstable")
        print(f"    {name:8s}: {flag:9s} "
              f"max_z={res['max_z']*1000:.1f}mm "
              f"roll/pitch=({res['roll_deg']:+.1f}°,{res['pitch_deg']:+.1f}°) "
              f"final_xy=({res['final_xy'][0]:+.4f},{res['final_xy'][1]:+.4f})")

    # Also find best with stable_count >= 4
    candidates = [r for r in results if r["stable_count"] >= 4]
    if candidates:
        best4 = min(candidates, key=lambda r: r["mean_wall_s_per_action"])
        print()
        print(f"BEST WITH >=4/5 STABLE (cheapest wall time): "
              f"#{best4['combo_id']} stable={best4['stable_count']}/5 "
              f"tip={best4['tip_count']}/5 "
              f"wall={best4['mean_wall_s_per_action']*1000:.0f}ms")
        print(f"  combo: {best4['combo']}")
    else:
        print("No combos reached >=4/5 stable.")

    # Save JSON
    with open(out_path, "w") as f:
        json.dump({"object_id": OBJECT_ID, "density_override": DENSITY_OVERRIDE,
                   "test_actions": {k: list(v) for k, v in TEST_ACTIONS.items()},
                   "results": results}, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
