"""CEM convergence scaling diagnostic on a hard single-push problem.

Investigates whether CEM converges to the global optimum and whether more
budget (K, N_iter, polygon resolution) helps. Compares to pure random
shooting at equivalent budget. Sweeps the cost surface to characterize its
shape (smooth / multi-modal / sparse).

Run:
    uv run python investigation/diag_cem_scaling.py

Outputs:
    investigation/cem_scaling_results.json
    investigation/cost_surface_s_vs_theta.png
    investigation/cost_surface_s_vs_d.png
    investigation/cost_surface_theta_vs_d.png
    investigation/cem_convergence_curves.png
    investigation/cem_scaling_summary.png
"""
from __future__ import annotations

import gc
import json
import time
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import mujoco.mjx as mjx
import numpy as np

from model_push.assets.mesh_utils import load_mesh, support_polygon
from model_push.assets.scene_xml import build_scene_xml
from model_push.assets.ycb import load_object
from model_push.config import CLI
from model_push.physics.mjx_world import build_world
from model_push.physics.pusher_primitive import quat_to_yaw
from model_push.physics.rollout import make_rollout_fn
from model_push.planning.cem import CemConfig, make_cem_solver
from model_push.planning.cost import CostConfig, batched_cost, trajectory_cost


HERE = Path(__file__).parent
RESULTS_JSON = HERE / "cem_scaling_results.json"

# ---- FIXED test problem ----
OBJECT_ID = "021_bleach_cleanser"
DENSITY = 300.0
SETTLE_STEPS = 300
GOAL_XY = (0.020, 0.012)
GOAL_YAW = 0.25  # rad


def build_scene(n_polygon_points: int):
    """Build the bleach cleanser scene exactly the way run_cem_single does."""
    cfg = CLI()
    cfg.scene = replace(
        cfg.scene,
        object=OBJECT_ID,
        density_override=DENSITY,
        n_polygon_points=n_polygon_points,
        settle_steps=SETTLE_STEPS,
    )
    cfg.run = replace(cfg.run, goal_xy=GOAL_XY, goal_yaw=GOAL_YAW)

    obj = load_object(cfg.scene.object)
    mesh = load_mesh(obj.collision_mesh, scale=obj.scale)
    visual_mesh = load_mesh(obj.visual_mesh, scale=obj.scale)
    poly = support_polygon(
        mesh,
        z_offset=cfg.scene.polygon_z_offset,
        n_points=cfg.scene.n_polygon_points,
    )
    xml = build_scene_xml(
        obj,
        initial_pos=(0.0, 0.0, obj.extent[2] / 2 + 0.005),
        density_override=cfg.scene.density_override,
        pusher_radius=cfg.scene.pusher_radius,
        timestep=0.002,
    )
    W = build_world(xml, settle_steps=cfg.scene.settle_steps)

    z_settled = float(W.mjx_data_template.qpos[W.object_qpos_adr + 2])
    cost_cfg = replace(cfg.cost, z_settled=z_settled)

    mj_data = mujoco.MjData(W.mj_model)
    mj_data.qpos[:] = np.array(W.mjx_data_template.qpos)
    mj_data.qvel[:] = np.array(W.mjx_data_template.qvel)
    mj_data.mocap_pos[:] = np.array(W.mjx_data_template.mocap_pos)
    mujoco.mj_forward(W.mj_model, mj_data)
    mjx_data_now = mjx.put_data(W.mj_model, mj_data)

    return cfg, W, poly, cost_cfg, mjx_data_now


def settled_report(W, mass_label="bleach"):
    z = float(W.mjx_data_template.qpos[W.object_qpos_adr + 2])
    quat = np.array(W.mjx_data_template.qpos[W.object_qpos_adr + 3 : W.object_qpos_adr + 7])
    xy = np.array(W.mjx_data_template.qpos[W.object_qpos_adr : W.object_qpos_adr + 2])
    yaw = float(np.arctan2(
        2 * (quat[0] * quat[3] + quat[1] * quat[2]),
        1 - 2 * (quat[2] ** 2 + quat[3] ** 2)
    ))
    mass = float(W.mj_model.body_mass[W.object_body_id])
    print(f"  [{mass_label}] settled: mass={mass:.4f}kg  xy=({xy[0]:+.4f},{xy[1]:+.4f})  "
          f"z={z:.4f}  yaw={yaw:+.4f}rad")
    return dict(mass=mass, settled_xy=xy.tolist(), settled_z=z, settled_yaw=yaw)


def run_cem(K, N_iter, n_seeds, cfg, W, poly, cost_cfg, mjx_data_now,
            do_warmup=True):
    """Run CEM with given (K, N_iter) for n_seeds different random seeds.
    Returns dict of arrays."""
    poly_xy = jnp.asarray(poly.points)
    poly_n = jnp.asarray(poly.normals)
    goal_xy_j = jnp.array(GOAL_XY)
    goal_yaw_j = jnp.array(GOAL_YAW)

    cem_cfg = CemConfig(K=K, N_iter=N_iter)
    _, batched_rollout = make_rollout_fn(W.mjx_model, cfg.primitive,
                                          W.object_qpos_adr, W.mocap_id)
    cem_solve = make_cem_solver(batched_rollout, cem_cfg, cost_cfg)

    if do_warmup:
        t0 = time.time()
        info_w = cem_solve(mjx_data_now, poly_xy, poly_n, goal_xy_j, goal_yaw_j,
                            jax.random.PRNGKey(99999))
        info_w.best_cost.block_until_ready()
        warmup_ms = (time.time() - t0) * 1000
        print(f"    [warmup K={K} N={N_iter}: {warmup_ms:.0f} ms]")

    cost_curves = []   # list[ (N_iter,) ]
    best_costs = []    # list[ scalar ]
    best_actions = []  # list[ (3,) ]
    final_qpos_seqs = []  # list[ (2, 7) ]
    wall_times = []

    for seed in range(n_seeds):
        key = jax.random.PRNGKey(7 * seed + 1)
        t0 = time.time()
        info = cem_solve(mjx_data_now, poly_xy, poly_n, goal_xy_j, goal_yaw_j, key)
        info.best_cost.block_until_ready()
        wall_times.append(time.time() - t0)
        cost_curves.append(np.array(info.cost_history))
        best_costs.append(float(info.best_cost))
        best_actions.append(np.array(info.best_action))
        final_qpos_seqs.append(np.array(info.best_qpos_seq))

    return dict(
        cost_curves=np.array(cost_curves),  # (n_seeds, N_iter)
        best_costs=np.array(best_costs),    # (n_seeds,)
        best_actions=np.array(best_actions),  # (n_seeds, 3)
        final_qpos_seqs=np.array(final_qpos_seqs),  # (n_seeds, 2, 7)
        wall_times=np.array(wall_times),
        K=K, N_iter=N_iter,
        total_samples=K * N_iter,
    )


def run_random_shooting(K_total, n_seeds, cfg, W, poly, cost_cfg, mjx_data_now):
    """Pure uniform random shooting (no CEM refit) at K_total samples."""
    poly_xy = jnp.asarray(poly.points)
    poly_n = jnp.asarray(poly.normals)
    goal_xy_j = jnp.array(GOAL_XY)
    goal_yaw_j = jnp.array(GOAL_YAW)

    _, batched_rollout = make_rollout_fn(W.mjx_model, cfg.primitive,
                                          W.object_qpos_adr, W.mocap_id)

    cem_cfg_dummy = CemConfig()  # for the bounds only
    lo = jnp.array([cem_cfg_dummy.s_low, cem_cfg_dummy.theta_low, cem_cfg_dummy.d_low])
    hi = jnp.array([cem_cfg_dummy.s_high, cem_cfg_dummy.theta_high, cem_cfg_dummy.d_high])

    @jax.jit
    def shoot(mjd, key):
        actions = jax.random.uniform(key, (K_total, 3), minval=lo, maxval=hi)
        action_seq = actions[:, None, :]  # (K, 1, 3)
        qpos = batched_rollout(mjd, action_seq, poly_xy, poly_n)
        costs = batched_cost(qpos, action_seq, goal_xy_j, goal_yaw_j, cost_cfg)
        argmin = jnp.argmin(costs)
        return actions[argmin], costs[argmin], qpos[argmin], costs

    # warmup
    t0 = time.time()
    a_w, c_w, q_w, costs_w = shoot(mjx_data_now, jax.random.PRNGKey(99999))
    c_w.block_until_ready()
    print(f"    [random-shooting warmup K={K_total}: {(time.time()-t0)*1000:.0f} ms]")

    best_costs = []
    best_actions = []
    final_qpos_seqs = []
    wall_times = []
    all_costs_samples = None
    for seed in range(n_seeds):
        key = jax.random.PRNGKey(7 * seed + 11)
        t0 = time.time()
        a_b, c_b, q_b, all_costs = shoot(mjx_data_now, key)
        c_b.block_until_ready()
        wall_times.append(time.time() - t0)
        best_costs.append(float(c_b))
        best_actions.append(np.array(a_b))
        final_qpos_seqs.append(np.array(q_b))
        if all_costs_samples is None:
            all_costs_samples = np.array(all_costs)

    return dict(
        best_costs=np.array(best_costs),
        best_actions=np.array(best_actions),
        final_qpos_seqs=np.array(final_qpos_seqs),
        wall_times=np.array(wall_times),
        K_total=K_total,
    )


def sweep_cost_surface(K, cfg, W, poly, cost_cfg, mjx_data_now, save_dir=HERE):
    """Sample K uniform actions, evaluate cost, save 2D scatter PNGs."""
    poly_xy = jnp.asarray(poly.points)
    poly_n = jnp.asarray(poly.normals)
    goal_xy_j = jnp.array(GOAL_XY)
    goal_yaw_j = jnp.array(GOAL_YAW)
    _, batched_rollout = make_rollout_fn(W.mjx_model, cfg.primitive,
                                          W.object_qpos_adr, W.mocap_id)

    cem_cfg_dummy = CemConfig()
    lo = jnp.array([cem_cfg_dummy.s_low, cem_cfg_dummy.theta_low, cem_cfg_dummy.d_low])
    hi = jnp.array([cem_cfg_dummy.s_high, cem_cfg_dummy.theta_high, cem_cfg_dummy.d_high])

    @jax.jit
    def evaluate(mjd, key):
        actions = jax.random.uniform(key, (K, 3), minval=lo, maxval=hi)
        action_seq = actions[:, None, :]
        qpos = batched_rollout(mjd, action_seq, poly_xy, poly_n)
        costs = batched_cost(qpos, action_seq, goal_xy_j, goal_yaw_j, cost_cfg)
        return actions, qpos, costs

    t0 = time.time()
    actions, qpos, costs = evaluate(mjx_data_now, jax.random.PRNGKey(2026))
    costs.block_until_ready()
    print(f"    [cost-surface sweep K={K}: {(time.time()-t0)*1000:.0f} ms]")
    actions_np = np.array(actions)
    costs_np = np.array(costs)
    qpos_np = np.array(qpos)

    # Cap cost at 99th percentile for color stability (some samples explode)
    cmax = float(np.percentile(costs_np, 99))
    cmin = float(costs_np.min())
    print(f"    [cost surface: min={cmin:.3f}, median={np.median(costs_np):.3f}, "
          f"p99={cmax:.3f}, max={costs_np.max():.3f}]")
    n_finite = int(np.isfinite(costs_np).sum())
    print(f"    [{n_finite}/{K} costs are finite]")

    # Three 2D projections
    pairs = [
        ("s", "theta", 0, 1),
        ("s", "d", 0, 2),
        ("theta", "d", 1, 2),
    ]
    for xn, yn, xi, yi in pairs:
        plt.figure(figsize=(7, 6))
        sc = plt.scatter(actions_np[:, xi], actions_np[:, yi],
                         c=np.clip(costs_np, cmin, cmax),
                         cmap="viridis", s=3, alpha=0.6)
        plt.colorbar(sc, label=f"cost (clipped at p99={cmax:.2f})")
        # Highlight the best
        ib = int(np.argmin(costs_np))
        plt.scatter([actions_np[ib, xi]], [actions_np[ib, yi]],
                    c="red", s=100, marker="*",
                    label=f"best={costs_np[ib]:.3f}")
        plt.xlabel({"s": "s (arclength)", "theta": "θ (rad)", "d": "d (m)"}[xn])
        plt.ylabel({"s": "s (arclength)", "theta": "θ (rad)", "d": "d (m)"}[yn])
        plt.title(f"Cost surface scatter: {xn} vs {yn}  (n={K} uniform samples)")
        plt.legend()
        plt.tight_layout()
        outp = save_dir / f"cost_surface_{xn}_vs_{yn}.png"
        plt.savefig(outp, dpi=120)
        plt.close()
        print(f"    [saved {outp.name}]")

    return dict(
        actions=actions_np, costs=costs_np,
        final_qpos=qpos_np[:, -1, :],  # (K, 7) — final pose per sample
    )


def decompose_cost(action, qpos_seq, cost_cfg, goal_xy=GOAL_XY, goal_yaw=GOAL_YAW):
    """Decompose the cost into its individual terms for a single best action."""
    from model_push.planning.cost import _yaw_err, _tipping_score
    qpos_seq = np.asarray(qpos_seq)
    xy = qpos_seq[:, :2]
    z = qpos_seq[:, 2]
    quat = qpos_seq[:, 3:7]
    yaw = np.array([
        np.arctan2(
            2*(q[0]*q[3] + q[1]*q[2]),
            1 - 2*(q[2]**2 + q[3]**2)
        ) for q in quat
    ])
    goal_xy_a = np.array(goal_xy)
    pos_err = np.linalg.norm(xy - goal_xy_a[None, :], axis=1)
    pos_cost = cost_cfg.w_pos * pos_err[1:].mean() + cost_cfg.w_pos_terminal * pos_err[-1]**2
    yerr = 1.0 - np.cos(yaw - goal_yaw)
    yaw_cost = cost_cfg.w_yaw * yerr[1:].mean() + cost_cfg.w_yaw_terminal * yerr[-1]
    # tipping
    body_z = 1.0 - 2.0 * (quat[:, 1]**2 + quat[:, 2]**2)
    tip = np.clip(1.0 - body_z, 0.0, 2.0)
    tip_cost = cost_cfg.w_tipping * tip[1:].mean()
    z_excess = np.clip(z - (cost_cfg.z_settled + cost_cfg.z_max_extra), 0.0, None)
    z_cost = cost_cfg.w_z * (z_excess**2).mean()
    out = np.clip(np.linalg.norm(xy, axis=1) - cost_cfg.workspace_radius, 0.0, None)
    ws_cost = cost_cfg.w_workspace * (out**2).mean()
    d_cost = cost_cfg.w_d_reg * (np.atleast_1d(action[2])**2).mean()
    total = pos_cost + yaw_cost + tip_cost + z_cost + ws_cost + d_cost
    return dict(
        pos=float(pos_cost), yaw=float(yaw_cost), tipping=float(tip_cost),
        z=float(z_cost), workspace=float(ws_cost), d_reg=float(d_cost),
        total=float(total),
        terminal_pos_err=float(pos_err[-1]),
        terminal_yaw_err=float(abs(((yaw[-1] - goal_yaw + np.pi) % (2*np.pi)) - np.pi)),
        terminal_z=float(z[-1]),
    )


def main():
    print("\n" + "="*70)
    print(f"CEM scaling investigation: {OBJECT_ID}")
    print(f"Goal xy={GOAL_XY}, yaw={GOAL_YAW:.4f} rad")
    print("="*70)

    # ====== PART 1: build default-resolution scene (n_polygon=64) ======
    print("\n[1] Build bleach cleanser scene (n_polygon=64)...")
    cfg, W, poly, cost_cfg, mjx_data_now = build_scene(n_polygon_points=64)
    settled64 = settled_report(W, "n_poly=64")
    print(f"     polygon: n={poly.n}, perimeter={poly.perimeter:.4f} m, "
          f"z_slice={poly.z_slice:.4f}")

    # Initial pose vs goal
    init_xy = np.array(W.mjx_data_template.qpos[W.object_qpos_adr : W.object_qpos_adr + 2])
    init_pos_err = float(np.linalg.norm(init_xy - np.array(GOAL_XY)))
    init_yaw = settled64["settled_yaw"]
    init_yaw_err = float(abs(((init_yaw - GOAL_YAW + np.pi) % (2 * np.pi)) - np.pi))
    print(f"     initial pos_err={init_pos_err:.4f} m, yaw_err={init_yaw_err:.4f} rad")

    results = {
        "problem": {
            "object": OBJECT_ID,
            "goal_xy": list(GOAL_XY),
            "goal_yaw": GOAL_YAW,
            "density_override": DENSITY,
            "settle_steps": SETTLE_STEPS,
            "init_pos_err": init_pos_err,
            "init_yaw_err": init_yaw_err,
        },
        "scene_n_poly_64": settled64 | dict(poly_n=poly.n,
                                            poly_perimeter=poly.perimeter),
    }

    # ====== PART 2: CEM scaling sweep ======
    print("\n[2] CEM scaling at n_polygon=64, 5 seeds per config...")
    n_seeds = 5
    cem_configs = [
        (2048, 12),
        (4096, 20),
        (8192, 30),
        (16384, 30),
        (32768, 50),
    ]
    cem_runs = {}
    for K, N in cem_configs:
        label = f"K{K}_N{N}"
        print(f"\n  -- CEM K={K}  N_iter={N}  (total_samples={K*N}) --")
        try:
            r = run_cem(K, N, n_seeds, cfg, W, poly, cost_cfg, mjx_data_now)
        except Exception as e:
            print(f"    FAILED: {type(e).__name__}: {e}")
            cem_runs[label] = {"error": str(e), "K": K, "N_iter": N}
            # Force gc/GPU release
            gc.collect()
            jax.clear_caches()
            continue
        # Print per-seed summary
        for i in range(n_seeds):
            curve = r["cost_curves"][i]
            init_c = float(curve[0])
            final_c = float(curve[-1])
            descent_pct = 100 * (init_c - final_c) / max(init_c, 1e-6)
            print(f"    seed {i}: init={init_c:.4f}  final={final_c:.4f}  "
                  f"best={r['best_costs'][i]:.4f}  descent={descent_pct:.2f}%  "
                  f"wall={r['wall_times'][i]*1000:.0f}ms")
        med_best = float(np.median(r["best_costs"]))
        med_descent = float(np.median(
            100 * (r["cost_curves"][:, 0] - r["cost_curves"][:, -1]) /
            np.clip(r["cost_curves"][:, 0], 1e-6, None)
        ))
        print(f"    => median_best={med_best:.4f}  median_descent={med_descent:.2f}%  "
              f"median_wall={float(np.median(r['wall_times']))*1000:.0f}ms")
        cem_runs[label] = dict(
            K=K, N_iter=N, total_samples=K * N,
            cost_curves=r["cost_curves"].tolist(),
            best_costs=r["best_costs"].tolist(),
            best_actions=r["best_actions"].tolist(),
            best_final_qpos=r["final_qpos_seqs"].tolist(),
            wall_times_s=r["wall_times"].tolist(),
            median_best=med_best,
            median_descent_pct=med_descent,
            median_wall_s=float(np.median(r["wall_times"])),
        )
        # GC + JIT cache after large runs to reclaim GPU memory
        gc.collect()
        jax.clear_caches()
    results["cem_runs_n_poly_64"] = cem_runs

    # ====== PART 3: pure random shooting at K=32768 ======
    print("\n[3] Pure random shooting at K_total=32768, n_seeds=5...")
    try:
        rs = run_random_shooting(32768, n_seeds, cfg, W, poly, cost_cfg, mjx_data_now)
        for i in range(n_seeds):
            print(f"    seed {i}: best={rs['best_costs'][i]:.4f}  "
                  f"wall={rs['wall_times'][i]*1000:.0f}ms")
        med_rs = float(np.median(rs["best_costs"]))
        print(f"    => median_best_random_shoot={med_rs:.4f}")
        results["random_shoot_K32768"] = dict(
            K_total=32768,
            best_costs=rs["best_costs"].tolist(),
            best_actions=rs["best_actions"].tolist(),
            best_final_qpos=rs["final_qpos_seqs"].tolist(),
            wall_times_s=rs["wall_times"].tolist(),
            median_best=med_rs,
            median_wall_s=float(np.median(rs["wall_times"])),
        )
    except Exception as e:
        print(f"    FAILED: {type(e).__name__}: {e}")
        results["random_shoot_K32768"] = {"error": str(e)}
    gc.collect()
    jax.clear_caches()

    # ====== PART 4: cost-surface visualization (10k uniform samples) ======
    print("\n[4] Cost-surface visualization, 10k uniform samples...")
    try:
        surface = sweep_cost_surface(10_000, cfg, W, poly, cost_cfg, mjx_data_now)
        results["cost_surface_10k"] = dict(
            n=int(surface["actions"].shape[0]),
            cost_min=float(surface["costs"].min()),
            cost_median=float(np.median(surface["costs"])),
            cost_p25=float(np.percentile(surface["costs"], 25)),
            cost_p75=float(np.percentile(surface["costs"], 75)),
            cost_p99=float(np.percentile(surface["costs"], 99)),
            cost_max=float(surface["costs"].max()),
            n_finite=int(np.isfinite(surface["costs"]).sum()),
            best_action=surface["actions"][int(np.argmin(surface["costs"]))].tolist(),
        )
    except Exception as e:
        print(f"    FAILED: {type(e).__name__}: {e}")
        results["cost_surface_10k"] = {"error": str(e)}
    gc.collect()
    jax.clear_caches()

    # ====== PART 5: finer polygon resolutions ======
    print("\n[5] Test n_polygon ∈ {256, 512} ...")
    poly_runs = {}
    for n_poly in [256, 512]:
        print(f"\n  -- n_polygon={n_poly} --")
        try:
            cfg_p, Wp, poly_p, cost_cfg_p, mjx_data_p = build_scene(n_polygon_points=n_poly)
            settled_p = settled_report(Wp, f"n_poly={n_poly}")
            print(f"     polygon: n={poly_p.n}, perimeter={poly_p.perimeter:.4f}")
            # Use K=8192, N=30 — a healthy budget without going overboard
            r = run_cem(8192, 30, n_seeds, cfg_p, Wp, poly_p, cost_cfg_p, mjx_data_p)
            for i in range(n_seeds):
                curve = r["cost_curves"][i]
                print(f"    seed {i}: init={float(curve[0]):.4f}  "
                      f"final={float(curve[-1]):.4f}  best={r['best_costs'][i]:.4f}  "
                      f"wall={r['wall_times'][i]*1000:.0f}ms")
            med_best = float(np.median(r["best_costs"]))
            med_descent = float(np.median(
                100 * (r["cost_curves"][:, 0] - r["cost_curves"][:, -1]) /
                np.clip(r["cost_curves"][:, 0], 1e-6, None)
            ))
            print(f"    => median_best={med_best:.4f}  median_descent={med_descent:.2f}%")
            poly_runs[f"n_poly_{n_poly}"] = dict(
                n_poly=n_poly,
                poly_perimeter=poly_p.perimeter,
                settled=settled_p,
                K=8192, N_iter=30,
                cost_curves=r["cost_curves"].tolist(),
                best_costs=r["best_costs"].tolist(),
                best_actions=r["best_actions"].tolist(),
                best_final_qpos=r["final_qpos_seqs"].tolist(),
                wall_times_s=r["wall_times"].tolist(),
                median_best=med_best,
                median_descent_pct=med_descent,
            )
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"    FAILED: {type(e).__name__}: {e}")
            poly_runs[f"n_poly_{n_poly}"] = {"error": str(e), "n_poly": n_poly}
        gc.collect()
        jax.clear_caches()
    results["poly_resolution_runs"] = poly_runs

    # ====== PART 6: best action diagnosis ======
    print("\n[6] Diagnose best action found across ALL runs...")
    all_best = []  # (cost, action, qpos_seq, source)
    for label, run_data in cem_runs.items():
        if "error" in run_data:
            continue
        bcosts = np.array(run_data["best_costs"])
        bactions = np.array(run_data["best_actions"])
        bqpos = np.array(run_data["best_final_qpos"])
        for i in range(len(bcosts)):
            all_best.append((float(bcosts[i]), bactions[i], bqpos[i],
                            f"cem_{label}_seed{i}"))
    if "random_shoot_K32768" in results and "error" not in results["random_shoot_K32768"]:
        rs_costs = np.array(results["random_shoot_K32768"]["best_costs"])
        rs_actions = np.array(results["random_shoot_K32768"]["best_actions"])
        rs_qpos = np.array(results["random_shoot_K32768"]["best_final_qpos"])
        for i in range(len(rs_costs)):
            all_best.append((float(rs_costs[i]), rs_actions[i], rs_qpos[i],
                            f"random_shoot_seed{i}"))
    for label, run_data in poly_runs.items():
        if "error" in run_data:
            continue
        bcosts = np.array(run_data["best_costs"])
        bactions = np.array(run_data["best_actions"])
        bqpos = np.array(run_data["best_final_qpos"])
        for i in range(len(bcosts)):
            all_best.append((float(bcosts[i]), bactions[i], bqpos[i],
                            f"cem_{label}_seed{i}"))

    if all_best:
        all_best.sort(key=lambda x: x[0])
        best_cost, best_action, best_qpos_seq, best_source = all_best[0]
        print(f"  GLOBAL BEST across all {len(all_best)} runs:")
        print(f"    source={best_source}")
        print(f"    cost={best_cost:.4f}")
        print(f"    action: s={best_action[0]:.4f}  θ={best_action[1]:+.4f} rad "
              f"({np.degrees(best_action[1]):+.1f}°)  d={best_action[2]:.4f} m")
        # Predicted final pose
        pred_final = best_qpos_seq[-1]
        pred_xy = pred_final[:2]
        pred_z = float(pred_final[2])
        pred_quat = pred_final[3:7]
        pred_yaw = float(np.arctan2(
            2 * (pred_quat[0] * pred_quat[3] + pred_quat[1] * pred_quat[2]),
            1 - 2 * (pred_quat[2] ** 2 + pred_quat[3] ** 2)
        ))
        pos_err = float(np.linalg.norm(pred_xy - np.array(GOAL_XY)))
        yaw_err = float(abs(((pred_yaw - GOAL_YAW + np.pi) % (2 * np.pi)) - np.pi))
        print(f"    MJX predicted final xy=({pred_xy[0]:+.4f},{pred_xy[1]:+.4f})  "
              f"z={pred_z:.4f}  yaw={pred_yaw:+.4f}")
        print(f"    -> pos_err={pos_err:.4f} m  yaw_err={yaw_err:.4f} rad "
              f"({np.degrees(yaw_err):+.1f}°)")
        # Interior or degenerate?
        d_max = 0.025
        is_degenerate_d = float(best_action[2]) < 0.002
        is_corner_s = float(best_action[0]) < 1e-3 or float(best_action[0]) > 1 - 1e-3
        print(f"    Interior? d={best_action[2]:.4f} (d_max={d_max:.4f}, "
              f"degenerate={is_degenerate_d}), s_corner={is_corner_s}, "
              f"|θ|={abs(float(best_action[1])):.3f}")
        # Decompose cost
        decomp = decompose_cost(best_action, best_qpos_seq, cost_cfg)
        print(f"    Cost decomposition:")
        for k, v in decomp.items():
            print(f"      {k:>20s} = {v:.4f}")
        # Lower bound: how much pos_err would we need at d_max to reach the goal?
        print(f"\n    Goal pos_err to overcome: {init_pos_err:.4f} m")
        print(f"    d_max: {d_max:.4f} m -> theoretically reachable: "
              f"{init_pos_err <= d_max}")
        results["global_best"] = dict(
            source=best_source,
            cost=best_cost,
            action=best_action.tolist(),
            pred_final_xy=pred_xy.tolist(),
            pred_final_z=pred_z,
            pred_final_yaw=pred_yaw,
            pos_err=pos_err,
            yaw_err=yaw_err,
            cost_decomposition=decomp,
            is_d_degenerate=is_degenerate_d,
            theoretical_reachable_xy=init_pos_err <= d_max,
            d_max=d_max,
        )

    # ====== PART 7: produce summary plots ======
    print("\n[7] Saving convergence + scaling plots...")
    # 7a) Convergence curves: median ± p25/p75 across seeds for each config
    plt.figure(figsize=(10, 6))
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(cem_configs)))
    for col, (K, N) in zip(colors, cem_configs):
        label = f"K{K}_N{N}"
        run_data = cem_runs.get(label, {})
        if "cost_curves" not in run_data:
            continue
        curves = np.array(run_data["cost_curves"])  # (n_seeds, N)
        med = np.median(curves, axis=0)
        p25 = np.percentile(curves, 25, axis=0)
        p75 = np.percentile(curves, 75, axis=0)
        xs = np.arange(1, N + 1)
        plt.plot(xs, med, color=col, lw=2,
                 label=f"K={K} N={N} (samples={K*N//1000}k)")
        plt.fill_between(xs, p25, p75, color=col, alpha=0.15)
    # Random-shooting horizontal line
    if "random_shoot_K32768" in results and "median_best" in results["random_shoot_K32768"]:
        rs_med = results["random_shoot_K32768"]["median_best"]
        plt.axhline(rs_med, color="red", linestyle="--",
                    label=f"random shoot K=32768 (med={rs_med:.3f})")
    plt.xlabel("CEM iteration")
    plt.ylabel("Running-best cost")
    plt.title(f"CEM convergence (median ± p25/p75 across 5 seeds, {OBJECT_ID})")
    plt.legend(loc="upper right", fontsize=9)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    out_conv = HERE / "cem_convergence_curves.png"
    plt.savefig(out_conv, dpi=120)
    plt.close()
    print(f"    saved {out_conv.name}")

    # 7b) Final cost vs total compute (K*N) — log-x scatter
    plt.figure(figsize=(8, 6))
    xs, ys, lbls = [], [], []
    for K, N in cem_configs:
        run_data = cem_runs.get(f"K{K}_N{N}", {})
        if "best_costs" not in run_data:
            continue
        xs.append(K * N)
        ys.append(np.array(run_data["best_costs"]))
        lbls.append(f"K{K}\nN{N}")
    for x, y, lbl in zip(xs, ys, lbls):
        plt.scatter([x] * len(y), y, alpha=0.6, s=30, label=lbl)
    if "random_shoot_K32768" in results and "median_best" in results["random_shoot_K32768"]:
        rs = results["random_shoot_K32768"]
        plt.scatter([rs["K_total"]] * len(rs["best_costs"]),
                    rs["best_costs"], color="red", marker="x", s=60,
                    label="random shoot")
    plt.xscale("log")
    plt.xlabel("Total samples evaluated (K × N_iter)")
    plt.ylabel("Final best cost (per seed)")
    plt.title("CEM final cost vs total compute budget")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3, which="both")
    plt.tight_layout()
    out_scl = HERE / "cem_scaling_summary.png"
    plt.savefig(out_scl, dpi=120)
    plt.close()
    print(f"    saved {out_scl.name}")

    # ====== PART 8: save JSON ======
    print(f"\n[8] Writing {RESULTS_JSON} ...")
    with RESULTS_JSON.open("w") as f:
        json.dump(results, f, indent=2)
    print("    done.")

    # ====== Final compact table ======
    print("\n" + "="*70)
    print("FINAL TABLE: CEM (n_poly=64) scaling")
    print("="*70)
    print(f"  {'config':>15s} | {'med_best':>10s} | {'med_descent%':>12s} | "
          f"{'med_wall_s':>10s} | {'total_samples':>13s}")
    print("  " + "-" * 70)
    for K, N in cem_configs:
        r = cem_runs.get(f"K{K}_N{N}", {})
        if "median_best" in r:
            print(f"  K={K:>5d} N={N:>3d} | {r['median_best']:>10.4f} | "
                  f"{r['median_descent_pct']:>12.2f} | {r['median_wall_s']:>10.3f} | "
                  f"{K*N:>13d}")
        else:
            err = r.get("error", "?")[:40]
            print(f"  K={K:>5d} N={N:>3d} | FAILED: {err}")
    if "random_shoot_K32768" in results and "median_best" in results["random_shoot_K32768"]:
        rs = results["random_shoot_K32768"]
        print(f"  {'random_shoot':>15s} | {rs['median_best']:>10.4f} | "
              f"{'n/a':>12s} | {rs['median_wall_s']:>10.3f} | "
              f"{rs['K_total']:>13d}")
    print()
    print("Polygon-resolution sweep (K=8192 N=30):")
    print(f"  {'config':>15s} | {'poly_perim':>10s} | {'med_best':>10s} | "
          f"{'med_descent%':>12s}")
    print(f"  {'n_poly=64':>15s} | {poly.perimeter:>10.4f} | "
          f"{cem_runs.get('K8192_N30', {}).get('median_best', float('nan')):>10.4f} | "
          f"{cem_runs.get('K8192_N30', {}).get('median_descent_pct', float('nan')):>12.2f}")
    for n in [256, 512]:
        r = poly_runs.get(f"n_poly_{n}", {})
        if "median_best" in r:
            print(f"  {'n_poly='+str(n):>15s} | {r['poly_perimeter']:>10.4f} | "
                  f"{r['median_best']:>10.4f} | {r['median_descent_pct']:>12.2f}")
        else:
            print(f"  {'n_poly='+str(n):>15s} | FAILED: {r.get('error', '?')[:40]}")
    print()


if __name__ == "__main__":
    main()
