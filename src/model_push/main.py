"""Main entry point: load YCB object, run MPPI-MPC loop, optionally
visualize with rerun and play back in mujoco.viewer."""
from __future__ import annotations
import time
from dataclasses import replace

import jax, jax.numpy as jnp
import mujoco, mujoco.mjx as mjx
import numpy as np
import rerun as rr
import tyro

from .assets.mesh_utils import load_mesh, support_polygon
from .assets.scene_xml import build_scene_xml
from .assets.ycb import load_object
from .config import CLI
from .pcd import sample_surface
from .physics.execute import execute_primitive
from .physics.mjx_world import build_world
from .physics.pusher_primitive import quat_to_yaw
from .physics.rollout import make_rollout_fn
from .planning.action_sampler import init_mean, shift_mean
from .planning.cem import CemConfig, make_cem_solver
from .planning.cem_cpu import cem_cpu_single_push
from .planning.cost import CostConfig
from .planning.mppi import make_mppi_step
from .viz import rerun_logger as rrl


def run(cfg: CLI):
    print(f"=== model_push: object={cfg.scene.object} goal_xy={cfg.run.goal_xy} "
          f"goal_yaw={cfg.run.goal_yaw} ===")

    # --- 1. Load object + mesh + polygon
    obj = load_object(cfg.scene.object)
    mesh = load_mesh(obj.collision_mesh, scale=obj.scale)
    visual_mesh = load_mesh(obj.visual_mesh, scale=obj.scale)
    poly = support_polygon(mesh, z_offset=cfg.scene.polygon_z_offset,
                           n_points=cfg.scene.n_polygon_points)
    pcd = sample_surface(visual_mesh, n=1024)
    print(f"  loaded: extent={obj.extent} polygon n={poly.n} perimeter={poly.perimeter:.4f}m")

    # --- 2. Build MuJoCo scene + MJX
    xml = build_scene_xml(
        obj,
        initial_pos=(0.0, 0.0, obj.extent[2] / 2 + 0.005),
        density_override=cfg.scene.density_override,
        pusher_radius=cfg.scene.pusher_radius,
        timestep=0.002,
    )
    W = build_world(xml, settle_steps=cfg.scene.settle_steps)
    z_settled = float(W.mjx_data_template.qpos[W.object_qpos_adr + 2])
    print(f"  mjx world built. Object settled at z={z_settled:.4f}, "
          f"mass={float(W.mj_model.body_mass[W.object_body_id]):.4f}kg")

    poly_xy = jnp.asarray(poly.points)
    poly_n = jnp.asarray(poly.normals)

    # --- 3. Compile JIT functions
    rollout_fn, batched_rollout_fn = make_rollout_fn(
        W.mjx_model, cfg.primitive, W.object_qpos_adr, W.mocap_id
    )
    cost_cfg = replace(cfg.cost, z_settled=z_settled)
    mppi_step = make_mppi_step(batched_rollout_fn, cfg.mppi, cfg.sampler, cost_cfg)
    print(f"  MPPI: K={cfg.mppi.K} H={cfg.mppi.H} N_inner={cfg.mppi.N_inner} λ={cfg.mppi.lambda_}")

    # --- 4. Init rerun if enabled
    if cfg.run.rerun:
        rrl.init("push_mpc", cfg.run.rerun_addr, cfg.run.rerun_save)
        rrl.log_static_scene(cost_cfg.workspace_radius)
        # Initial object: translucent BLUE ghost at the settled starting pose
        init_xyz = np.array(W.mjx_data_template.qpos[W.object_qpos_adr : W.object_qpos_adr + 3])
        init_quat = np.array(W.mjx_data_template.qpos[W.object_qpos_adr + 3 : W.object_qpos_adr + 7])
        rrl.log_initial_object(init_xyz, init_quat, visual_mesh, pcd, poly.points, poly.z_slice)
        # Goal object: translucent GREEN ghost at the goal pose
        rrl.log_goal_object(np.array(cfg.run.goal_xy), float(cfg.run.goal_yaw),
                            z=z_settled, mesh=visual_mesh, pcd=pcd,
                            polygon_xy=poly.points, z_slice=poly.z_slice)
        # Current (animated) object: ORANGE solid that moves through the trajectory
        rrl.log_current_object_setup(visual_mesh, pcd, poly.points, poly.z_slice)
        # Seed the initial transform so the orange mesh is visible from t=0
        rrl.set_step(0)
        rrl.set_physics_time(0.0)
        rrl.log_object_pose(init_xyz, init_quat)

    # --- 5. Outer MPC loop
    key = jax.random.PRNGKey(cfg.run.seed)
    mean = init_mean(cfg.mppi.H, cfg.sampler, key)
    goal_xy = jnp.array(cfg.run.goal_xy)
    goal_yaw_j = jnp.array(cfg.run.goal_yaw)

    # Maintain a "real" mujoco MjData on CPU. After MPPI plans, we execute
    # one primitive on this CPU model (recording substeps), then convert back
    # to mjx for the next planner iter.
    mj_data = mujoco.MjData(W.mj_model)
    mj_data.qpos[:] = np.array(W.mjx_data_template.qpos)
    mj_data.qvel[:] = np.array(W.mjx_data_template.qvel)
    mj_data.mocap_pos[:] = np.array(W.mjx_data_template.mocap_pos)
    mujoco.mj_forward(W.mj_model, mj_data)

    executed_qpos = []   # list of (T_i, nq) — concatenated for playback
    executed_mocap = []
    iter_times = []
    phys_time_accum = 0.0  # accumulated physics_time for rerun timeline

    # Optional JIT warm-up: run one MPPI optimization on the initial state
    # without executing, so the real iters below see a cached graph.
    if cfg.run.jit_warmup:
        warm_key = jax.random.fold_in(key, 9999)
        mjx_data_warm = mjx.put_data(W.mj_model, mj_data)
        t0 = time.time()
        _wm, _wi, _wis = mppi_step(mjx_data_warm, mean, poly_xy, poly_n,
                                   goal_xy, goal_yaw_j, warm_key)
        _wm.block_until_ready()
        print(f"  [JIT warm-up: {(time.time()-t0)*1000:.0f} ms]")

    for outer in range(cfg.run.max_mpc_iter):
        # Current object pose
        obj_xy = mj_data.qpos[W.object_qpos_adr : W.object_qpos_adr + 2].copy()
        obj_quat = mj_data.qpos[W.object_qpos_adr + 3 : W.object_qpos_adr + 7].copy()
        obj_yaw_now = float(np.arctan2(
            2 * (obj_quat[0] * obj_quat[3] + obj_quat[1] * obj_quat[2]),
            1 - 2 * (obj_quat[2] ** 2 + obj_quat[3] ** 2)
        ))
        pos_err = float(np.linalg.norm(obj_xy - np.array(cfg.run.goal_xy)))
        yaw_err = float(abs(((obj_yaw_now - cfg.run.goal_yaw + np.pi) % (2 * np.pi)) - np.pi))
        # Convergence check
        if pos_err < cfg.run.pos_tol and yaw_err < cfg.run.yaw_tol:
            print(f"  CONVERGED at outer iter {outer}: pos_err={pos_err:.4f}m yaw_err={yaw_err:.4f}rad")
            break
        # Workspace check
        if pos_err > cost_cfg.workspace_radius:
            print(f"  WORKSPACE EXIT at outer iter {outer}: |xy|={pos_err:.4f}m")
            break

        # Plan
        key, sub_key = jax.random.split(key)
        # Sync mjx data from native mj data for the planner
        mjx_data_now = mjx.put_data(W.mj_model, mj_data)
        t0 = time.time()
        new_mean, info, _infos = mppi_step(
            mjx_data_now, mean, poly_xy, poly_n, goal_xy, goal_yaw_j, sub_key
        )
        new_mean.block_until_ready()
        iter_time = time.time() - t0
        iter_times.append(iter_time)

        # Pick the first action to execute. In take_best mode, use the
        # best-cost individual sample seen across all inner iters instead of
        # the weighted mean (the mean can be misleading when uniform
        # exploration mixes diverse samples).
        if cfg.mppi.take_best:
            first_action = np.array(info.running_best_action[0])
        else:
            first_action = np.array(new_mean[0])

        # Log this MPC iteration to rerun
        if cfg.run.rerun:
            rrl.set_step(outer)
            rrl.log_object_pose(obj_xy_3d := np.array(mj_data.qpos[W.object_qpos_adr : W.object_qpos_adr + 3]),
                                np.array(obj_quat))
            rrl.log_scalars(outer, pos_err=pos_err, yaw_err=yaw_err,
                            mppi_iter_sec=iter_time,
                            best_cost=float(info.best_cost),
                            mean_cost=float(info.mean_cost))
            rrl.log_sampled_trajectories(np.array(info.sampled_qpos),
                                         np.array(info.sampled_costs))

        # Execute the first action in native MuJoCo (records all substeps)
        rec = execute_primitive(W.mj_model, mj_data, first_action,
                                poly.points, poly.normals, cfg.primitive,
                                W.mocap_id, W.object_qpos_adr)
        executed_qpos.append(rec.qpos_seq)
        executed_mocap.append(rec.mocap_seq)

        # Log chosen action's contact + arrow + every substep of the execution
        if cfg.run.rerun:
            arrow_scale = 2.5 if cfg.mppi.H == 1 else 1.0  # bolder for single-push mode
            rrl.log_chosen_action(rec.contact_world, rec.push_dir_world, rec.d,
                                  cfg.primitive.push_z, thickness_scale=arrow_scale)
            phys_time_accum = rrl.log_execution_substeps(
                rec.qpos_seq, rec.mocap_seq, dt=W.timestep,
                object_qpos_adr=W.object_qpos_adr, mocap_id=W.mocap_id,
                pusher_radius=cfg.scene.pusher_radius,
                start_outer=outer, physics_time_offset=phys_time_accum, stride=2,
            )
            rrl.log_object_trail(executed_qpos, W.object_qpos_adr)

        # Reporting
        print(f"  iter {outer:2d}: pos_err={pos_err:.4f}m yaw_err={yaw_err:.4f}rad "
              f"action=(s={first_action[0]:.3f},θ={first_action[1]:+.2f},d={first_action[2]:.3f}) "
              f"best_cost={float(info.best_cost):.2f} mppi={iter_time*1000:.0f}ms")

        # Shift mean for next iter (warm start)
        key, sub_key2 = jax.random.split(key)
        mean = shift_mean(new_mean, cfg.sampler, sub_key2)
    else:
        print(f"  MAX ITER reached ({cfg.run.max_mpc_iter})")

    # --- 6. Final summary
    obj_xy_final = mj_data.qpos[W.object_qpos_adr : W.object_qpos_adr + 2]
    obj_quat_final = mj_data.qpos[W.object_qpos_adr + 3 : W.object_qpos_adr + 7]
    obj_yaw_final = float(np.arctan2(
        2 * (obj_quat_final[0] * obj_quat_final[3] + obj_quat_final[1] * obj_quat_final[2]),
        1 - 2 * (obj_quat_final[2] ** 2 + obj_quat_final[3] ** 2)
    ))
    pos_err_final = float(np.linalg.norm(obj_xy_final - np.array(cfg.run.goal_xy)))
    yaw_err_final = float(abs(((obj_yaw_final - cfg.run.goal_yaw + np.pi) % (2 * np.pi)) - np.pi))
    if iter_times:
        ts_ms = np.array(iter_times) * 1000
        warm = ts_ms[1:] if len(ts_ms) > 1 else ts_ms
        print(f"=== DONE: pos_err={pos_err_final:.4f}m yaw_err={yaw_err_final:.4f}rad "
              f"iters={len(iter_times)} ===")
        print(f"    Per-MPC-iter wall time: first {ts_ms[0]:.0f} ms (incl. JIT), "
              f"warm {warm.mean():.0f} ± {warm.std():.0f} ms (median {np.median(warm):.0f} ms, "
              f"n={len(warm)})")
        print(f"    MPPI config: K={cfg.mppi.K} × H={cfg.mppi.H} × N_inner={cfg.mppi.N_inner}")
    else:
        print(f"=== DONE: pos_err={pos_err_final:.4f}m yaw_err={yaw_err_final:.4f}rad "
              f"iters=0 ===")

    # --- 7. Playback
    if cfg.run.viewer and executed_qpos:
        from .viz.viewer_playback import playback
        full_qpos = np.concatenate(executed_qpos, axis=0)
        full_mocap = np.concatenate(executed_mocap, axis=0)
        playback(W.mj_model, full_qpos, full_mocap, dt=W.timestep, slowdown=1.0)

    return {
        "pos_err_final": pos_err_final,
        "yaw_err_final": yaw_err_final,
        "n_outer": len(iter_times),
        "iter_times_ms": [t * 1000 for t in iter_times],
        "executed_qpos": executed_qpos,
        "executed_mocap": executed_mocap,
    }


def run_cem_single(cfg: CLI, cem_cfg: CemConfig | None = None):
    """Optimize ONE push primitive with Cross-Entropy Method.

    Principled — no warm-start, no hand-crafted Gaussian priors. Iter 0 is
    pure uniform sampling across the full (s, θ, d) box; later iters fit an
    elite-Gaussian. Tracks the running-best sample seen across all iters and
    executes it. Prints cost-descent history so convergence is visible.
    """
    cem_cfg = cem_cfg or CemConfig()
    print(f"=== CEM single-push: object={cfg.scene.object} "
          f"goal_xy={cfg.run.goal_xy} goal_yaw={cfg.run.goal_yaw} ===")
    print(f"    CEM: K={cem_cfg.K} samples × N_iter={cem_cfg.N_iter} iters, "
          f"elite_frac={cem_cfg.elite_frac}, uniform_mix={cem_cfg.uniform_mix}")
    print(f"    Action box: s∈[{cem_cfg.s_low},{cem_cfg.s_high}] "
          f"θ∈[{cem_cfg.theta_low:.3f},{cem_cfg.theta_high:.3f}] "
          f"d∈[{cem_cfg.d_low},{cem_cfg.d_high}]")

    # --- 1. Setup (mirrors run())
    obj = load_object(cfg.scene.object)
    mesh = load_mesh(obj.collision_mesh, scale=obj.scale)
    visual_mesh = load_mesh(obj.visual_mesh, scale=obj.scale)
    poly = support_polygon(mesh, z_offset=cfg.scene.polygon_z_offset,
                           n_points=cfg.scene.n_polygon_points)
    pcd = sample_surface(visual_mesh, n=1024)
    xml = build_scene_xml(
        obj,
        initial_pos=(0.0, 0.0, obj.extent[2] / 2 + 0.005),
        density_override=cfg.scene.density_override,
        pusher_radius=cfg.scene.pusher_radius,
        timestep=0.002,
    )
    W = build_world(xml, settle_steps=cfg.scene.settle_steps)
    z_settled = float(W.mjx_data_template.qpos[W.object_qpos_adr + 2])
    print(f"    Object settled z={z_settled:.4f}, "
          f"mass={float(W.mj_model.body_mass[W.object_body_id]):.4f} kg")

    poly_xy = jnp.asarray(poly.points)
    poly_n = jnp.asarray(poly.normals)
    cost_cfg = replace(cfg.cost, z_settled=z_settled)

    # Build rollout with H=1 (single push primitive)
    _, batched_rollout = make_rollout_fn(W.mjx_model, cfg.primitive,
                                         W.object_qpos_adr, W.mocap_id)
    cem_solve = make_cem_solver(batched_rollout, cem_cfg, cost_cfg)

    # --- 2. Initial state
    mj_data = mujoco.MjData(W.mj_model)
    mj_data.qpos[:] = np.array(W.mjx_data_template.qpos)
    mj_data.qvel[:] = np.array(W.mjx_data_template.qvel)
    mj_data.mocap_pos[:] = np.array(W.mjx_data_template.mocap_pos)
    mujoco.mj_forward(W.mj_model, mj_data)

    init_xy = mj_data.qpos[W.object_qpos_adr : W.object_qpos_adr + 2].copy()
    init_quat = mj_data.qpos[W.object_qpos_adr + 3 : W.object_qpos_adr + 7].copy()
    init_yaw = float(np.arctan2(
        2 * (init_quat[0] * init_quat[3] + init_quat[1] * init_quat[2]),
        1 - 2 * (init_quat[2] ** 2 + init_quat[3] ** 2)
    ))
    goal_xy = jnp.array(cfg.run.goal_xy)
    goal_yaw_j = jnp.array(cfg.run.goal_yaw)
    init_pos_err = float(np.linalg.norm(init_xy - np.array(cfg.run.goal_xy)))
    init_yaw_err = float(abs(((init_yaw - cfg.run.goal_yaw + np.pi) % (2 * np.pi)) - np.pi))
    print(f"    Initial:  pos_err={init_pos_err:.4f}m  yaw_err={init_yaw_err:.4f}rad")

    # --- 3. JIT warm-up (don't count)
    mjx_data_now = mjx.put_data(W.mj_model, mj_data)
    print("    JIT warm-up...")
    t0 = time.time()
    _ = cem_solve(mjx_data_now, poly_xy, poly_n, goal_xy, goal_yaw_j,
                  jax.random.PRNGKey(123))
    _.best_cost.block_until_ready()
    print(f"    JIT warm-up: {(time.time()-t0)*1000:.0f} ms")

    # --- 4. Solve (measured)
    key = jax.random.PRNGKey(cfg.run.seed)
    t0 = time.time()
    info = cem_solve(mjx_data_now, poly_xy, poly_n, goal_xy, goal_yaw_j, key)
    info.best_cost.block_until_ready()
    solve_time = time.time() - t0
    print(f"    Solver wall time: {solve_time*1000:.0f} ms "
          f"(= {solve_time*1000 / cem_cfg.N_iter:.0f} ms/iter)")

    # --- 5. Convergence report
    cost_hist = np.array(info.cost_history)
    print(f"\n    CEM running-best cost over {cem_cfg.N_iter} iterations:")
    for i, c in enumerate(cost_hist):
        bar = "█" * int(40 * (cost_hist[0] - c) / max(cost_hist[0] - cost_hist[-1], 1e-6))
        print(f"      iter {i:2d}: cost = {float(c):8.4f}  {bar}")
    cost_descent = float(cost_hist[0] - cost_hist[-1])
    print(f"    Total cost descent: {cost_descent:.4f} "
          f"({100 * cost_descent / max(float(cost_hist[0]), 1e-6):.1f}%)")

    best_action = np.array(info.best_action)
    pred_qpos_final = np.array(info.best_qpos_seq[-1])
    print(f"\n    Chosen action (object frame):  s={best_action[0]:.4f}, "
          f"θ={best_action[1]:+.4f} rad ({np.degrees(best_action[1]):+.1f}°), "
          f"d={best_action[2]:.4f} m")
    print(f"    Predicted final object xy:     "
          f"({pred_qpos_final[0]:+.4f}, {pred_qpos_final[1]:+.4f}) m")
    pred_yaw = float(np.arctan2(
        2 * (pred_qpos_final[3] * pred_qpos_final[6] + pred_qpos_final[4] * pred_qpos_final[5]),
        1 - 2 * (pred_qpos_final[5]**2 + pred_qpos_final[6]**2)
    ))
    print(f"    Predicted final object yaw:    {pred_yaw:+.4f} rad ({np.degrees(pred_yaw):+.1f}°)")

    # --- 6. Execute in native MuJoCo
    rec = execute_primitive(W.mj_model, mj_data, best_action,
                            poly.points, poly.normals, cfg.primitive,
                            W.mocap_id, W.object_qpos_adr)
    final_xy = mj_data.qpos[W.object_qpos_adr : W.object_qpos_adr + 2].copy()
    final_quat = mj_data.qpos[W.object_qpos_adr + 3 : W.object_qpos_adr + 7].copy()
    final_yaw = float(np.arctan2(
        2 * (final_quat[0] * final_quat[3] + final_quat[1] * final_quat[2]),
        1 - 2 * (final_quat[2] ** 2 + final_quat[3] ** 2)
    ))
    final_pos_err = float(np.linalg.norm(final_xy - np.array(cfg.run.goal_xy)))
    final_yaw_err = float(abs(((final_yaw - cfg.run.goal_yaw + np.pi) % (2 * np.pi)) - np.pi))

    print(f"\n    Executed final object xy:      ({final_xy[0]:+.4f}, {final_xy[1]:+.4f}) m")
    print(f"    Executed final object yaw:     {final_yaw:+.4f} rad ({np.degrees(final_yaw):+.1f}°)")
    print(f"    Push vector (world xy):        "
          f"({rec.push_dir_world[0] * rec.d:+.4f}, "
          f"{rec.push_dir_world[1] * rec.d:+.4f}) m, |·|={rec.d:.4f} m")
    print(f"    Contact point (world xy):      "
          f"({rec.contact_world[0]:+.4f}, {rec.contact_world[1]:+.4f}) m")
    print(f"\n    pos_err: {init_pos_err:.4f}m -> {final_pos_err:.4f}m "
          f"({'IMPROVED' if final_pos_err < init_pos_err else 'WORSE'} by "
          f"{abs(final_pos_err - init_pos_err)*1000:.1f} mm)")
    print(f"    yaw_err: {init_yaw_err:.4f}rad -> {final_yaw_err:.4f}rad "
          f"({'IMPROVED' if final_yaw_err < init_yaw_err else 'WORSE'} by "
          f"{abs(final_yaw_err - init_yaw_err):.4f} rad)")
    pred_vs_actual_xy = float(np.linalg.norm(pred_qpos_final[:2] - final_xy))
    pred_vs_actual_yaw = float(abs(((pred_yaw - final_yaw + np.pi) % (2 * np.pi)) - np.pi))
    print(f"    Model-real gap: |pred xy − actual xy| = {pred_vs_actual_xy*1000:.1f} mm, "
          f"|pred yaw − actual yaw| = {pred_vs_actual_yaw:.4f} rad")

    # --- 7. Rerun visualization
    if cfg.run.rerun:
        rrl.init("push_cem_single", cfg.run.rerun_addr, cfg.run.rerun_save)
        rrl.log_static_scene(cost_cfg.workspace_radius)
        init_xyz3 = np.array(W.mjx_data_template.qpos[W.object_qpos_adr : W.object_qpos_adr + 3])
        rrl.log_initial_object(init_xyz3, init_quat, visual_mesh, pcd, poly.points, poly.z_slice)
        rrl.log_goal_object(np.array(cfg.run.goal_xy), float(cfg.run.goal_yaw),
                            z=z_settled, mesh=visual_mesh, pcd=pcd,
                            polygon_xy=poly.points, z_slice=poly.z_slice)
        rrl.log_current_object_setup(visual_mesh, pcd, poly.points, poly.z_slice)
        rrl.set_step(0); rrl.set_physics_time(0.0)
        rrl.log_object_pose(init_xyz3, init_quat)
        # Show the chosen push prominently
        rrl.log_chosen_action(rec.contact_world, rec.push_dir_world, rec.d,
                              cfg.primitive.push_z, thickness_scale=3.0)
        # Animate the execution
        rrl.log_execution_substeps(
            rec.qpos_seq, rec.mocap_seq, dt=W.timestep,
            object_qpos_adr=W.object_qpos_adr, mocap_id=W.mocap_id,
            pusher_radius=cfg.scene.pusher_radius,
            start_outer=0, physics_time_offset=0.0, stride=1,
        )
        # Log cost-descent curve
        for i, c in enumerate(cost_hist):
            rr.set_time("cem_iter", sequence=int(i))
            rr.log("plots/cem_best_cost", rr.Scalars(float(c)))

    return {
        "init_pos_err": init_pos_err, "final_pos_err": final_pos_err,
        "init_yaw_err": init_yaw_err, "final_yaw_err": final_yaw_err,
        "cost_history": cost_hist.tolist(),
        "solve_time_ms": solve_time * 1000,
        "best_action": best_action.tolist(),
    }


def run_cem_cpu_single(cfg: CLI, cem_cfg: CemConfig | None = None,
                        nthread: int = 16):
    """Brute-force CPU MuJoCo + numpy CEM. No MJX, no mesh preprocessing.

    Uses the actual collision mesh as provided (MuJoCo's built-in convex-hull
    behavior is the only collision simplification, and it's the same for any
    MuJoCo user). Slower than the MJX path but reliable on irregular meshes
    where MJX has degenerate contacts.
    """
    cem_cfg = cem_cfg or CemConfig()
    # Keep the CEM action box's d_high in sync with the primitive's d_max.
    if cem_cfg.d_high != cfg.primitive.d_max:
        cem_cfg = replace(cem_cfg, d_high=cfg.primitive.d_max)
    print(f"=== CEM-CPU single-push: object={cfg.scene.object} "
          f"goal_xy={cfg.run.goal_xy} goal_yaw={cfg.run.goal_yaw} ===")
    print(f"    CEM: K={cem_cfg.K} samples × N_iter={cem_cfg.N_iter} iters, "
          f"elite_frac={cem_cfg.elite_frac}, uniform_mix={cem_cfg.uniform_mix}")
    print(f"    Rollout: native CPU MuJoCo, {nthread}-thread pool, "
          f"raw collision mesh (no convex-hull preprocessing)")
    print(f"    Action box: s∈[{cem_cfg.s_low},{cem_cfg.s_high}] "
          f"θ∈[{cem_cfg.theta_low:.3f},{cem_cfg.theta_high:.3f}] "
          f"d∈[{cem_cfg.d_low},{cem_cfg.d_high}]")

    # 1. Setup
    obj = load_object(cfg.scene.object)
    mesh = load_mesh(obj.collision_mesh, scale=obj.scale)
    visual_mesh = load_mesh(obj.visual_mesh, scale=obj.scale)
    poly = support_polygon(mesh, z_offset=cfg.scene.polygon_z_offset,
                           n_points=cfg.scene.n_polygon_points)
    pcd = sample_surface(visual_mesh, n=1024)
    xml = build_scene_xml(
        obj,
        initial_pos=(0.0, 0.0, obj.extent[2] / 2 + 0.005),
        density_override=cfg.scene.density_override,
        pusher_radius=cfg.scene.pusher_radius,
        timestep=0.002,
        convex_hull_collision=False,  # NO preprocessing — use the raw mesh
    )
    W = build_world(xml, settle_steps=cfg.scene.settle_steps)
    z_settled = float(W.mjx_data_template.qpos[W.object_qpos_adr + 2])
    print(f"    Object settled z={z_settled:.4f}, "
          f"mass={float(W.mj_model.body_mass[W.object_body_id]):.4f} kg")
    cost_cfg = replace(cfg.cost, z_settled=z_settled)

    # 2. Initial state in native MuJoCo
    mj_data = mujoco.MjData(W.mj_model)
    mj_data.qpos[:] = np.array(W.mjx_data_template.qpos)
    mj_data.qvel[:] = np.array(W.mjx_data_template.qvel)
    mj_data.mocap_pos[:] = np.array(W.mjx_data_template.mocap_pos)
    mujoco.mj_forward(W.mj_model, mj_data)

    init_xy = mj_data.qpos[W.object_qpos_adr : W.object_qpos_adr + 2].copy()
    init_quat = mj_data.qpos[W.object_qpos_adr + 3 : W.object_qpos_adr + 7].copy()
    init_yaw_now = float(np.arctan2(
        2 * (init_quat[0] * init_quat[3] + init_quat[1] * init_quat[2]),
        1 - 2 * (init_quat[2] ** 2 + init_quat[3] ** 2)
    ))
    init_pos_err = float(np.linalg.norm(init_xy - np.array(cfg.run.goal_xy)))
    init_yaw_err = float(abs(((init_yaw_now - cfg.run.goal_yaw + np.pi) % (2 * np.pi)) - np.pi))
    print(f"    Initial:  pos_err={init_pos_err:.4f}m  yaw_err={init_yaw_err:.4f}rad")

    # 3. Solve
    info = cem_cpu_single_push(
        W.mj_model, mj_data, poly.points, poly.normals,
        cfg.primitive, W.mocap_id, W.object_qpos_adr,
        np.array(cfg.run.goal_xy), float(cfg.run.goal_yaw),
        cost_cfg, cem_cfg, seed=cfg.run.seed, nthread=nthread,
    )

    # 4. Convergence report
    cost_hist = info.cost_history
    print(f"\n    CEM running-best cost over {cem_cfg.N_iter} iterations:")
    cmax = float(cost_hist[0])
    cmin = float(cost_hist[-1])
    for i, c in enumerate(cost_hist):
        bar_n = int(40 * (cmax - c) / max(cmax - cmin, 1e-6)) if cmax > cmin else 0
        print(f"      iter {i:2d}: cost = {float(c):8.4f}  [{info.iter_wall_times[i]*1000:5.0f} ms]  {'█' * bar_n}")
    descent = cmax - cmin
    print(f"    Total cost descent: {descent:.4f} ({100*descent/max(cmax,1e-6):.1f}%)")
    print(f"    Total solver wall time: {info.iter_wall_times.sum()*1000:.0f} ms "
          f"(K×N_iter = {cem_cfg.K * cem_cfg.N_iter} rollouts)")

    best_action = info.best_action
    pred_xy = info.best_qpos_seq[-1, :2]
    pred_yaw = _quat_to_yaw_helper(info.best_qpos_seq[-1, 3:7])
    print(f"\n    Chosen action (object frame):  s={best_action[0]:.4f}, "
          f"θ={best_action[1]:+.4f} rad ({np.degrees(best_action[1]):+.1f}°), "
          f"d={best_action[2]:.4f} m")
    print(f"    Predicted final object xy:     ({pred_xy[0]:+.4f}, {pred_xy[1]:+.4f}) m")
    print(f"    Predicted final object yaw:    {pred_yaw:+.4f} rad ({np.degrees(pred_yaw):+.1f}°)")

    # 5. Execute the chosen action on the SAME native MuJoCo model (so model = execution)
    rec = execute_primitive(W.mj_model, mj_data, best_action,
                            poly.points, poly.normals, cfg.primitive,
                            W.mocap_id, W.object_qpos_adr)
    final_xy = mj_data.qpos[W.object_qpos_adr : W.object_qpos_adr + 2].copy()
    final_quat = mj_data.qpos[W.object_qpos_adr + 3 : W.object_qpos_adr + 7].copy()
    final_yaw = _quat_to_yaw_helper(final_quat)
    final_pos_err = float(np.linalg.norm(final_xy - np.array(cfg.run.goal_xy)))
    final_yaw_err = float(abs(((final_yaw - cfg.run.goal_yaw + np.pi) % (2 * np.pi)) - np.pi))

    print(f"\n    Executed final object xy:      ({final_xy[0]:+.4f}, {final_xy[1]:+.4f}) m")
    print(f"    Executed final object yaw:     {final_yaw:+.4f} rad ({np.degrees(final_yaw):+.1f}°)")
    print(f"    Push vector (world xy):        "
          f"({rec.push_dir_world[0]*rec.d:+.4f}, {rec.push_dir_world[1]*rec.d:+.4f}) m, "
          f"|·|={rec.d:.4f} m")
    print(f"    Contact point (world xy):      "
          f"({rec.contact_world[0]:+.4f}, {rec.contact_world[1]:+.4f}) m")
    print(f"\n    pos_err: {init_pos_err:.4f}m -> {final_pos_err:.4f}m "
          f"({'IMPROVED' if final_pos_err < init_pos_err else 'WORSE'} by "
          f"{abs(final_pos_err - init_pos_err)*1000:.1f} mm)")
    print(f"    yaw_err: {init_yaw_err:.4f}rad -> {final_yaw_err:.4f}rad "
          f"({'IMPROVED' if final_yaw_err < init_yaw_err else 'WORSE'} by "
          f"{abs(final_yaw_err - init_yaw_err):.4f} rad)")
    pred_vs_actual_xy = float(np.linalg.norm(pred_xy - final_xy))
    pred_vs_actual_yaw = float(abs(((pred_yaw - final_yaw + np.pi) % (2 * np.pi)) - np.pi))
    print(f"    Model-real gap: |pred xy − actual xy| = {pred_vs_actual_xy*1000:.2f} mm, "
          f"|pred yaw − actual yaw| = {pred_vs_actual_yaw:.4f} rad "
          f"(should be ~0 since planner = execution model)")

    # 6. Rerun viz
    if cfg.run.rerun:
        rrl.init("push_cem_cpu", cfg.run.rerun_addr, cfg.run.rerun_save)
        rrl.log_static_scene(cost_cfg.workspace_radius)
        init_xyz3 = np.array(W.mjx_data_template.qpos[W.object_qpos_adr : W.object_qpos_adr + 3])
        rrl.log_initial_object(init_xyz3, init_quat, visual_mesh, pcd, poly.points, poly.z_slice)
        rrl.log_goal_object(np.array(cfg.run.goal_xy), float(cfg.run.goal_yaw),
                            z=z_settled, mesh=visual_mesh, pcd=pcd,
                            polygon_xy=poly.points, z_slice=poly.z_slice)
        rrl.log_current_object_setup(visual_mesh, pcd, poly.points, poly.z_slice)
        rrl.set_step(0); rrl.set_physics_time(0.0)
        rrl.log_object_pose(init_xyz3, init_quat)
        rrl.log_chosen_action(rec.contact_world, rec.push_dir_world, rec.d,
                              cfg.primitive.push_z, thickness_scale=3.0)
        rrl.log_execution_substeps(
            rec.qpos_seq, rec.mocap_seq, dt=W.timestep,
            object_qpos_adr=W.object_qpos_adr, mocap_id=W.mocap_id,
            pusher_radius=cfg.scene.pusher_radius,
            start_outer=0, physics_time_offset=0.0, stride=1,
        )
        for i, c in enumerate(cost_hist):
            rr.set_time("cem_iter", sequence=int(i))
            rr.log("plots/cem_best_cost", rr.Scalars(float(c)))

    return {
        "init_pos_err": init_pos_err, "final_pos_err": final_pos_err,
        "init_yaw_err": init_yaw_err, "final_yaw_err": final_yaw_err,
        "cost_history": cost_hist.tolist(),
        "solve_time_ms": float(info.iter_wall_times.sum() * 1000),
        "best_action": best_action.tolist(),
    }


def _quat_to_yaw_helper(q):
    return float(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]),
                            1 - 2 * (q[2] ** 2 + q[3] ** 2)))


def cli():
    cfg = tyro.cli(CLI)
    run(cfg)


def cli_cem():
    cfg = tyro.cli(CLI)
    run_cem_single(cfg)


def cli_cem_cpu():
    cfg = tyro.cli(CLI)
    run_cem_cpu_single(cfg)


if __name__ == "__main__":
    cli()
