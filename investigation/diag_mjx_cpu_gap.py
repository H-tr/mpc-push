"""Quantify the MJX-vs-CPU MuJoCo gap on the tippy YCB bleach cleanser.

Sweeps 50 random push actions for the 021_bleach_cleanser object
(density_override=300). For each action we run BOTH a native CPU MuJoCo
rollout and an MJX rollout from the same settled initial state, and record
the final object pose. We then characterize the distribution of the gap,
the fraction of actions that tip in each engine, and any systematic bias.

We then repeat the sweep for four alternative MJX configurations:

    (a) timestep = 0.001 (half the default 0.002)
    (b) iterations = 30 (default 10)
    (c) settle_steps = 1500 (default 300)
    (d) all three combined

so we can see which configuration (if any) closes the gap.

Run with: `uv run python investigation/diag_mjx_cpu_gap.py`
"""
from __future__ import annotations
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import mujoco
import mujoco.mjx as mjx
import numpy as np

# Ensure the project's src layout is importable when this script is run
# directly (uv run installs the project, but if not, fall back to src path).
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from model_push.assets.mesh_utils import load_mesh, support_polygon  # noqa: E402
from model_push.assets.scene_xml import build_scene_xml              # noqa: E402
from model_push.assets.ycb import load_object                        # noqa: E402
from model_push.physics.execute import execute_primitive             # noqa: E402
from model_push.physics.mjx_world import build_world                 # noqa: E402
from model_push.physics.pusher_primitive import PrimitiveConfig      # noqa: E402
from model_push.physics.rollout import make_rollout_fn               # noqa: E402


N_ACTIONS = 50
SEED = 42
OBJECT_ID = "021_bleach_cleanser"
DENSITY = 300.0
RESULTS_PATH = REPO_ROOT / "investigation" / "mjx_cpu_gap_results.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def quat_to_yaw_np(q: np.ndarray) -> float:
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def wrap_pi(a: float) -> float:
    """Wrap an angle difference to [-pi, pi)."""
    return float(((a + np.pi) % (2 * np.pi)) - np.pi)


def sample_actions(n: int, seed: int) -> np.ndarray:
    """Uniform random actions over s in [0,1), theta in [-pi/2, pi/2], d in [0, 0.025]."""
    rng = np.random.default_rng(seed)
    s = rng.uniform(0.0, 1.0, size=n)
    theta = rng.uniform(-np.pi / 2, np.pi / 2, size=n)
    d = rng.uniform(0.0, 0.025, size=n)
    return np.stack([s, theta, d], axis=1).astype(np.float64)  # (n, 3)


@dataclass
class GapStats:
    xy_min: float
    xy_median: float
    xy_mean: float
    xy_max: float
    xy_p95: float
    yaw_min: float
    yaw_median: float
    yaw_mean: float
    yaw_max: float
    yaw_p95: float
    n_tip_cpu: int
    n_tip_mjx: int
    n_tip_disagree: int
    signed_dx_mean: float  # mean of (mjx_xy - cpu_xy) component-wise magnitude average
    signed_dxy_norm_mean: float  # mean of |xy_mjx_disp| - |xy_cpu_disp|
    mjx_disp_mean: float  # mean magnitude of mjx displacement
    cpu_disp_mean: float  # mean magnitude of cpu displacement
    cpu_wall_s: float
    mjx_wall_s: float
    top3: list[dict]  # actions with the LARGEST xy gap
    raw_per_action: list[dict]  # full per-action records (kept for results.json)


def summarize_gaps(
    actions: np.ndarray,
    cpu_finals: np.ndarray,   # (n, 7)
    mjx_finals: np.ndarray,   # (n, 7)
    initial_qpos7: np.ndarray,  # (7,)
    z_settled: float,
    cpu_wall_s: float,
    mjx_wall_s: float,
) -> GapStats:
    n = len(actions)
    xy_cpu = cpu_finals[:, :2]
    xy_mjx = mjx_finals[:, :2]
    yaw_cpu = np.array([quat_to_yaw_np(cpu_finals[i, 3:7]) for i in range(n)])
    yaw_mjx = np.array([quat_to_yaw_np(mjx_finals[i, 3:7]) for i in range(n)])
    z_cpu = cpu_finals[:, 2]
    z_mjx = mjx_finals[:, 2]
    init_xy = initial_qpos7[:2]

    xy_gaps = np.linalg.norm(xy_mjx - xy_cpu, axis=1)
    yaw_gaps = np.array([abs(wrap_pi(float(yaw_mjx[i] - yaw_cpu[i]))) for i in range(n)])
    tip_cpu = z_cpu > z_settled + 0.05
    tip_mjx = z_mjx > z_settled + 0.05

    cpu_disp_mag = np.linalg.norm(xy_cpu - init_xy, axis=1)
    mjx_disp_mag = np.linalg.norm(xy_mjx - init_xy, axis=1)
    # Signed delta in displacement magnitude — positive => MJX over-shoots
    signed_disp_mag = mjx_disp_mag - cpu_disp_mag

    # Top 3 by xy gap
    top_idx = np.argsort(-xy_gaps)[:3]
    top3 = []
    for idx in top_idx:
        idx = int(idx)
        top3.append({
            "action": actions[idx].tolist(),
            "xy_gap_m": float(xy_gaps[idx]),
            "yaw_gap_rad": float(yaw_gaps[idx]),
            "cpu_final_xyz_quat": cpu_finals[idx].tolist(),
            "mjx_final_xyz_quat": mjx_finals[idx].tolist(),
            "cpu_yaw_rad": float(yaw_cpu[idx]),
            "mjx_yaw_rad": float(yaw_mjx[idx]),
            "cpu_tipped": bool(tip_cpu[idx]),
            "mjx_tipped": bool(tip_mjx[idx]),
        })

    raw = []
    for i in range(n):
        raw.append({
            "action": actions[i].tolist(),
            "xy_gap_m": float(xy_gaps[i]),
            "yaw_gap_rad": float(yaw_gaps[i]),
            "cpu_final": cpu_finals[i].tolist(),
            "mjx_final": mjx_finals[i].tolist(),
            "cpu_tipped": bool(tip_cpu[i]),
            "mjx_tipped": bool(tip_mjx[i]),
            "cpu_yaw": float(yaw_cpu[i]),
            "mjx_yaw": float(yaw_mjx[i]),
            "cpu_disp_mag": float(cpu_disp_mag[i]),
            "mjx_disp_mag": float(mjx_disp_mag[i]),
        })

    return GapStats(
        xy_min=float(xy_gaps.min()),
        xy_median=float(np.median(xy_gaps)),
        xy_mean=float(xy_gaps.mean()),
        xy_max=float(xy_gaps.max()),
        xy_p95=float(np.percentile(xy_gaps, 95)),
        yaw_min=float(yaw_gaps.min()),
        yaw_median=float(np.median(yaw_gaps)),
        yaw_mean=float(yaw_gaps.mean()),
        yaw_max=float(yaw_gaps.max()),
        yaw_p95=float(np.percentile(yaw_gaps, 95)),
        n_tip_cpu=int(tip_cpu.sum()),
        n_tip_mjx=int(tip_mjx.sum()),
        n_tip_disagree=int(np.sum(tip_cpu != tip_mjx)),
        signed_dx_mean=float(signed_disp_mag.mean()),
        signed_dxy_norm_mean=float(signed_disp_mag.mean()),
        mjx_disp_mean=float(mjx_disp_mag.mean()),
        cpu_disp_mean=float(cpu_disp_mag.mean()),
        cpu_wall_s=cpu_wall_s,
        mjx_wall_s=mjx_wall_s,
        top3=top3,
        raw_per_action=raw,
    )


def print_stats(name: str, s: GapStats) -> None:
    print(f"\n--- {name} ---")
    print(f"  xy_gap [m]:  min {s.xy_min:.4f}  med {s.xy_median:.4f}  "
          f"mean {s.xy_mean:.4f}  max {s.xy_max:.4f}  p95 {s.xy_p95:.4f}")
    print(f"  yaw_gap [rad]: min {s.yaw_min:.4f}  med {s.yaw_median:.4f}  "
          f"mean {s.yaw_mean:.4f}  max {s.yaw_max:.4f}  p95 {s.yaw_p95:.4f}")
    print(f"  tipping: CPU={s.n_tip_cpu}/{N_ACTIONS}  MJX={s.n_tip_mjx}/{N_ACTIONS}  "
          f"disagree={s.n_tip_disagree}")
    print(f"  mean displacement: CPU={s.cpu_disp_mean*1000:.1f} mm  "
          f"MJX={s.mjx_disp_mean*1000:.1f} mm  "
          f"signed (MJX-CPU)={s.signed_dx_mean*1000:+.1f} mm")
    print(f"  wall time: CPU {s.cpu_wall_s:.1f}s  MJX {s.mjx_wall_s:.1f}s")
    print(f"  top-3 gap actions:")
    for j, t in enumerate(s.top3):
        a = t["action"]
        print(f"    #{j+1}: s={a[0]:.3f}, θ={a[1]:+.3f}, d={a[2]:.4f}  ->  "
              f"xy_gap={t['xy_gap_m']*1000:.1f} mm  yaw_gap={t['yaw_gap_rad']:.3f} rad  "
              f"(CPU tipped={t['cpu_tipped']}, MJX tipped={t['mjx_tipped']})")


# ---------------------------------------------------------------------------
# Sweep one configuration
# ---------------------------------------------------------------------------

def run_sweep(
    actions: np.ndarray,
    *,
    timestep: float = 0.002,
    iterations: int = 10,
    settle_steps: int = 300,
    label: str = "default",
) -> GapStats:
    print(f"\n========================================================")
    print(f"   CONFIG [{label}]: timestep={timestep}  iterations={iterations}  "
          f"settle_steps={settle_steps}")
    print(f"========================================================")

    # Load object + polygon
    obj = load_object(OBJECT_ID)
    mesh = load_mesh(obj.collision_mesh, scale=obj.scale)
    poly = support_polygon(mesh, z_offset=0.005, n_points=64)
    print(f"  loaded {OBJECT_ID}: extent={obj.extent} polygon n={poly.n} "
          f"perim={poly.perimeter:.4f}m")

    # Build scene + world (settles via native MuJoCo, then transfers to MJX)
    xml = build_scene_xml(
        obj,
        initial_pos=(0.0, 0.0, obj.extent[2] / 2 + 0.005),
        density_override=DENSITY,
        pusher_radius=0.02,
        timestep=timestep,
        iterations=iterations,
    )
    t_build = time.time()
    W = build_world(xml, settle_steps=settle_steps)
    print(f"  build_world (incl. settle): {(time.time()-t_build):.2f}s")
    z_settled = float(W.mjx_data_template.qpos[W.object_qpos_adr + 2])
    mass = float(W.mj_model.body_mass[W.object_body_id])
    print(f"  settled z={z_settled:.4f}, mass={mass:.4f}kg")

    poly_xy_j = jnp.asarray(poly.points)
    poly_n_j = jnp.asarray(poly.normals)

    prim_cfg = PrimitiveConfig()

    # Build the JIT MJX rollout
    rollout_jit, batched_rollout_jit = make_rollout_fn(
        W.mjx_model, prim_cfg, W.object_qpos_adr, W.mocap_id
    )

    # Snapshot settled state — both CPU resets and MJX resets use this
    init_qpos = np.array(W.mjx_data_template.qpos)
    init_qvel = np.array(W.mjx_data_template.qvel)
    init_mocap = np.array(W.mjx_data_template.mocap_pos)
    initial_qpos7 = init_qpos[W.object_qpos_adr : W.object_qpos_adr + 7].copy()

    # JIT warm-up the batched rollout to remove compile time from the timing
    print("  JIT warm-up MJX rollout...", end=" ", flush=True)
    t0 = time.time()
    warm_actions = jnp.asarray(actions[:1, None, :])  # (1, H=1, 3)
    _warm = batched_rollout_jit(W.mjx_data_template, warm_actions, poly_xy_j, poly_n_j)
    _warm.block_until_ready()
    print(f"{(time.time()-t0)*1000:.0f} ms")

    # ----- MJX rollout: batch ALL actions at once (one vmap call) -----
    # Note: rollout returns (H+1, 7) per sample; here H=1, so shape (n, 2, 7).
    # We use batched_rollout's vmap to evaluate all actions in parallel.
    actions_j = jnp.asarray(actions[:, None, :])  # (n, H=1, 3)
    t0 = time.time()
    mjx_qpos_seq = batched_rollout_jit(W.mjx_data_template, actions_j,
                                       poly_xy_j, poly_n_j)
    mjx_qpos_seq.block_until_ready()
    mjx_wall = time.time() - t0
    mjx_finals = np.array(mjx_qpos_seq[:, -1, :])  # (n, 7)
    print(f"  MJX rollout (batched n={len(actions)}): {mjx_wall:.2f}s "
          f"({mjx_wall * 1000 / len(actions):.1f} ms/action effective)")

    # ----- CPU rollout: serial, one mj_step at a time -----
    cpu_finals = np.zeros((len(actions), 7))
    t0 = time.time()
    for i, a in enumerate(actions):
        mj_data = mujoco.MjData(W.mj_model)
        mj_data.qpos[:] = init_qpos
        mj_data.qvel[:] = init_qvel
        mj_data.mocap_pos[:] = init_mocap
        mujoco.mj_forward(W.mj_model, mj_data)
        execute_primitive(
            W.mj_model, mj_data, a,
            poly.points, poly.normals, prim_cfg,
            W.mocap_id, W.object_qpos_adr,
        )
        cpu_finals[i] = mj_data.qpos[W.object_qpos_adr : W.object_qpos_adr + 7]
    cpu_wall = time.time() - t0
    print(f"  CPU rollout (serial n={len(actions)}): {cpu_wall:.2f}s "
          f"({cpu_wall * 1000 / len(actions):.1f} ms/action)")

    stats = summarize_gaps(
        actions, cpu_finals, mjx_finals, initial_qpos7, z_settled,
        cpu_wall, mjx_wall,
    )
    print_stats(label, stats)
    return stats


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    print("============================================================")
    print(f"  MJX vs native CPU MuJoCo gap diagnostic")
    print(f"  object={OBJECT_ID}, density={DENSITY}, n_actions={N_ACTIONS}, "
          f"seed={SEED}")
    print(f"  JAX devices: {jax.devices()}")
    print("============================================================")

    actions = sample_actions(N_ACTIONS, SEED)
    t_global = time.time()

    results: dict[str, Any] = {
        "meta": {
            "object": OBJECT_ID,
            "density_override": DENSITY,
            "n_actions": N_ACTIONS,
            "seed": SEED,
            "actions": actions.tolist(),
        },
        "configs": {},
    }

    configs = [
        ("default", dict(timestep=0.002, iterations=10, settle_steps=300)),
        ("a_timestep_0.001", dict(timestep=0.001, iterations=10, settle_steps=300)),
        ("b_iterations_30", dict(timestep=0.002, iterations=30, settle_steps=300)),
        ("c_settle_1500",   dict(timestep=0.002, iterations=10, settle_steps=1500)),
        ("d_combined",      dict(timestep=0.001, iterations=30, settle_steps=1500)),
    ]

    for label, kw in configs:
        stats = run_sweep(actions, label=label, **kw)
        results["configs"][label] = {
            "params": kw,
            "stats": {k: v for k, v in vars(stats).items()
                      if k not in {"top3", "raw_per_action"}},
            "top3": stats.top3,
            "raw_per_action": stats.raw_per_action,
        }

    total = time.time() - t_global
    results["meta"]["total_wall_s"] = total
    print(f"\n=== full sweep wall time: {total:.1f}s ===")

    # Save numeric results
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  results saved -> {RESULTS_PATH}")

    # -----------------------------------------------------------------------
    # Concise summary
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  CONCISE SUMMARY (decision-relevant)")
    print("=" * 60)
    print(f"{'config':22s} {'med xy mm':>10s} {'med yaw rad':>12s} "
          f"{'tip CPU/MJX':>14s} {'disp signed mm':>16s} {'wall s':>8s}")
    for label, _ in configs:
        s = results["configs"][label]["stats"]
        print(f"{label:22s} {s['xy_median']*1000:10.1f} {s['yaw_median']:12.4f}  "
              f"{s['n_tip_cpu']:>5d} / {s['n_tip_mjx']:<3d}  "
              f"{s['signed_dx_mean']*1000:+16.1f} "
              f"{s['mjx_wall_s'] + s['cpu_wall_s']:8.1f}")

    # Verdict on closing the gap
    print("\n  Threshold check (median xy < 0.01 m AND median yaw < 0.05 rad):")
    any_close = False
    for label, _ in configs:
        s = results["configs"][label]["stats"]
        close = (s["xy_median"] < 0.01) and (s["yaw_median"] < 0.05)
        flag = "PASS" if close else "fail"
        print(f"    {label:22s} med_xy={s['xy_median']*1000:5.1f} mm  "
              f"med_yaw={s['yaw_median']:.4f} rad  -> {flag}")
        any_close = any_close or close
    print(f"\n  Verdict: {'at least one config closes the gap' if any_close else 'NO config closed the gap'}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
