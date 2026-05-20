# model_push

MPPI-MPC for object-centric tabletop pushing in MuJoCo MJX (GPU-accelerated).

Given a YCB object on a flat table and a goal SE(2) pose, the planner samples
push primitives **(contact-point-on-object, push-direction-rel-to-normal,
push-distance)** defined in the object's local frame, rolls them out as
parallel MuJoCo simulations on the GPU via MJX (vmap'd over K samples), and
selects the action whose predicted SE(2) pose minimizes the cost to the goal.
The first action of the optimized plan is executed in native MuJoCo, then the
planner re-plans from the new state (receding-horizon MPC).

```
       ┌────────────┐   K=512 parallel rollouts   ┌──────────┐
       │  MPPI mean │ ──────────────────────────▶ │   MJX    │
       │  (H, 3)    │                              │ (GPU)    │
       └────┬───────┘                              └────┬─────┘
            │ weighted update                            │
            │◀──────────── softmax(-cost/λ) ─────────────┘
            ▼
       first action → native MuJoCo (CPU) → record substeps → next state
```

## Architecture

| Module | Purpose |
|---|---|
| `assets/ycb.py` | Parse YCB `info_pick_v0.json`; locate mesh paths + density |
| `assets/mesh_utils.py` | Load mesh; extract 2D **support polygon** (object-frame contact candidates) |
| `assets/scene_xml.py` | Build MJCF: infinite plane + YCB free body + mocap sphere pusher |
| `physics/mjx_world.py` | Compile to MJX; settle scene; expose body/qpos indices |
| `physics/pusher_primitive.py` | (s, θ, d) → world-frame mocap waypoint sequence (jit-friendly) |
| `physics/rollout.py` | `vmap(lax.scan(lax.scan(mjx.step)))` — batched H-step push rollout |
| `physics/execute.py` | Numpy mirror — execute a primitive in native CPU MuJoCo, recording every substep |
| `planning/cost.py` | SE(2) cost + tipping + workspace + push-distance reg + divergence guard |
| `planning/action_sampler.py` | Object-frame action sampling with shifted mean (warm start) |
| `planning/mppi.py` | Pure-JAX MPPI; N_inner inner iterations per outer MPC step |
| `viz/rerun_logger.py` | rerun.io: object mesh, goal ghost, sample bundles, chosen-action arrow |
| `viz/viewer_playback.py` | mujoco.viewer playback of the executed trajectory |
| `main.py` | tyro CLI: load → settle → outer MPC loop → log → playback |

## Rollout backends

The planner can use one of two physics backends; choose by entry point:

| Entry point | Mode | Rollout backend | When to use |
|---|---|---|---|
| `push-cem-cpu` | **single push, CEM** | CPU MuJoCo (16-thread pool) | Recommended. Works on any YCB mesh, no priors |
| `push-cem` | single push, CEM | MJX (GPU, vmap'd) | Convex-ish objects only — fastest |
| `push-mpc` | multi-step receding-horizon MPPI | MJX (GPU, vmap'd) | Sequence-of-pushes demo, convex-ish objects |

**Why both:** MJX has a sphere-vs-mesh contact bug on some YCB collision meshes (those with near-coplanar faces >20 vertices). For affected objects (021_bleach_cleanser, 006_mustard_bottle, ...) MJX silently returns zero contact response for *every* action — the cost surface is exactly constant and no optimizer can do anything. The CPU path uses native `mj_step` which handles the same mesh correctly. ~5-10× slower than MJX but mesh-correct. See `investigation/` for the diagnostic scripts that revealed this.

A sanity check is available in `physics/mjx_world.py:sanity_check_mjx_vs_cpu`: feed it a canned mocap trajectory and it warns if MJX and CPU disagree by more than 5 mm on the final pose.

## Quickstart

```bash
# Install (downloads ~2 GB; CUDA wheels + MJX + JAX)
uv sync

# === Brute-force single-push CEM on a tall/irregular/tippy YCB object ===
# (CPU MuJoCo rollouts; works on objects where MJX has degenerate contacts)
uv run push-cem-cpu --scene.object 021_bleach_cleanser \
    --scene.density-override 300 \
    --run.goal-xy 0.020 0.012 --run.goal-yaw 0.25 \
    --run.rerun --run.rerun-save logs/cem_cpu_bleach.rrd

# Same, mustard bottle
uv run push-cem-cpu --scene.object 006_mustard_bottle \
    --scene.density-override 250 \
    --run.goal-xy 0.020 0.010 --run.goal-yaw 0.25 \
    --run.rerun --run.rerun-save logs/cem_cpu_mustard.rrd

# === MJX single-push CEM (faster, but only for convex-ish meshes) ===
uv run push-cem --scene.object 003_cracker_box \
    --run.goal-xy 0.025 0.015 --run.goal-yaw 0.3 \
    --run.rerun --run.rerun-save logs/cem_cracker.rrd

# === Multi-step receding-horizon MPC (MJX) ===
uv run push-mpc --run.goal-xy 0.08 0.05 --run.goal-yaw 0.5 \
    --run.rerun --run.rerun-save logs/push_mpc.rrd

# View any rerun log
uv run rerun logs/cem_cpu_bleach.rrd
```

## Configuration

All parameters are tyro CLI flags grouped by dataclass:
- `--scene.*` — YCB object, density override, polygon resolution, pusher radius
- `--mppi.*` — K (samples), H (horizon), N_inner (inner iters), lambda_ (temperature)
- `--sampler.*` — Gaussian noise stds for s, θ, d; clip ranges
- `--primitive.*` — physics substeps per primitive, push velocity, sphere radius
- `--cost.*` — weights for pos, yaw, tipping, workspace, divergence guard
- `--run.*` — goal, iteration limits, tolerances, visualization

```bash
uv run push-mpc --help  # full list
```

## Results

On NVIDIA RTX 4090 (CUDA 13, 24 GB) with default config (K=512, H=4, N_inner=6):

| Phase | Wall time |
|---|---|
| Mesh load + scene + MJX compile + settle | ~3 s |
| First MPC iter (JIT compile of rollout + MPPI) | ~14 s |
| Steady-state MPC iter | ~7 s (≈4× 800ms batched rollouts + 6 inner-MPPI weight updates) |

**Convergence — pure translation** (goal (0.05, 0, 0)):
- iter 0: pos_err = 0.050 m
- iter 3: pos_err = 0.006 m (already within tol)
- yaw drifts ~0.17 rad after 3 pushes (off-CoM contacts induce torque)

**Convergence — SE(2)** (goal (0.08, 0.05, 0.5 rad)):
- iter 0: pos = 0.094 m, yaw = 0.500 rad
- iter 7: pos = 0.024 m, yaw = 0.005 rad (very close — translation lagging tol)
- Receding-horizon planner subsequently oscillates near goal due to MJX↔CPU model mismatch (~6 cm, ~15° steady-state error). MJX-only execution (no native-MuJoCo step) would reduce this.

## Verification

```bash
uv run --extra dev pytest   # 11 tests, ~3 s
```

Tests cover:
- Box & cylinder support-polygon shape, perimeter, arclength uniformity, normal orientation.
- Pusher primitive shape, phase-z structure, object-frame translation + rotation invariance.
- Cost zero at goal, monotone in distance, symmetric in yaw, NaN-safe.

## Design notes

- **Object-frame action**: `(s, θ, d)` is defined in the object's local frame so the same noise distribution generalizes across object poses. θ is relative to the inward surface normal at s, restricted to `[-π/2, π/2]` — every sample touches the object.
- **Multi-step rollout consistency**: inside one rollout, the action at step `t+1` is decoded against the **predicted** object pose at the end of step `t`, so object-frame semantics hold across the horizon.
- **Mass override**: YCB metadata density of 50 kg/m³ produces a 120 g cracker box that flies away under any contact. `--scene.density-override 120` gives ~300 g (real-world weight) for stable physics.
- **Sphere pusher (2 cm radius)**: cylinder pushers don't have an MJX collision implementation against meshes. A sphere also avoids corner-wedging better than a cylinder.
- **CPU execute / GPU plan**: the planner uses MJX (GPU, vmap'd), but a single primitive is executed in native CPU MuJoCo so every physics substep can be captured for `mujoco.viewer` playback. This introduces a small model-real gap. A full-MJX execution path is a TODO.

## Known limitations & next steps

- Convergence to tight SE(2) tolerances (<1 cm, <5°) is currently flaky due to MJX↔native model mismatch and the fundamental coupling of translation and rotation in single-contact pushing. Switching execution to MJX itself, or training a residual policy on top of MPPI, would close the gap.
- The support polygon's contact normals are linearly interpolated, which is unphysical at sharp corners; ~20% of fully-random samples cause box launches at corners (MPPI rejects them via the divergence-guard cost, but they waste samples). FPS / convex-hull rounding would help.
- Performance: JIT compile (~7 s once) dominates short runs. Increasing N_inner is cheap; increasing K above 512 saturates GPU memory at H=4.

## Repo layout

```
src/model_push/        # library
tests/                 # pytest
cache/meshes/          # PLY→OBJ conversions (auto, gitignored)
```
