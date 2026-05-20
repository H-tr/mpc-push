"""Cross-Entropy Method optimizer for single-push action search.

Principled, prior-free:

  1. Iter 0: sample K actions UNIFORMLY across the full (s, θ, d) action box.
  2. Each subsequent iter: take the top-M elites by predicted cost, fit a
     diagonal Gaussian, sample the next K from it (mixed with a small fraction
     of uniform samples to avoid premature collapse).
  3. Track the running best (single action with lowest cost ever seen) and
     return it.

CEM with elite refit is more natural than MPPI's weighted mean for a single
optimization step over a multi-modal cost surface — averaging across diverse
samples is exactly what destroys MPPI here.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp

from .cost import CostConfig, batched_cost


@dataclass(frozen=True)
class CemConfig:
    K: int = 2048            # samples per iter
    N_iter: int = 12         # CEM iterations
    elite_frac: float = 0.10 # top fraction kept as elites
    uniform_mix: float = 0.20  # fraction of each iter drawn uniformly (avoid collapse)
    min_std_s: float = 0.02   # std floor (units of s)
    min_std_theta: float = 0.05  # rad
    min_std_d: float = 0.001  # m
    # Action box (the only "prior" — these are physical bounds, not soft hints)
    s_low: float = 0.0
    s_high: float = 1.0
    theta_low: float = -jnp.pi / 2 + 1e-3
    theta_high: float = jnp.pi / 2 - 1e-3
    d_low: float = 0.0
    d_high: float = 0.050  # match PrimitiveConfig.d_max


class CemInfo(NamedTuple):
    best_action: jax.Array       # (3,)
    best_cost: jax.Array         # scalar
    best_qpos_seq: jax.Array     # (H+1, 7) for the best sample
    cost_history: jax.Array      # (N_iter,) — running best cost after each iter
    mean_history: jax.Array      # (N_iter, 3) — distribution mean after each iter
    std_history: jax.Array       # (N_iter, 3)
    final_samples: jax.Array     # (K, 3) — last iter's samples
    final_costs: jax.Array       # (K,) — last iter's costs
    final_qpos: jax.Array        # (K, H+1, 7) — last iter's rollouts


def _sample_uniform(key, n: int, cfg: CemConfig) -> jax.Array:
    keys = jax.random.split(key, 3)
    s = jax.random.uniform(keys[0], (n,), minval=cfg.s_low, maxval=cfg.s_high)
    th = jax.random.uniform(keys[1], (n,), minval=cfg.theta_low, maxval=cfg.theta_high)
    d = jax.random.uniform(keys[2], (n,), minval=cfg.d_low, maxval=cfg.d_high)
    return jnp.stack([s, th, d], axis=-1)  # (n, 3)


def _sample_gauss(key, n: int, mean: jax.Array, std: jax.Array, cfg: CemConfig) -> jax.Array:
    # Sample, then clip to action box (no wrapping for s — let CEM learn the
    # right region cleanly rather than fold the distribution across boundaries)
    raw = mean + std * jax.random.normal(key, (n, 3))
    lo = jnp.array([cfg.s_low, cfg.theta_low, cfg.d_low])
    hi = jnp.array([cfg.s_high, cfg.theta_high, cfg.d_high])
    return jnp.clip(raw, lo, hi)


def make_cem_solver(rollout_fn: Callable, cem_cfg: CemConfig, cost_cfg: CostConfig):
    """Build a JIT-compiled single-push CEM solver. rollout_fn is the same
    batched_rollout used by MPPI; it must be wired with H=1."""
    K = cem_cfg.K
    n_elite = max(2, int(K * cem_cfg.elite_frac))
    n_uniform = max(1, int(K * cem_cfg.uniform_mix))
    n_gauss = K - n_uniform
    min_std = jnp.array([cem_cfg.min_std_s, cem_cfg.min_std_theta, cem_cfg.min_std_d])

    def one_iter(carry, sub_key, mjd_init, poly_xy, poly_n, goal_xy, goal_yaw):
        mean, std, best_action, best_cost, best_qpos, is_first = carry
        ku, kg = jax.random.split(sub_key)
        # First iter: pure uniform. Later iters: mix of uniform + Gaussian
        uni = _sample_uniform(ku, K, cem_cfg)
        gauss = _sample_gauss(kg, K, mean, std, cem_cfg)
        # On iter 0, use all uniform. On later iters, take n_uniform + n_gauss
        # We materialize both pools and select via mask to keep shapes static.
        # When is_first, select first K from uni (i.e. all uniform).
        # Else, select first n_uniform from uni and first n_gauss from gauss.
        mask_uni = jnp.where(
            is_first,
            jnp.ones(K, dtype=bool),
            jnp.arange(K) < n_uniform,
        )
        actions = jnp.where(mask_uni[:, None], uni, gauss)

        # Roll out (action_seq shape (K, H=1, 3))
        action_seq = actions[:, None, :]  # (K, 1, 3)
        qpos = rollout_fn(mjd_init, action_seq, poly_xy, poly_n)  # (K, 2, 7)
        costs = batched_cost(qpos, action_seq, goal_xy, goal_yaw, cost_cfg)  # (K,)

        # Update running best
        argmin = jnp.argmin(costs)
        batch_best_cost = costs[argmin]
        batch_best_action = actions[argmin]
        batch_best_qpos = qpos[argmin]
        improved = batch_best_cost < best_cost
        new_best_action = jnp.where(improved, batch_best_action, best_action)
        new_best_cost = jnp.where(improved, batch_best_cost, best_cost)
        new_best_qpos = jnp.where(improved, batch_best_qpos, best_qpos)

        # CEM refit: take top n_elite, recompute mean + std
        elite_idx = jnp.argsort(costs)[:n_elite]
        elites = actions[elite_idx]  # (n_elite, 3)
        new_mean = elites.mean(axis=0)
        new_std = jnp.maximum(elites.std(axis=0), min_std)

        info = (new_best_cost, new_mean, new_std)
        new_carry = (new_mean, new_std, new_best_action, new_best_cost,
                     new_best_qpos, jnp.array(False))
        return new_carry, info

    def cem_solve(mjd_init, poly_xy, poly_n, goal_xy, goal_yaw, key):
        # Initial distribution centered in the action box, std = half-extent
        mean0 = jnp.array([
            (cem_cfg.s_low + cem_cfg.s_high) / 2,
            (cem_cfg.theta_low + cem_cfg.theta_high) / 2,
            (cem_cfg.d_low + cem_cfg.d_high) / 2,
        ])
        std0 = jnp.array([
            (cem_cfg.s_high - cem_cfg.s_low) / 2,
            (cem_cfg.theta_high - cem_cfg.theta_low) / 2,
            (cem_cfg.d_high - cem_cfg.d_low) / 2,
        ])
        init_best_action = mean0
        init_best_cost = jnp.array(jnp.inf, dtype=jnp.float32)
        init_best_qpos = jnp.zeros((2, 7), dtype=jnp.float32)

        def body(carry, sub_key):
            return one_iter(carry, sub_key, mjd_init, poly_xy, poly_n,
                            goal_xy, goal_yaw)

        sub_keys = jax.random.split(key, cem_cfg.N_iter)
        init_carry = (mean0, std0, init_best_action, init_best_cost,
                      init_best_qpos, jnp.array(True))
        (final_mean, final_std, best_action, best_cost, best_qpos, _), \
            (cost_hist, mean_hist, std_hist) = jax.lax.scan(body, init_carry, sub_keys)

        # Re-do the last iter's sampling to expose its samples (for viz)
        ku, kg = jax.random.split(sub_keys[-1])
        uni = _sample_uniform(ku, K, cem_cfg)
        gauss = _sample_gauss(kg, K, final_mean, final_std, cem_cfg)
        # After the first iter, mix uniform + gauss
        mask = jnp.arange(K) < n_uniform
        final_actions = jnp.where(mask[:, None], uni, gauss)
        final_qpos = rollout_fn(mjd_init, final_actions[:, None, :], poly_xy, poly_n)
        final_costs = batched_cost(final_qpos, final_actions[:, None, :],
                                   goal_xy, goal_yaw, cost_cfg)

        return CemInfo(
            best_action=best_action,
            best_cost=best_cost,
            best_qpos_seq=best_qpos,
            cost_history=cost_hist,
            mean_history=mean_hist,
            std_history=std_hist,
            final_samples=final_actions,
            final_costs=final_costs,
            final_qpos=final_qpos,
        )

    return jax.jit(cem_solve)
