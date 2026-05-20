"""Model Predictive Path Integral (MPPI) optimizer.

For each inner iteration:
    1. Sample K action sequences from N(mean, std) per component
    2. Roll out each in parallel via batched_rollout
    3. Compute K costs
    4. weights = softmax(-cost / lambda) — actually exp(-(cost-min)/lambda) / Z
    5. Update mean = sum_k weights_k * actions_k

Across outer MPC iters: shift mean forward by 1 step (warm start).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp

from .action_sampler import SamplerConfig, sample_batch
from .cost import CostConfig, batched_cost


@dataclass(frozen=True)
class MppiConfig:
    K: int = 512         # samples per inner iter
    H: int = 4           # planning horizon (push primitives)
    N_inner: int = 6     # MPPI inner iters per outer MPC step
    lambda_: float = 0.5 # temperature; lower = sharper
    elite_frac: float | None = 0.25  # if set, filter to top fraction before softmax
    take_best: bool = False
    """If True, also return the single best-cost action sequence seen across
    all K × N_inner samples; useful for single-push optimization where the
    weighted MPPI mean can drift away from a high-quality individual sample."""


class MppiInfo(NamedTuple):
    mean: jax.Array        # (H, 3)
    best_cost: jax.Array   # scalar — min cost across all samples this inner iter
    mean_cost: jax.Array   # scalar — weighted mean cost
    weights: jax.Array     # (K,) — last weights distribution
    sampled_actions: jax.Array  # (K, H, 3) — last batch
    sampled_qpos: jax.Array     # (K, H+1, 7) — last batch
    sampled_costs: jax.Array    # (K,)
    running_best_action: jax.Array  # (H, 3) — best-cost action across ALL inner iters
    running_best_cost: jax.Array    # scalar


def make_mppi_step(
    rollout_fn: Callable,
    mppi_cfg: MppiConfig,
    sampler_cfg: SamplerConfig,
    cost_cfg: CostConfig,
):
    """Build a JIT-compiled function that performs `N_inner` inner iters
    starting from `mean`, returning the updated mean and trajectory info from
    the FINAL inner iter.

    Signature:
        mppi_step(mjd_init, mean, poly_xy, poly_n, goal_xy, goal_yaw, key) -> MppiInfo
    """
    K = mppi_cfg.K
    lam = mppi_cfg.lambda_

    def inner_iter(carry, sub_key, mjd_init, poly_xy, poly_n, goal_xy, goal_yaw):
        mean, best_action_so_far, best_cost_so_far = carry
        actions = sample_batch(mean, sub_key, K, sampler_cfg)  # (K, H, 3)
        qpos = rollout_fn(mjd_init, actions, poly_xy, poly_n)  # (K, H+1, 7)
        costs = batched_cost(qpos, actions, goal_xy, goal_yaw, cost_cfg)  # (K,)
        # Optionally filter to elites first
        if mppi_cfg.elite_frac is not None:
            n_elite = max(1, int(K * mppi_cfg.elite_frac))
            order = jnp.argsort(costs)
            mask = jnp.zeros(K, dtype=jnp.float32).at[order[:n_elite]].set(1.0)
            shifted = costs - jnp.where(mask > 0, costs, jnp.inf).min()
            w_unnorm = mask * jnp.exp(-shifted / lam)
        else:
            shifted = costs - costs.min()
            w_unnorm = jnp.exp(-shifted / lam)
        w = w_unnorm / jnp.clip(w_unnorm.sum(), 1e-12, None)  # (K,)
        new_mean = (w[:, None, None] * actions).sum(axis=0)   # (H, 3)
        new_mean = new_mean.at[..., 0].set(jnp.mod(new_mean[..., 0], 1.0))

        # Track running best across all inner iters
        batch_best_idx = jnp.argmin(costs)
        batch_best_cost = costs[batch_best_idx]
        batch_best_action = actions[batch_best_idx]
        improved = batch_best_cost < best_cost_so_far
        new_best_action = jnp.where(improved, batch_best_action, best_action_so_far)
        new_best_cost = jnp.where(improved, batch_best_cost, best_cost_so_far)

        new_carry = (new_mean, new_best_action, new_best_cost)
        info = MppiInfo(
            mean=new_mean,
            best_cost=costs.min(),
            mean_cost=(w * costs).sum(),
            weights=w,
            sampled_actions=actions,
            sampled_qpos=qpos,
            sampled_costs=costs,
            running_best_action=new_best_action,
            running_best_cost=new_best_cost,
        )
        return new_carry, info

    def mppi_step(mjd_init, mean, poly_xy, poly_n, goal_xy, goal_yaw, key):
        def body(carry, sub_key):
            return inner_iter(carry, sub_key, mjd_init, poly_xy, poly_n,
                              goal_xy, goal_yaw)
        sub_keys = jax.random.split(key, mppi_cfg.N_inner)
        init_carry = (mean, mean, jnp.array(jnp.inf, dtype=jnp.float32))
        (final_mean, best_action, best_cost), infos = jax.lax.scan(body, init_carry, sub_keys)
        last = jax.tree.map(lambda x: x[-1], infos)
        return final_mean, last, infos

    return jax.jit(mppi_step)
