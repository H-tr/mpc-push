"""Sample object-frame push actions for MPPI.

Action layout per push primitive: (s, theta, d)
  s in [0, 1)          — arclength on object support polygon
  theta in [-π/2, π/2] — push direction rel. to inward normal
  d in [0, d_max]      — push distance

MPPI maintains a rolling mean (H, 3) and samples Gaussian perturbations.
We use per-component std (s_std, theta_std, d_std) since the components live
at different scales / wrap differently.

For warm-start across MPC iters, the mean is shifted forward by one step at
the end of each outer iter (last step initialized fresh).
"""
from __future__ import annotations
from dataclasses import dataclass

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class SamplerConfig:
    s_std: float = 0.25       # ~1/4 of polygon perimeter
    theta_std: float = 0.5    # rad (~30°)
    d_std: float = 0.01       # m (~1 cm)
    d_mean_init: float = 0.015
    d_max: float = 0.025
    # Clip ranges (hard)
    theta_clip: float = jnp.pi / 2 - 1e-3
    # Exploration: if uniform_explore_frac > 0, that fraction of samples in
    # every inner iter is drawn UNIFORMLY across the full (s, θ, d) range
    # instead of Gaussian around the mean. Critical for single-push since the
    # cost surface is non-smooth and the initial mean is arbitrary.
    uniform_explore_frac: float = 0.0


def init_mean(H: int, cfg: SamplerConfig, key: jax.Array) -> jax.Array:
    """Initialize the mean action sequence: random s, zero theta, mid d."""
    s = jax.random.uniform(jax.random.fold_in(key, 0), (H,))
    th = jnp.zeros(H)
    d = jnp.full((H,), cfg.d_mean_init)
    return jnp.stack([s, th, d], axis=-1)  # (H, 3)


def sample_batch(mean: jax.Array, key: jax.Array, K: int, cfg: SamplerConfig) -> jax.Array:
    """Returns action_batch (K, H, 3).

    If cfg.uniform_explore_frac > 0, that fraction of the K samples are drawn
    UNIFORMLY across the full (s, θ, d) range. The remaining samples are
    Gaussian noise around the rolling mean. The two pools are then mixed
    randomly so MPPI sees no ordering bias.
    """
    H = mean.shape[0]
    k_explore, k_gauss = jax.random.split(key)
    stds = jnp.array([cfg.s_std, cfg.theta_std, cfg.d_std])  # (3,)
    noise = jax.random.normal(k_gauss, (K, H, 3)) * stds
    gauss = mean[None] + noise

    # Uniform exploration over the full range
    u_keys = jax.random.split(k_explore, 3)
    u_s = jax.random.uniform(u_keys[0], (K, H), minval=0.0, maxval=1.0)
    u_th = jax.random.uniform(u_keys[1], (K, H), minval=-cfg.theta_clip,
                              maxval=cfg.theta_clip)
    u_d = jax.random.uniform(u_keys[2], (K, H), minval=0.0, maxval=cfg.d_max)
    unif = jnp.stack([u_s, u_th, u_d], axis=-1)

    # Mix: per-sample binary mask (1 = use uniform, 0 = use gaussian)
    k_mask, _ = jax.random.split(k_explore)
    mask = (jax.random.uniform(k_mask, (K,)) < cfg.uniform_explore_frac
            ).astype(jnp.float32)[:, None, None]
    actions = mask * unif + (1.0 - mask) * gauss

    # Apply wrapping / clipping
    s = jnp.mod(actions[..., 0], 1.0)
    th = jnp.clip(actions[..., 1], -cfg.theta_clip, cfg.theta_clip)
    d = jnp.clip(actions[..., 2], 0.0, cfg.d_max)
    return jnp.stack([s, th, d], axis=-1)


def shift_mean(mean: jax.Array, cfg: SamplerConfig, key: jax.Array) -> jax.Array:
    """Shift mean forward by one step (drop first, append a fresh tail)."""
    new_last = jnp.array([
        jax.random.uniform(jax.random.fold_in(key, 0), ()),
        0.0,
        cfg.d_mean_init,
    ])
    return jnp.concatenate([mean[1:], new_last[None]], axis=0)
