"""MJX rollout of an H-step push-primitive sequence.

The shape of the rollout graph is:

    scan over H push primitives:
        decode (s, θ, d) + current object pose -> (T_substeps, 3) mocap waypoints
        scan over T_substeps:
            set mocap_pos, mjx.step
        return final mjd, snapshot of object qpos (7,)

The single-sample `rollout(...)` is then `jax.vmap`-ed across K samples in
`batched_rollout(...)`. K, H, T are static so JIT caches one graph that
persists across MPC iters.
"""
from __future__ import annotations
from functools import partial

import jax
import jax.numpy as jnp
import mujoco.mjx as mjx

from .pusher_primitive import PrimitiveConfig, decode_primitive, quat_to_yaw


def _step_with_mocap(mjx_model, mjd, mocap_pos, mocap_id: int):
    """Set the pusher mocap to `mocap_pos` then step physics once."""
    new_mocap = mjd.mocap_pos.at[mocap_id].set(mocap_pos)
    mjd = mjd.replace(mocap_pos=new_mocap)
    return mjx.step(mjx_model, mjd)


def _primitive_scan(mjx_model, mjd, action, poly_xy, poly_n, cfg: PrimitiveConfig,
                    obj_qpos_adr: int, mocap_id: int):
    """Run one H-step push primitive on a single mjx.Data. Returns (mjd_final,
    object_qpos7) where object_qpos7 has shape (7,) (xyz + wxyz)."""
    # Extract current object pose in world frame
    obj_xy = jax.lax.dynamic_slice(mjd.qpos, (obj_qpos_adr,), (2,))
    obj_quat = jax.lax.dynamic_slice(mjd.qpos, (obj_qpos_adr + 3,), (4,))
    obj_yaw = quat_to_yaw(obj_quat)
    # Build mocap waypoint sequence (T_total, 3) in world frame
    mocap_seq = decode_primitive(action, obj_xy, obj_yaw, poly_xy, poly_n, cfg)

    def sub_step(mjd_inner, mocap):
        mjd_inner = _step_with_mocap(mjx_model, mjd_inner, mocap, mocap_id)
        return mjd_inner, None

    mjd_out, _ = jax.lax.scan(sub_step, mjd, mocap_seq)
    obj_qpos7 = jax.lax.dynamic_slice(mjd_out.qpos, (obj_qpos_adr,), (7,))
    return mjd_out, obj_qpos7


def make_rollout_fn(mjx_model, cfg: PrimitiveConfig, obj_qpos_adr: int, mocap_id: int):
    """Build and return a JIT-compiled rollout function.

    The returned function has signature:
        rollout(mjd_init, action_seq, poly_xy, poly_n) -> qpos_seq

    where:
        mjd_init: mjx.Data (single, not batched)
        action_seq: (H, 3) jax array
        poly_xy: (N, 2)
        poly_n: (N, 2)

    Returns:
        qpos_seq: (H + 1, 7) — object pose at t = 0, 1, ..., H
    """

    def rollout(mjd_init, action_seq, poly_xy, poly_n):
        def body(mjd, action):
            return _primitive_scan(mjx_model, mjd, action, poly_xy, poly_n,
                                   cfg, obj_qpos_adr, mocap_id)
        # Initial snapshot
        obj_qpos0 = jax.lax.dynamic_slice(mjd_init.qpos, (obj_qpos_adr,), (7,))
        _, qpos_seq = jax.lax.scan(body, mjd_init, action_seq)
        # qpos_seq: (H, 7) — pose AFTER each primitive
        return jnp.concatenate([obj_qpos0[None, :], qpos_seq], axis=0)  # (H+1, 7)

    rollout_jit = jax.jit(rollout)

    # Batched version: vmap over the first dim of action_seq batch.
    # mjd_init and poly are shared (None axis).
    def batched_rollout(mjd_init, action_seq_batch, poly_xy, poly_n):
        return jax.vmap(rollout, in_axes=(None, 0, None, None))(
            mjd_init, action_seq_batch, poly_xy, poly_n
        )

    batched_rollout_jit = jax.jit(batched_rollout)

    return rollout_jit, batched_rollout_jit
