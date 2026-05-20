"""Convert an object-frame push action (s, θ, d) into a sequence of world-frame
mocap waypoints for the kinematic pusher body.

The push primitive has 3 phases (T_lower + T_push + T_lift substeps total):

    Phase 1 (lower): pusher descends from (approach_xy, safe_z) to (approach_xy, push_z)
    Phase 2 (push):  pusher slides from approach_xy to end_xy at push_z
    Phase 3 (lift):  pusher ascends from (end_xy, push_z) to (end_xy, safe_z)

The first waypoint is at safe_z, so setting mocap_pos to it teleports the
pusher harmlessly above the scene (kinematic mocap, no impulse). Subsequent
waypoints are linearly interpolated so the contact phase has constant push
velocity = d / (T_push * dt).
"""
from __future__ import annotations
from dataclasses import dataclass

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class PrimitiveConfig:
    """All quantities are static (Python ints / floats), not traced."""
    T_lower: int = 10
    T_push: int = 280          # 280 × 2ms = 560ms push; with d=5cm → ~9 cm/s — slow & stable
    T_lift: int = 10
    push_z: float = 0.025      # world height of pusher CENTER during contact (must be > sphere_radius)
    safe_z: float = 0.25       # world height for travel/transition (above any YCB obj)
    approach_distance: float = 0.025  # m back-off from contact along -push_dir
    d_max: float = 0.050       # m, max push distance (action 'd' is clipped to [0, d_max])
    sphere_radius: float = 0.02  # m, must match scene_xml pusher_radius

    @property
    def total_steps(self) -> int:
        return self.T_lower + self.T_push + self.T_lift


def _interp_polygon(s: jax.Array, poly_xy: jax.Array, poly_n: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Look up (contact_xy, outward_normal_xy) at arclength parameter s ∈ [0, 1).

    poly_xy, poly_n: (N, 2) jnp arrays sampled uniformly in arclength.
    Returns: (2,), (2,)  in object frame.
    """
    n = poly_xy.shape[0]
    s_mod = jnp.mod(s, 1.0)  # ensure in [0, 1)
    scaled = s_mod * n
    i = jnp.floor(scaled).astype(jnp.int32) % n
    t = scaled - jnp.floor(scaled)
    j = (i + 1) % n
    p = (1 - t) * poly_xy[i] + t * poly_xy[j]
    nn = (1 - t) * poly_n[i] + t * poly_n[j]
    nn = nn / jnp.clip(jnp.linalg.norm(nn), 1e-9, None)
    return p, nn


def _rot2d(angle: jax.Array) -> jax.Array:
    """2x2 rotation matrix."""
    c, s = jnp.cos(angle), jnp.sin(angle)
    return jnp.array([[c, -s], [s, c]])


def decode_primitive(
    action: jax.Array,  # (3,) — (s, theta, d)
    object_xy: jax.Array,  # (2,) — object world xy
    object_yaw: jax.Array,  # scalar — object world yaw
    poly_xy: jax.Array,  # (N, 2) — object-frame polygon points
    poly_n: jax.Array,  # (N, 2) — object-frame outward unit normals
    cfg: PrimitiveConfig,
) -> jax.Array:
    """Returns mocap waypoints of shape (T_total, 3).

    Action layout:
        action[0] = s  ∈ [0, 1) — arclength along polygon (contact location)
        action[1] = θ  ∈ [-π/2, π/2] — push direction rel. to inward normal
                       (clipped via tanh outside this fn if needed)
        action[2] = d  ∈ [0, d_max] — push distance
    """
    s, theta, d = action[0], action[1], action[2]
    # Clip d to [0, d_max] and theta to ±π/2 (keep semantically meaningful range).
    d_clipped = jnp.clip(d, 0.0, cfg.d_max)
    theta_clipped = jnp.clip(theta, -jnp.pi / 2 + 1e-3, jnp.pi / 2 - 1e-3)

    # 1) Interpolate contact & outward normal in OBJECT FRAME
    contact_obj, outward_obj = _interp_polygon(s, poly_xy, poly_n)
    inward_obj = -outward_obj  # push goes INTO the object

    # 2) Push direction in object frame: rotate inward normal by theta
    R_th = _rot2d(theta_clipped)
    push_dir_obj = R_th @ inward_obj  # (2,)
    push_dir_obj = push_dir_obj / jnp.clip(jnp.linalg.norm(push_dir_obj), 1e-9, None)

    # 3) Transform to WORLD FRAME using current object pose
    R_yaw = _rot2d(object_yaw)
    contact_world = R_yaw @ contact_obj + object_xy  # (2,) — point on object surface
    push_dir_world = R_yaw @ push_dir_obj            # (2,)

    # 4) Pusher CENTER position when first in contact: offset by sphere radius
    #    along -push_dir so the sphere touches the surface without penetration.
    sphere_first_contact_xy = contact_world - cfg.sphere_radius * push_dir_world
    # Pusher center at end of push: moved `d` along push_dir from first contact.
    end_xy = sphere_first_contact_xy + d_clipped * push_dir_world
    # Approach point: behind first contact by approach_distance.
    approach_xy = sphere_first_contact_xy - cfg.approach_distance * push_dir_world

    # 5) Build T_total waypoints
    T_l, T_p, T_li = cfg.T_lower, cfg.T_push, cfg.T_lift
    T_total = T_l + T_p + T_li
    safe_z = cfg.safe_z
    push_z = cfg.push_z

    # Phase 1: descend at approach_xy from safe_z -> push_z
    frac_l = (jnp.arange(T_l) + 1.0) / T_l  # (T_l,) — endpoints are inclusive of final
    wp1_xy = jnp.broadcast_to(approach_xy, (T_l, 2))
    wp1_z = safe_z + (push_z - safe_z) * frac_l  # (T_l,)
    wp1 = jnp.concatenate([wp1_xy, wp1_z[:, None]], axis=1)  # (T_l, 3)

    # Phase 2: push from approach_xy -> end_xy at push_z
    frac_p = (jnp.arange(T_p) + 1.0) / T_p  # (T_p,)
    wp2_xy = approach_xy[None, :] + frac_p[:, None] * (end_xy - approach_xy)[None, :]
    wp2_z = jnp.full((T_p,), push_z)
    wp2 = jnp.concatenate([wp2_xy, wp2_z[:, None]], axis=1)

    # Phase 3: lift at end_xy from push_z -> safe_z
    frac_li = (jnp.arange(T_li) + 1.0) / T_li
    wp3_xy = jnp.broadcast_to(end_xy, (T_li, 2))
    wp3_z = push_z + (safe_z - push_z) * frac_li
    wp3 = jnp.concatenate([wp3_xy, wp3_z[:, None]], axis=1)

    return jnp.concatenate([wp1, wp2, wp3], axis=0)  # (T_total, 3)


def quat_to_yaw(q_wxyz: jax.Array) -> jax.Array:
    """Extract yaw (z-axis rotation) from a wxyz quaternion."""
    w, x, y, z = q_wxyz[..., 0], q_wxyz[..., 1], q_wxyz[..., 2], q_wxyz[..., 3]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return jnp.arctan2(siny_cosp, cosy_cosp)
