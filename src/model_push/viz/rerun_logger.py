"""rerun.io logging for MPPI optimization debug.

Logs per outer MPC iter:
- Object mesh + current pose
- Goal pose marker
- Object pointcloud (object frame, anchored to live pose)
- Top-K/bottom-K sampled trajectory bundles colored by cost
- Chosen action: contact point + push arrow
- Per-iter wall time + cost breakdown

Streams are timed by outer MPC iteration index along the "mpc_step" timeline.
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import rerun as rr
import trimesh


def init(name: str = "push_mpc", addr: str | None = None, save_path: str | None = None):
    rr.init(name, spawn=(addr is None and save_path is None))
    if addr:
        rr.connect_tcp(addr)
    elif save_path:
        rr.save(save_path)


def _mesh3d(mesh: trimesh.Trimesh, color: list[int]):
    return rr.Mesh3D(
        vertex_positions=np.asarray(mesh.vertices, dtype=np.float32),
        triangle_indices=np.asarray(mesh.faces, dtype=np.uint32),
        albedo_factor=color,
    )


def _polygon_lines(polygon_xy: np.ndarray, z_slice: float):
    poly3d = np.concatenate([polygon_xy, np.full((polygon_xy.shape[0], 1), z_slice)], axis=1)
    poly3d = np.concatenate([poly3d, poly3d[:1]], axis=0)
    return rr.LineStrips3D([poly3d.astype(np.float32)], colors=[40, 200, 40, 220], radii=0.0015)


def log_static_scene(workspace_radius: float):
    """Table + workspace boundary; always-visible scaffolding."""
    rr.log(
        "world/table",
        rr.Boxes3D(
            centers=[[0.0, 0.0, -0.025]],
            sizes=[[2 * workspace_radius * 1.05, 2 * workspace_radius * 1.05, 0.05]],
            colors=[[180, 180, 190, 255]],
        ),
        static=True,
    )
    # Workspace circle (32-segment)
    theta = np.linspace(0, 2 * np.pi, 64, endpoint=True)
    circle = np.column_stack([
        workspace_radius * np.cos(theta),
        workspace_radius * np.sin(theta),
        np.full(64, 0.001),
    ]).astype(np.float32)
    rr.log("world/workspace", rr.LineStrips3D([circle], colors=[120, 120, 120, 200], radii=0.001),
           static=True)


def log_object_at(anchor_path: str, translation: np.ndarray, quat_wxyz: np.ndarray,
                  mesh: trimesh.Trimesh, pcd: np.ndarray, polygon_xy: np.ndarray,
                  z_slice: float, color: list[int], pcd_color: list[int]):
    """Anchor an object's mesh + pcd + polygon at a specific pose (static)."""
    rr.log(
        anchor_path,
        rr.Transform3D(
            translation=translation.astype(np.float32),
            rotation=rr.Quaternion(xyzw=[float(quat_wxyz[1]), float(quat_wxyz[2]),
                                          float(quat_wxyz[3]), float(quat_wxyz[0])]),
        ),
        static=True,
    )
    rr.log(f"{anchor_path}/mesh", _mesh3d(mesh, color), static=True)
    rr.log(f"{anchor_path}/pcd",
           rr.Points3D(positions=pcd, colors=pcd_color, radii=0.002), static=True)
    rr.log(f"{anchor_path}/support_polygon", _polygon_lines(polygon_xy, z_slice), static=True)


def log_initial_object(translation, quat_wxyz, mesh, pcd, polygon_xy, z_slice):
    """Translucent blue ghost at the starting pose."""
    log_object_at("world/initial_object", translation, quat_wxyz, mesh, pcd,
                  polygon_xy, z_slice,
                  color=[120, 150, 230, 110], pcd_color=[120, 150, 230, 200])


def log_goal_object(goal_xy, goal_yaw, z, mesh, pcd, polygon_xy, z_slice):
    """Translucent green ghost at the goal pose."""
    qw = float(np.cos(goal_yaw / 2.0))
    qz = float(np.sin(goal_yaw / 2.0))
    quat = np.array([qw, 0.0, 0.0, qz])
    translation = np.array([float(goal_xy[0]), float(goal_xy[1]), z])
    log_object_at("world/goal_object", translation, quat, mesh, pcd,
                  polygon_xy, z_slice,
                  color=[100, 220, 120, 110], pcd_color=[60, 180, 80, 200])


def log_current_object_setup(mesh: trimesh.Trimesh, pcd: np.ndarray,
                              polygon_xy: np.ndarray, z_slice: float):
    """Set up the DYNAMIC object's mesh/pcd (transform is updated per substep)."""
    rr.log("world/object/mesh", _mesh3d(mesh, [240, 165, 60, 255]), static=True)
    rr.log("world/object/pcd",
           rr.Points3D(positions=pcd, colors=[80, 80, 80, 200], radii=0.0018), static=True)
    rr.log("world/object/support_polygon", _polygon_lines(polygon_xy, z_slice), static=True)


def set_step(outer_iter: int, inner_iter: int = 0):
    rr.set_time("mpc_step", sequence=outer_iter)
    rr.set_time("mppi_inner_iter", sequence=inner_iter)


def set_physics_time(seconds: float):
    rr.set_time("physics_time", duration=seconds)


def log_object_pose(translation: np.ndarray, quat_wxyz: np.ndarray):
    """Anchor /world/object at this pose."""
    rr.log(
        "world/object",
        rr.Transform3D(
            translation=translation.astype(np.float32),
            rotation=rr.Quaternion(xyzw=[float(quat_wxyz[1]), float(quat_wxyz[2]),
                                          float(quat_wxyz[3]), float(quat_wxyz[0])]),
        ),
    )




def log_sampled_trajectories(qpos_batch: np.ndarray, costs: np.ndarray,
                              n_top: int = 32, n_bottom: int = 8):
    """qpos_batch: (K, H+1, 7). Log top-n_top low-cost (good) and bottom-n_bottom
    high-cost (bad) trajectories."""
    K = qpos_batch.shape[0]
    order = np.argsort(costs)
    good_idx = order[:n_top]
    bad_idx = order[-n_bottom:]
    # Polyline of xy at slightly elevated z for visibility
    z = 0.005
    good_lines = []
    bad_lines = []
    for i in good_idx:
        pts = qpos_batch[i, :, :3].copy()
        pts[:, 2] = z
        good_lines.append(pts.astype(np.float32))
    for i in bad_idx:
        pts = qpos_batch[i, :, :3].copy()
        pts[:, 2] = z
        bad_lines.append(pts.astype(np.float32))
    rr.log(
        "world/samples/good",
        rr.LineStrips3D(good_lines, colors=[80, 200, 200, 180], radii=0.0015),
    )
    rr.log(
        "world/samples/bad",
        rr.LineStrips3D(bad_lines, colors=[220, 80, 80, 120], radii=0.0008),
    )


def log_chosen_action(contact_world: np.ndarray, push_dir_world: np.ndarray,
                       d: float, push_z: float, thickness_scale: float = 1.0):
    """Log the chosen action's contact point + push direction arrow.

    The arrow's *length* equals the push distance d (the push vector encodes
    direction + distance). thickness_scale > 1 makes it more prominent for
    single-push visualization.
    """
    r = 0.008 * thickness_scale
    rr.log(
        "world/action/contact",
        rr.Points3D(positions=[[float(contact_world[0]), float(contact_world[1]), push_z]],
                    colors=[255, 220, 0, 255], radii=r),
    )
    rr.log(
        "world/action/arrow",
        rr.Arrows3D(
            origins=[[float(contact_world[0]), float(contact_world[1]), push_z]],
            vectors=[[float(push_dir_world[0] * d), float(push_dir_world[1] * d), 0.0]],
            colors=[255, 220, 0, 255],
            radii=0.003 * thickness_scale,
        ),
    )


def log_scalars(outer_iter: int, **values: float):
    """Log scalar time series (cost, wall-time, etc.) to a chart."""
    for name, val in values.items():
        rr.log(f"plots/{name}", rr.Scalars(float(val)))


def log_pusher_pose(pos: np.ndarray, radius: float):
    rr.log(
        "world/pusher",
        rr.Points3D(positions=[pos.astype(np.float32)],
                    colors=[40, 80, 220, 255], radii=radius),
    )


def log_execution_substeps(
    qpos_seq: np.ndarray,           # (T, nq) — full mj qpos for every substep
    mocap_seq: np.ndarray,          # (T, 1, 3) — pusher mocap per substep
    dt: float,                      # physics timestep
    object_qpos_adr: int,           # index of object's free joint qpos
    mocap_id: int,                  # pusher mocap idx
    pusher_radius: float,
    start_outer: int,               # outer MPC iter index this primitive belongs to
    physics_time_offset: float,     # accumulated physics_time before this primitive
    stride: int = 2,                # log every Nth substep to keep file size sane
) -> float:
    """Log object pose + pusher pose at every (strided) physics substep.

    Sets BOTH timelines:
      * mpc_step is held at start_outer for the whole primitive (so scrubbing
        mpc_step still works at outer-iter granularity)
      * physics_time advances by dt per substep (smooth motion timeline)

    Returns the new accumulated physics_time after this primitive.
    """
    T = qpos_seq.shape[0]
    rr.set_time("mpc_step", sequence=start_outer)
    for i in range(0, T, stride):
        rr.set_time("physics_time", duration=physics_time_offset + i * dt)
        # Object pose
        obj_xyz = qpos_seq[i, object_qpos_adr : object_qpos_adr + 3]
        obj_q = qpos_seq[i, object_qpos_adr + 3 : object_qpos_adr + 7]  # wxyz
        rr.log(
            "world/object",
            rr.Transform3D(
                translation=obj_xyz.astype(np.float32),
                rotation=rr.Quaternion(xyzw=[float(obj_q[1]), float(obj_q[2]),
                                              float(obj_q[3]), float(obj_q[0])]),
            ),
        )
        # Pusher
        pp = mocap_seq[i, mocap_id]
        rr.log(
            "world/pusher",
            rr.Points3D(positions=[pp.astype(np.float32)],
                        colors=[40, 80, 220, 255], radii=pusher_radius),
        )
    return physics_time_offset + T * dt


def log_object_trail(qpos_history: list, object_qpos_adr: int):
    """Cumulative trail of executed object xy positions (top-down)."""
    if not qpos_history:
        return
    full = np.concatenate(qpos_history, axis=0)
    xy = full[:, object_qpos_adr : object_qpos_adr + 2]
    pts3 = np.column_stack([xy, np.full(len(xy), 0.003)])
    rr.log(
        "world/object_trail",
        rr.LineStrips3D([pts3.astype(np.float32)], colors=[200, 120, 40, 220], radii=0.002),
    )
