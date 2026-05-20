"""CPU MuJoCo batched rollout using a Python thread pool.

This is the brute-force alternative to the MJX rollout. It uses the actual
collision mesh (no convex-hull preprocessing) by calling native MuJoCo, which
handles arbitrary triangle meshes correctly. Slower than MJX by ~3-10× on
typical workloads but mesh-correct.

We rely on the fact that MuJoCo's `mj_step` releases the GIL, so a
ThreadPoolExecutor with N workers gives ~N-core parallelism without
multiprocessing overhead.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import mujoco
import numpy as np

from .execute import decode_primitive_np, _quat_to_yaw_np
from .pusher_primitive import PrimitiveConfig


class CpuBatchRollout:
    """Thread-pooled CPU MuJoCo rollouts for a fixed model + scene.

    Reusable across CEM iters: holds the executor + per-thread MjData cache
    so we don't pay allocation overhead per call.
    """

    def __init__(self, mj_model: mujoco.MjModel, nthread: int = 16):
        self.mj_model = mj_model
        self.nthread = nthread
        self.executor = ThreadPoolExecutor(max_workers=nthread)
        # Pool of MjData instances (one per thread). Each worker grabs one.
        self._pool: list[tuple[mujoco.MjData, "object"]] = []
        import threading
        self._lock = threading.Lock()
        for _ in range(nthread):
            self._pool.append((mujoco.MjData(mj_model), object()))

    def _acquire(self) -> mujoco.MjData:
        with self._lock:
            d, _ = self._pool.pop()
            return d

    def _release(self, d: mujoco.MjData):
        with self._lock:
            self._pool.append((d, object()))

    def rollout_one(self, init_qpos: np.ndarray, init_qvel: np.ndarray,
                    init_mocap: np.ndarray, mocap_traj: np.ndarray,
                    mocap_id: int, object_qpos_adr: int) -> np.ndarray:
        """One single rollout. Returns final object qpos[:7] of shape (7,)."""
        d = self._acquire()
        try:
            d.qpos[:] = init_qpos
            d.qvel[:] = init_qvel
            d.mocap_pos[:] = init_mocap
            mujoco.mj_forward(self.mj_model, d)
            for t in range(mocap_traj.shape[0]):
                d.mocap_pos[mocap_id] = mocap_traj[t]
                mujoco.mj_step(self.mj_model, d)
            return d.qpos[object_qpos_adr : object_qpos_adr + 7].copy()
        finally:
            self._release(d)

    def batched_rollout_h1(self, init_data: mujoco.MjData,
                            action_batch: np.ndarray,           # (K, 3) — single primitive each
                            poly_xy: np.ndarray, poly_n: np.ndarray,
                            prim_cfg: PrimitiveConfig,
                            mocap_id: int, object_qpos_adr: int) -> np.ndarray:
        """Returns (K, 2, 7): object qpos at start (broadcast) and after the
        primitive."""
        K = action_batch.shape[0]
        init_qpos = init_data.qpos.copy()
        init_qvel = init_data.qvel.copy()
        init_mocap = init_data.mocap_pos.copy()

        # All samples start from the same object pose; decode each action's
        # mocap trajectory off that pose.
        obj_xy = init_qpos[object_qpos_adr : object_qpos_adr + 2]
        obj_quat = init_qpos[object_qpos_adr + 3 : object_qpos_adr + 7]
        obj_yaw = _quat_to_yaw_np(obj_quat)

        # Decode all K mocap trajectories upfront (cheap numpy work)
        mocap_trajs = np.zeros((K, prim_cfg.total_steps, 3), dtype=np.float64)
        for k in range(K):
            traj, _ = decode_primitive_np(action_batch[k], obj_xy, obj_yaw,
                                          poly_xy, poly_n, prim_cfg)
            mocap_trajs[k] = traj

        # Dispatch parallel rollouts
        futures = [
            self.executor.submit(self.rollout_one, init_qpos, init_qvel,
                                 init_mocap, mocap_trajs[k], mocap_id,
                                 object_qpos_adr)
            for k in range(K)
        ]
        final_qpos = np.stack([f.result() for f in futures])  # (K, 7)
        init_obj_qpos = init_qpos[object_qpos_adr : object_qpos_adr + 7]
        return np.stack([np.tile(init_obj_qpos, (K, 1)), final_qpos], axis=1)  # (K, 2, 7)

    def shutdown(self):
        self.executor.shutdown(wait=True)
