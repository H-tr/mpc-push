"""Play back the executed trajectory in mujoco.viewer (passive)."""
from __future__ import annotations
import time

import mujoco
import mujoco.viewer
import numpy as np


def playback(mj_model: mujoco.MjModel,
             qpos_seq: np.ndarray,           # (T, nqpos)
             mocap_seq: np.ndarray | None,   # (T, 1, 3) or None
             dt: float,
             slowdown: float = 1.0):
    """Open mujoco.viewer and step through pre-recorded poses.

    qpos_seq[i] is set as data.qpos[:] each frame; mocap_seq[i] sets
    data.mocap_pos[:] if provided. Real-time pacing scaled by `slowdown`.
    """
    data = mujoco.MjData(mj_model)
    with mujoco.viewer.launch_passive(mj_model, data) as viewer:
        viewer.cam.distance = 1.0
        viewer.cam.elevation = -25
        viewer.cam.azimuth = 90
        for i in range(qpos_seq.shape[0]):
            if viewer.is_running() is False:
                break
            data.qpos[:] = qpos_seq[i]
            if mocap_seq is not None:
                data.mocap_pos[:] = mocap_seq[i]
            mujoco.mj_forward(mj_model, data)
            viewer.sync()
            time.sleep(dt * slowdown)
