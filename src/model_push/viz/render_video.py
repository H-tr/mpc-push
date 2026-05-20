"""Offscreen MP4 rendering of executed push trajectories using
mujoco.Renderer (the built-in OpenGL renderer; EGL backend for headless)."""
from __future__ import annotations
import os
# Must set BEFORE importing mujoco
os.environ.setdefault("MUJOCO_GL", "egl")

import math
from dataclasses import dataclass
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np


@dataclass
class CameraSpec:
    distance: float = 0.85
    azimuth: float = 130.0   # deg around z
    elevation: float = -32.0  # deg, negative looks down
    lookat: tuple[float, float, float] = (0.03, 0.03, 0.05)


def make_camera(spec: CameraSpec, mj_model: mujoco.MjModel) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = spec.distance
    cam.azimuth = spec.azimuth
    cam.elevation = spec.elevation
    cam.lookat[:] = np.asarray(spec.lookat, dtype=np.float64)
    return cam


def render_trajectory(
    mj_model: mujoco.MjModel,
    qpos_seq: np.ndarray,     # (T, nq)
    mocap_seq: np.ndarray,    # (T, nmocap, 3)
    out_path: str | Path,
    *,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    physics_dt: float = 0.002,
    slowdown: float = 2.0,
    camera: CameraSpec | None = None,
    pre_pad_frames: int = 30,    # hold on initial frame
    post_pad_frames: int = 60,   # hold on final frame
    overlay_text: str | None = None,
):
    """Render the recorded trajectory to MP4.

    Real time per frame in the source data = physics_dt. We replay at fps,
    so the playback is slowed by `slowdown` × (1 / (fps * physics_dt))×.
    Default fps=30, physics_dt=0.002 → playback already 1/(30*0.002)=16.7× the
    real motion duration; slowdown=2 makes it ~33× slowed for visual clarity.
    """
    camera = camera or CameraSpec()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    T = qpos_seq.shape[0]
    # Subsample physics substeps to target fps without slowdown
    # frames_per_substep = fps * physics_dt → so substeps_per_frame = 1 / (fps * physics_dt)
    substeps_per_frame = max(1, int(round(1.0 / (fps * physics_dt) / slowdown)))
    frame_indices = list(range(0, T, substeps_per_frame))
    if frame_indices[-1] != T - 1:
        frame_indices.append(T - 1)

    data = mujoco.MjData(mj_model)
    cam = make_camera(camera, mj_model)
    renderer = mujoco.Renderer(mj_model, height=height, width=width)
    scene_option = mujoco.MjvOption()
    scene_option.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = False

    # Pre-render the initial frame (hold)
    data.qpos[:] = qpos_seq[0]
    if mocap_seq is not None:
        data.mocap_pos[:] = mocap_seq[0]
    mujoco.mj_forward(mj_model, data)
    renderer.update_scene(data, camera=cam, scene_option=scene_option)
    first_frame = renderer.render()
    if overlay_text:
        first_frame = _overlay_text(first_frame, overlay_text)

    writer = imageio.get_writer(out_path, fps=fps, codec="libx264",
                                quality=8, macro_block_size=1,
                                ffmpeg_params=["-pix_fmt", "yuv420p"])
    try:
        for _ in range(pre_pad_frames):
            writer.append_data(first_frame)
        for i in frame_indices:
            data.qpos[:] = qpos_seq[i]
            if mocap_seq is not None:
                data.mocap_pos[:] = mocap_seq[i]
            mujoco.mj_forward(mj_model, data)
            renderer.update_scene(data, camera=cam, scene_option=scene_option)
            frame = renderer.render()
            if overlay_text:
                frame = _overlay_text(frame, overlay_text)
            writer.append_data(frame)
        # Hold final frame
        for _ in range(post_pad_frames):
            data.qpos[:] = qpos_seq[-1]
            if mocap_seq is not None:
                data.mocap_pos[:] = mocap_seq[-1]
            mujoco.mj_forward(mj_model, data)
            renderer.update_scene(data, camera=cam, scene_option=scene_option)
            frame = renderer.render()
            if overlay_text:
                frame = _overlay_text(frame, overlay_text)
            writer.append_data(frame)
    finally:
        writer.close()
        renderer.close()
    return str(out_path)


def _overlay_text(frame: np.ndarray, text: str) -> np.ndarray:
    """Burn a small caption into the top-left of the frame."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return frame
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img, "RGBA")
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
    except Exception:
        font = ImageFont.load_default()
    pad = 12
    lines = text.split("\n")
    text_w = max(font.getbbox(line)[2] for line in lines)
    text_h = sum(font.getbbox(line)[3] for line in lines) + 4 * (len(lines) - 1)
    draw.rectangle([(pad - 6, pad - 4), (pad + text_w + 6, pad + text_h + 4)],
                   fill=(0, 0, 0, 160))
    y = pad
    for line in lines:
        draw.text((pad, y), line, font=font, fill=(255, 255, 255, 255))
        y += font.getbbox(line)[3] + 4
    return np.array(img)
