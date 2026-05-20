"""Mesh -> surface pointcloud (for visualization + contact candidate display)."""
from __future__ import annotations

import numpy as np
import trimesh


def sample_surface(mesh: trimesh.Trimesh, n: int = 1024, seed: int = 0) -> np.ndarray:
    """Sample n points uniformly on the mesh surface (in object frame)."""
    rng = np.random.default_rng(seed)
    pts, _ = trimesh.sample.sample_surface(mesh, n, seed=int(rng.integers(0, 2**31 - 1)))
    return np.asarray(pts, dtype=np.float32)
