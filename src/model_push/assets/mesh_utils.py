"""Mesh loading + 2D support-polygon extraction.

The support polygon is a closed curve in the object's local xy-plane (at
z = z_min + eps) that describes where a pusher operating at table height can
contact the object. We resample it to a fixed number of points uniformly
spaced in arclength, and compute outward-pointing 2D normals at each point.
These (point, normal) pairs are the contact candidates for MPPI.
"""
from __future__ import annotations
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from shapely.geometry import Polygon as ShapelyPolygon


CACHE_DIR = Path(__file__).resolve().parents[3] / "cache" / "meshes"


def ensure_mujoco_compatible_mesh(mesh_path: Path | str, scale: float = 1.0,
                                   convex_hull: bool = False) -> Path:
    """Return a path to a .obj (or .stl) version of the mesh, converting from
    .ply if needed. MuJoCo's compiler reads .obj, .stl, and .msh but not .ply.

    The converted file is cached under cache/meshes/ keyed by a hash of the
    source path + mtime + scale + convex_hull flag, so subsequent calls are
    free.

    If convex_hull=True, also computes the 3D convex hull of the mesh before
    saving. MJX's mesh-vs-sphere contact has a degenerate case when the
    input mesh has near-coplanar faces with >20 vertices (a common YCB
    artifact), causing it to silently emit zero contact force regardless of
    the action. The convex hull eliminates this — it is a clean polytope
    with at most ~50 well-separated faces."""
    p = Path(mesh_path)
    suffix = p.suffix.lower()
    if suffix not in {".obj", ".stl", ".msh", ".ply"}:
        raise ValueError(f"unsupported mesh format: {p}")
    # Need conversion if format wrong OR convex_hull requested.
    if suffix in {".obj", ".stl", ".msh"} and not convex_hull:
        return p
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    stat = p.stat()
    tag = "hull" if convex_hull else "raw"
    key = hashlib.sha1(f"{p}|{stat.st_mtime_ns}|{scale}|{tag}".encode()).hexdigest()[:16]
    out = CACHE_DIR / f"{p.stem}_{tag}_{key}.obj"
    if not out.exists():
        m = trimesh.load(str(p), force="mesh")
        if not isinstance(m, trimesh.Trimesh):
            m = trimesh.util.concatenate(tuple(m.geometry.values()))
        if convex_hull:
            m = m.convex_hull
        m.export(str(out))
    return out


@dataclass(frozen=True)
class SupportPolygon:
    points: np.ndarray   # (N, 2) — xy in object frame, arclength-uniform
    normals: np.ndarray  # (N, 2) — outward unit normals
    arclengths: np.ndarray  # (N,) — cumulative arclength, normalized to [0, 1]
    perimeter: float     # total perimeter (m)
    z_slice: float       # the z height (object frame) where the polygon was extracted

    @property
    def n(self) -> int:
        return self.points.shape[0]


def load_mesh(path: Path | str, scale: float = 1.0) -> trimesh.Trimesh:
    """Load a triangle mesh, optionally rescaled. Returns a single Trimesh
    (concatenates multi-mesh scenes)."""
    m = trimesh.load(str(path), force="mesh")
    if not isinstance(m, trimesh.Trimesh):
        # Scene -> concatenate
        m = trimesh.util.concatenate(tuple(m.geometry.values()))
    if scale != 1.0:
        m = m.copy()
        m.apply_scale(scale)
    return m


def _largest_closed_loop(path3d: trimesh.path.Path3D) -> np.ndarray | None:
    """Pick the longest closed entity from a Path3D and return its (M, 2) xy
    polyline (z is ignored). Returns None if no closed loop is found."""
    # path3d.discrete returns a list of (M_i, 3) polylines, one per entity.
    if len(path3d.entities) == 0:
        return None
    best = None
    best_len = -1.0
    discrete = path3d.discrete
    for entity, poly in zip(path3d.entities, discrete):
        if not getattr(entity, "closed", False):
            continue
        # arclength of the loop
        diffs = np.diff(poly, axis=0)
        length = float(np.linalg.norm(diffs, axis=1).sum())
        if length > best_len:
            best_len = length
            best = poly
    if best is None:
        # Fall back to the longest entity even if not flagged closed.
        for poly in discrete:
            diffs = np.diff(poly, axis=0)
            length = float(np.linalg.norm(diffs, axis=1).sum())
            if length > best_len:
                best_len = length
                best = poly
    if best is None:
        return None
    # Project to xy and ensure closed (first == last)
    xy = best[:, :2]
    if not np.allclose(xy[0], xy[-1]):
        xy = np.vstack([xy, xy[:1]])
    return xy


def _resample_closed_polygon(poly_xy: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Given a closed polyline poly_xy (M, 2) with poly_xy[0] == poly_xy[-1],
    return n points sampled uniformly in arclength along the polygon plus
    their cumulative arclengths normalized to [0, 1)."""
    diffs = np.diff(poly_xy, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cumlen = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cumlen[-1])
    target = np.linspace(0.0, total, n, endpoint=False)
    pts = np.empty((n, 2))
    idx = np.searchsorted(cumlen, target, side="right") - 1
    idx = np.clip(idx, 0, len(seg_lens) - 1)
    for k in range(n):
        i = idx[k]
        seg_start = cumlen[i]
        seg_len = max(seg_lens[i], 1e-12)
        t = (target[k] - seg_start) / seg_len
        pts[k] = poly_xy[i] + t * diffs[i]
    return pts, target / total, total


def _outward_normals_2d(points: np.ndarray, ccw: bool) -> np.ndarray:
    """For a closed polygon ordered CCW (counter-clockwise), the outward normal
    at vertex i is the 90° clockwise rotation of the tangent. For CW, rotate
    the other way."""
    n = points.shape[0]
    # Tangent at i ≈ p[i+1] - p[i-1]
    tangents = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents = tangents / np.clip(norms, 1e-12, None)
    if ccw:
        normals = np.stack([tangents[:, 1], -tangents[:, 0]], axis=1)
    else:
        normals = np.stack([-tangents[:, 1], tangents[:, 0]], axis=1)
    return normals


def support_polygon(
    mesh: trimesh.Trimesh,
    z_offset: float = 0.005,
    n_points: int = 128,
    simplify_tol: float = 0.001,
) -> SupportPolygon:
    """Extract the 2D support polygon of a mesh in its local frame.

    We slice the mesh at z = z_min + z_offset, take the largest closed loop,
    simplify with Shapely (Douglas-Peucker), and resample n_points uniformly
    in arclength with outward normals.

    The polygon is in the object's *local* frame (so it is pose-invariant)."""
    z_min = float(mesh.bounds[0, 2])
    z_max = float(mesh.bounds[1, 2])
    z_slice = z_min + z_offset
    if z_slice >= z_max:
        # Object is paper-thin; clamp.
        z_slice = (z_min + z_max) / 2.0

    section: trimesh.path.Path3D | None = mesh.section(
        plane_origin=[0.0, 0.0, z_slice], plane_normal=[0.0, 0.0, 1.0]
    )
    if section is None:
        # Fallback: project the mesh to xy and take convex hull.
        xy = mesh.vertices[:, :2]
        hull = trimesh.path.polygons.projected(mesh, normal=[0, 0, 1])
        if hull is None:
            from shapely.geometry import MultiPoint
            hull = MultiPoint(xy).convex_hull
        poly_xy = np.asarray(hull.exterior.coords)
    else:
        loop = _largest_closed_loop(section)
        if loop is None:
            # Final fallback as above
            xy = mesh.vertices[:, :2]
            from shapely.geometry import MultiPoint
            hull = MultiPoint(xy).convex_hull
            poly_xy = np.asarray(hull.exterior.coords)
        else:
            poly_xy = loop

    # Simplify with shapely to remove tiny segments.
    sp = ShapelyPolygon(poly_xy)
    if not sp.is_valid:
        sp = sp.buffer(0)
        if sp.is_empty:
            # Final fallback: convex hull of original points.
            sp = ShapelyPolygon(poly_xy).convex_hull
    if hasattr(sp, "geoms"):
        # MultiPolygon: take largest
        sp = max(sp.geoms, key=lambda p: p.area)
    sp = sp.simplify(simplify_tol, preserve_topology=True)
    # Ensure CCW (positive area in shapely means CCW).
    coords = np.asarray(sp.exterior.coords)
    is_ccw = sp.exterior.is_ccw
    pts, arcs, perimeter = _resample_closed_polygon(coords, n_points)
    normals = _outward_normals_2d(pts, ccw=is_ccw)
    return SupportPolygon(
        points=pts.astype(np.float32),
        normals=normals.astype(np.float32),
        arclengths=arcs.astype(np.float32),
        perimeter=float(perimeter),
        z_slice=float(z_slice),
    )
