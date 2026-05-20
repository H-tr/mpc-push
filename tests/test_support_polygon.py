"""Unit tests for the support-polygon extractor with known shapes."""
import numpy as np
import trimesh
import pytest

from model_push.assets.mesh_utils import support_polygon


def test_box_polygon():
    # 4cm x 6cm x 8cm box centered at origin.
    box = trimesh.creation.box(extents=(0.04, 0.06, 0.08))
    poly = support_polygon(box, z_offset=0.005, n_points=64)
    assert poly.n == 64
    # Perimeter ~ 2*(0.04+0.06) = 0.20
    assert 0.18 < poly.perimeter < 0.22, poly.perimeter
    # All points should be inside the box's xy bbox (with simplification tol)
    assert poly.points[:, 0].max() <= 0.022
    assert poly.points[:, 0].min() >= -0.022
    assert poly.points[:, 1].max() <= 0.032
    assert poly.points[:, 1].min() >= -0.032
    # Normals are unit
    assert np.allclose(np.linalg.norm(poly.normals, axis=1), 1.0, atol=1e-5)
    # Normals point outward (dot with point-from-origin > 0)
    dots = (poly.points * poly.normals).sum(axis=1)
    # Should be positive for >90% of points (corners can flip slightly)
    assert (dots > 0).mean() > 0.9


def test_cylinder_polygon():
    cyl = trimesh.creation.cylinder(radius=0.05, height=0.10, sections=32)
    poly = support_polygon(cyl, z_offset=0.01, n_points=128)
    # Perimeter ≈ 2πr = 2π*0.05 ≈ 0.314
    assert 0.29 < poly.perimeter < 0.33, poly.perimeter
    # All points ~r=0.05 from center (within 5% tol due to discretization)
    radii = np.linalg.norm(poly.points, axis=1)
    assert (np.abs(radii - 0.05) < 0.003).mean() > 0.95


def test_polygon_arclength_uniform():
    box = trimesh.creation.box(extents=(0.06, 0.06, 0.06))
    poly = support_polygon(box, n_points=32)
    # Arclengths should be roughly uniformly spaced
    diffs = np.diff(poly.arclengths)
    # All differences should be approximately equal
    assert diffs.std() / diffs.mean() < 0.05
