"""Tests for arch-orthogonal planar cross-occlusal loops (Scheme A & Scheme B fallback)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PlanarOcclusalLoops import build_planar_occlusal_loops  # noqa: E402


def _make_synthetic_arch_scene():
    """Create a 3-tooth arch with asymmetric cusps to test planar orthogonality."""
    origin = np.array([-16.0, -8.0, -6.0], dtype=np.float64)
    spacing = np.array([0.4, 0.4, 0.4], dtype=np.float64)
    nx, ny, nz = 81, 41, 36
    xs = origin[0] + np.arange(nx) * spacing[0]
    ys = origin[1] + np.arange(ny) * spacing[1]
    zs = origin[2] + np.arange(nz) * spacing[2]
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")

    # Three teeth along X (y=0), occlusal direction is -Z (upper jaw).
    blockout_sdf = np.full_like(xx, 100.0, dtype=np.float32)
    rng = np.random.default_rng(7)
    pts_list, labs_list = [], []
    for lab, cx in [(1, -10.0), (2, 0.0), (3, 10.0)]:
        r = np.sqrt((xx - cx) ** 2 + yy**2) - 3.2
        z_box = np.maximum(0.0 - zz, zz - 7.0)
        tooth_sdf = np.maximum(r, z_box).astype(np.float32)
        blockout_sdf = np.minimum(blockout_sdf, tooth_sdf)

        # Sample points on tooth crown surface.
        th = rng.uniform(0.0, 2.0 * np.pi, 250)
        rad = rng.uniform(0.0, 3.2, 250)
        top = np.column_stack([cx + rad * np.cos(th), rad * np.sin(th), np.zeros(250)])
        side = np.column_stack([cx + 3.2 * np.cos(th), 3.2 * np.sin(th), rng.uniform(0.0, 6.5, 250)])
        pts_list.append(np.vstack([top, side]))
        labs_list.append(np.full(500, float(lab)))

    # Buccal spline at y = +4.4, lingual spline at y = -4.4, mid-crown z = 3.5.
    x_line = np.linspace(-13.0, 13.0, 120)
    buccal_spline = np.column_stack([x_line, np.full_like(x_line, 4.4), np.full_like(x_line, 3.5)])
    lingual_spline = np.column_stack([x_line, np.full_like(x_line, -4.4), np.full_like(x_line, 3.5)])

    return {
        "points": np.vstack(pts_list),
        "labels": np.concatenate(labs_list),
        "buccal_spline": buccal_spline,
        "lingual_spline": lingual_spline,
        "occ_axis": np.array([0.0, 0.0, -1.0]),
        "blockout_sdf": blockout_sdf,
        "origin": origin,
        "spacing": spacing,
    }


def test_scheme_a_planar_loops_are_strictly_planar_and_on_target_level():
    scene = _make_synthetic_arch_scene()
    target_level = 1.17
    loops, meta = build_planar_occlusal_loops(
        scene["points"],
        scene["labels"],
        scene["buccal_spline"],
        scene["lingual_spline"],
        occ_axis=scene["occ_axis"],
        blockout_sdf=scene["blockout_sdf"],
        origin=scene["origin"],
        spacing=scene["spacing"],
        target_level=target_level,
    )

    assert len(loops) == 3
    for lp, m in zip(loops, meta):
        assert m["method"] == "sdf_planar"
        # 1. Strictly planar (zero out-of-plane deviation).
        assert m["max_plane_deviation_mm"] < 1e-5
        # 2. Plane is strictly perpendicular to the occlusal plane (plane_normal ⟂ occ_axis).
        assert abs(float(np.dot(m["plane_normal"], scene["occ_axis"]))) < 1e-6
        # 3. Endpoints match exact plane-spline intersections on lingual & buccal backbones.
        np.testing.assert_allclose(lp[0], m["pt_lingual"], atol=1e-4)
        np.testing.assert_allclose(lp[-1], m["pt_buccal"], atol=1e-4)
        # 4. Occlusal arch mid-points sit close to blockout_sdf == target_level (never intruding).
        mid_pts = lp[10:-10].astype(np.float64)
        idx = ((mid_pts - scene["origin"]) / scene["spacing"]).T
        vals = ndimage.map_coordinates(scene["blockout_sdf"], idx, order=1, mode="nearest")
        assert float(np.min(vals)) >= 0.5
        assert float(np.median(vals)) == pytest.approx(target_level, abs=0.35)


def test_scheme_b_pointcloud_fallback_is_strictly_planar():
    scene = _make_synthetic_arch_scene()
    loops, meta = build_planar_occlusal_loops(
        scene["points"],
        scene["labels"],
        scene["buccal_spline"],
        scene["lingual_spline"],
        occ_axis=scene["occ_axis"],
        blockout_sdf=None,
    )

    assert len(loops) == 3
    for lp, m in zip(loops, meta):
        assert m["method"] == "pointcloud_planar"
        assert m["max_plane_deviation_mm"] < 1e-5
        assert abs(float(np.dot(m["plane_normal"], scene["occ_axis"]))) < 1e-6
        np.testing.assert_allclose(lp[0], m["pt_lingual"], atol=1e-4)
        np.testing.assert_allclose(lp[-1], m["pt_buccal"], atol=1e-4)
