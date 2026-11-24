"""Tests for the uniform-thickness shell band, polynomial smax D-profile, and cross-section checks."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from CheckGuideCrossSection import measure_arch_wall_thickness  # noqa: E402
from OpenFrameGuide_CompleteEngine import (  # noqa: E402
    DEFAULT_CLEARANCE_GAP,
    DEFAULT_WALL_THICKNESS,
    MacroBackboneSDFEngine,
    _project_points_to_sdf_level,
    build_shell_band_sdf,
)


def test_shell_band_sdf_boundaries():
    d = np.array([-1.0, 0.0, 0.12, 1.62, 3.12, 4.0], dtype=np.float32)
    shell = build_shell_band_sdf(d, gap=0.12, wall_thickness=3.0)
    assert shell[0] > 1.0
    assert shell[1] == pytest.approx(0.12, abs=1e-5)
    assert shell[2] == pytest.approx(0.0, abs=1e-5)
    assert shell[3] == pytest.approx(-1.5, abs=1e-5)
    assert shell[4] == pytest.approx(0.0, abs=1e-5)
    assert shell[5] == pytest.approx(0.88, abs=1e-5)

    with pytest.raises(ValueError):
        build_shell_band_sdf(d, gap=-0.1, wall_thickness=3.0)
    with pytest.raises(ValueError):
        build_shell_band_sdf(d, gap=0.12, wall_thickness=0.0)


def test_smax_poly_is_conservative_and_smooth():
    a = np.linspace(-2.0, 2.0, 81, dtype=np.float32)
    b = np.zeros_like(a)
    k = 0.6
    out = MacroBackboneSDFEngine._smax_poly(a, b, k=k)

    # Smooth max is always >= hard max, guaranteeing zero intrusion past the shell inner surface.
    assert np.all(out >= np.maximum(a, b) - 1e-6)
    # Exact hard max outside the blend zone |a - b| >= k.
    far = np.abs(a - b) >= k
    np.testing.assert_allclose(out[far], np.maximum(a, b)[far], atol=1e-6)
    # At a == b == 0, polynomial smax adds k / 4.
    mid = np.argmin(np.abs(a))
    assert float(out[mid]) == pytest.approx(k * 0.25, abs=1e-5)


def test_d_shaped_cross_section_profile_and_thickness():
    c = DEFAULT_CLEARANCE_GAP
    t_wall = DEFAULT_WALL_THICKNESS
    n = np.linspace(-1.0, 4.5, 551, dtype=np.float32)
    v = np.linspace(-3.0, 3.0, 121, dtype=np.float32)
    nn, vv = np.meshgrid(n, v, indexing="ij")

    d_shell = build_shell_band_sdf(nn, gap=c, wall_thickness=t_wall)
    center_n = c + 0.35 * t_wall
    d_skel = np.sqrt((nn - center_n) ** 2 + vv**2).astype(np.float32) - np.float32(2.3)
    d_guide = MacroBackboneSDFEngine._smax_poly(d_shell, d_skel, k=0.6)

    # Zero intrusion into the scan (n <= 0) and clearance gap (n < c).
    assert np.all(d_guide[nn < c - 1e-3] > 0.0)

    # Flat side on the tooth surface at n = c across the inner base.
    base_slice = np.abs(v) <= 1.2
    for j in np.where(base_slice)[0]:
        col = n[d_guide[:, j] <= 0.0]
        assert len(col) > 0
        assert float(col[0]) == pytest.approx(c, abs=0.02)

    # Centerline thickness >= 2.5 mm and close to t_wall = 3.0 mm.
    mid_j = len(v) // 2
    center_inside = n[d_guide[:, mid_j] <= 0.0]
    center_thickness = float(center_inside[-1] - center_inside[0])
    assert center_thickness >= 2.5
    assert center_thickness <= t_wall + 0.02

    # Dome profile: outer extent at |v| = 1.8 mm is strictly less than at v = 0.
    shoulder_j = int(np.argmin(np.abs(v - 1.8)))
    shoulder_inside = n[d_guide[:, shoulder_j] <= 0.0]
    assert len(shoulder_inside) > 0
    assert float(shoulder_inside[-1]) < float(center_inside[-1]) - 0.15


def test_measure_arch_wall_thickness_distinguishes_d_profile_from_crescent():
    origin = np.array([-2.0, -5.0, -4.0], dtype=np.float64)
    spacing = np.array([0.2, 0.2, 0.2], dtype=np.float64)
    xs = origin[0] + np.arange(36) * spacing[0]
    ys = origin[1] + np.arange(51) * spacing[1]
    zs = origin[2] + np.arange(41) * spacing[2]
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")

    # Planar block-out surface at x = 0 (outward normal +x).
    blockout_sdf = xx.astype(np.float32)
    c = DEFAULT_CLEARANCE_GAP
    t_wall = DEFAULT_WALL_THICKNESS
    d_shell = build_shell_band_sdf(blockout_sdf, gap=c, wall_thickness=t_wall)

    # Spline runs along y at z = 0.
    spline_y = np.linspace(-3.0, 3.0, 40)
    center_x = c + 0.35 * t_wall
    spline_pts = np.column_stack([np.full_like(spline_y, center_x), spline_y, np.zeros_like(spline_y)])

    d_skel = np.sqrt((xx - center_x) ** 2 + zz**2).astype(np.float32) - np.float32(2.3)
    d_after = MacroBackboneSDFEngine._smax_poly(d_shell, d_skel, k=0.6)

    # Legacy circular tube of radius 0.75 centered on x = 0, subtracted by blockout_sdf.
    d_tube = np.sqrt(xx**2 + zz**2).astype(np.float32) - np.float32(0.75)
    d_before_sub = np.maximum(d_tube, np.float32(c) - blockout_sdf)

    after_stats = measure_arch_wall_thickness(d_after, blockout_sdf, origin, spacing, spline_pts, n_samples=20)
    before_stats = measure_arch_wall_thickness(d_before_sub, blockout_sdf, origin, spacing, spline_pts, n_samples=20)

    assert after_stats["min_thickness_mm"] >= 2.5
    assert after_stats["max_blockout_intrusion_mm"] == 0.0
    assert before_stats["min_thickness_mm"] < 1.0


def test_curve_projection_does_not_tear_across_edentulous_gap():
    origin = np.array([-4.0, -8.0, -4.0], dtype=np.float64)
    spacing = np.array([0.4, 0.4, 0.4], dtype=np.float64)
    xs = origin[0] + np.arange(26) * spacing[0]
    ys = origin[1] + np.arange(41) * spacing[1]
    zs = origin[2] + np.arange(26) * spacing[2]
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")

    # Two teeth separated by an edentulous gap along y (y in [-3.5, +3.5]).
    tooth_a = np.sqrt(xx**2 + (yy + 5.5) ** 2 + zz**2) - 2.0
    tooth_b = np.sqrt(xx**2 + (yy - 5.5) ** 2 + zz**2) - 2.0
    blockout_sdf = np.minimum(tooth_a, tooth_b).astype(np.float32)
    grad_xyz = np.gradient(blockout_sdf, spacing[0], spacing[1], spacing[2])

    # Smooth spline bridging across the gap at x = 2.0, z = 0.0.
    y_line = np.linspace(-6.0, 6.0, 121)
    raw_curve = np.column_stack([np.full_like(y_line, 2.0), y_line, np.zeros_like(y_line)])

    projected = _project_points_to_sdf_level(
        raw_curve,
        blockout_sdf,
        grad_xyz,
        origin,
        spacing,
        target_value=1.17,
        is_curve=True,
    )
    step_lengths = np.linalg.norm(np.diff(projected, axis=0), axis=1)
    # Curve stays smooth and continuous without tearing toward the two adjacent teeth.
    assert float(np.max(step_lengths)) < 0.3
    assert np.all(np.diff(projected[:, 1]) > 0.0)

