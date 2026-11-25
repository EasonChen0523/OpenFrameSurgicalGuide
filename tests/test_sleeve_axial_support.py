"""Tests for sleeve axial support: drill-path clearance, zero scan intrusion,
rest-pad connectivity, and support_mode='none' regression.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import pyvista as pv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from CheckSleeveSupport import (  # noqa: E402
    check_rest_pad_connectivity,
    evaluate_sleeve_supports,
    measure_member_min_thickness,
    measure_sleeve_drill_clearance,
)
from OpenFrameGuide_CompleteEngine import (  # noqa: E402
    DEFAULT_CLEARANCE_GAP,
    MacroBackboneSDFEngine,
)
from SleeveAxialSupport import (  # noqa: E402
    apply_sleeve_axial_support,
    smin_poly,
    validate_support_params,
)


def _make_synthetic_scene(voxel_size: float = 0.4):
    """Build a synthetic 2-tooth + 1-sleeve 3D SDF scene (upper-jaw convention, axis = -Z)."""
    origin = np.array([-14.0, -7.0, -6.0], dtype=np.float64)
    spacing = np.array([voxel_size, voxel_size, voxel_size], dtype=np.float64)
    nx = int(round(28.0 / voxel_size)) + 1
    ny = int(round(14.0 / voxel_size)) + 1
    nz = int(round(18.0 / voxel_size)) + 1

    xs = origin[0] + np.arange(nx) * spacing[0]
    ys = origin[1] + np.arange(ny) * spacing[1]
    zs = origin[2] + np.arange(nz) * spacing[2]
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")

    # Gingival plane at z >= 9.0 (apical) + two neighboring cylindrical teeth at x = -7.5 and x = +7.5
    # with occlusal flat tops at z = 0.0 (occlusal is -Z, matching upper_mod).
    gingiva_sdf = (9.0 - zz).astype(np.float32)

    def _tooth_sdf(cx: float) -> np.ndarray:
        r = np.sqrt((xx - cx) ** 2 + yy**2) - 3.2
        z_box = np.maximum(0.0 - zz, zz - 9.5)
        return np.maximum(r, z_box).astype(np.float32)

    tooth_left_sdf = _tooth_sdf(-7.5)
    tooth_right_sdf = _tooth_sdf(+7.5)
    blockout_sdf = np.minimum(gingiva_sdf, np.minimum(tooth_left_sdf, tooth_right_sdf)).astype(np.float32)

    # Segmented tooth point cloud sampled on the two tooth crowns.
    rng = np.random.default_rng(42)
    pts_list = []
    labs_list = []
    for lab, cx in [(10, -7.5), (13, +7.5)]:
        theta = rng.uniform(0.0, 2.0 * np.pi, 300)
        rad = rng.uniform(0.0, 3.0, 300)
        z_top = np.zeros(300)
        top_pts = np.column_stack([cx + rad * np.cos(theta), rad * np.sin(theta), z_top])

        theta_s = rng.uniform(0.0, 2.0 * np.pi, 300)
        z_s = rng.uniform(0.0, 8.5, 300)
        side_pts = np.column_stack([cx + 3.2 * np.cos(theta_s), 3.2 * np.sin(theta_s), z_s])

        tooth_pts = np.vstack([top_pts, side_pts])
        pts_list.append(tooth_pts)
        labs_list.append(np.full(len(tooth_pts), float(lab)))

    points = np.vstack(pts_list)
    labels = np.concatenate(labs_list)

    # Implant sleeve at x = 0, y = 0, platform at z = 9.0, axis = [0, 0, -1], offset = 2.0, height = 5.0
    # -> sleeve spans z in [2.0, 7.0], center at z = 4.5, lower opening at z = 7.0.
    global_spec = {
        "inner_diameter": 2.3,
        "outer_diameter": 4.0,
        "height": 5.0,
        "platform_offset": 2.0,
        "has_stopper": True,
        "stopper_inner_diameter": 2.0,
        "stopper_height": 2.0,
    }
    sites = [
        {
            "site_id": 1,
            "platform_center": [0.0, 0.0, 9.0],
            "insertion_vector": [0.0, 0.0, -1.0],
            "platform_offset": 2.0,
        }
    ]

    # Build baseline guide SDF containing just the sleeve body with stepped bore.
    sc = np.array([0.0, 0.0, 4.5], dtype=np.float32)
    vec = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    h = ((zz - sc[2]) * vec[2]).astype(np.float32)
    r = np.sqrt(xx**2 + yy**2).astype(np.float32)
    half_h = np.float32(2.5)
    sdf_body = np.maximum(r - np.float32(2.0), np.maximum(h - half_h, -h - half_h))
    sdf_hole_lower = np.maximum(r - np.float32(1.0), np.maximum(h - np.float32(3.0), -h - np.float32(3.0)))
    sdf_hole_upper = np.maximum(r - np.float32(1.15), np.maximum(h - np.float32(3.0), -(h - np.float32(-0.5))))
    sdf_hole = np.minimum(sdf_hole_lower, sdf_hole_upper)
    base_guide_sdf = np.maximum(sdf_body, -sdf_hole).astype(np.float32)

    return {
        "guide_sdf": base_guide_sdf,
        "blockout_sdf": blockout_sdf,
        "origin": origin,
        "spacing": spacing,
        "sites": sites,
        "global_spec": global_spec,
        "points": points,
        "labels": labels,
    }


def _extract_mesh(sdf: np.ndarray, origin: np.ndarray, spacing: np.ndarray) -> pv.PolyData:
    grid = pv.ImageData()
    grid.dimensions = np.array(sdf.shape)
    grid.origin = origin
    grid.spacing = spacing
    grid.point_data["values"] = sdf.ravel(order="F")
    return grid.contour([0.0], scalars="values", method="marching_cubes")


def test_validate_support_params():
    validate_support_params("none")
    validate_support_params("ribs")
    validate_support_params("struts", strut_angle_deg=40.0, blend_radius=0.5, drill_clearance_mm=2.0)

    with pytest.raises(ValueError):
        validate_support_params("invalid_mode")
    with pytest.raises(ValueError):
        validate_support_params("struts", strut_angle_deg=0.0)
    with pytest.raises(ValueError):
        validate_support_params("struts", strut_angle_deg=90.0)
    with pytest.raises(ValueError):
        validate_support_params("ribs", blend_radius=-0.1)
    with pytest.raises(ValueError):
        validate_support_params("ribs", drill_clearance_mm=-0.5)


def test_support_mode_none_reproduces_baseline_exact():
    scene = _make_synthetic_scene(voxel_size=0.5)
    out_sdf, info = apply_sleeve_axial_support(
        scene["guide_sdf"],
        origin=scene["origin"],
        spacing=scene["spacing"],
        sites=scene["sites"],
        global_spec=scene["global_spec"],
        points=scene["points"],
        labels=scene["labels"],
        blockout_sdf=scene["blockout_sdf"],
        support_mode="none",
    )
    assert info["support_mode"] == "none"
    assert info["support_sdf"] is None
    np.testing.assert_array_equal(out_sdf, scene["guide_sdf"])


@pytest.mark.parametrize("support_mode", ["ribs", "struts"])
def test_axial_support_clearance_intrusion_and_connectivity(support_mode):
    scene = _make_synthetic_scene(voxel_size=0.4)
    gap = DEFAULT_CLEARANCE_GAP
    out_sdf, info = apply_sleeve_axial_support(
        scene["guide_sdf"],
        origin=scene["origin"],
        spacing=scene["spacing"],
        sites=scene["sites"],
        global_spec=scene["global_spec"],
        points=scene["points"],
        labels=scene["labels"],
        blockout_sdf=scene["blockout_sdf"],
        gap=gap,
        support_mode=support_mode,
        strut_angle_deg=40.0,
        blend_radius=0.5,
        drill_clearance_mm=2.0,
    )

    # 1. Zero intrusion into blocked-out scan: everywhere guide_sdf <= 0, blockout_sdf >= gap.
    solid = out_sdf <= 0.0
    assert np.any(solid)
    min_blockout_on_guide = float(np.min(scene["blockout_sdf"][solid]))
    assert min_blockout_on_guide >= gap - 1e-4

    # 2. Drill-path clearance >= 2.0 mm below sleeve opening along the implant axis.
    mesh = _extract_mesh(out_sdf, scene["origin"], scene["spacing"])
    rec = info["sleeves"][0]
    clearance = measure_sleeve_drill_clearance(
        mesh,
        rec["sleeve_center"],
        rec["axis"],
        rec["height"],
        cylinder_radius_mm=2.0,
    )
    assert clearance["drill_clearance_mm"] >= 2.0
    assert clearance["obstructing_vertices"] == 0

    # 3. Minimum support thickness is substantial (~2.0 mm for ribs, ~2.3 mm for struts).
    thicknesses = [
        measure_member_min_thickness(out_sdf, scene["origin"], scene["spacing"], rec, m)
        for m in rec["members"]
    ]
    assert len(thicknesses) == 2
    assert min(thicknesses) >= 1.7

    # 4. Sleeve is topologically connected to both mesial & distal occlusal rest pads,
    #    and the two mesial/distal support directions are strictly collinear (coplanar).
    conn = check_rest_pad_connectivity(out_sdf, scene["origin"], scene["spacing"], rec)
    assert conn["connected"] is True
    assert len(conn["connected_pads"]) == 2
    u0 = rec["members"][0]["u_dir"]
    u1 = rec["members"][1]["u_dir"]
    assert float(np.dot(u0, u1)) == pytest.approx(-1.0, abs=1e-6)


def test_strut_angle_parameter_changes_arch_geometry():
    scene = _make_synthetic_scene(voxel_size=0.5)
    sdf_30, info_30 = apply_sleeve_axial_support(
        scene["guide_sdf"],
        origin=scene["origin"],
        spacing=scene["spacing"],
        sites=scene["sites"],
        global_spec=scene["global_spec"],
        points=scene["points"],
        labels=scene["labels"],
        blockout_sdf=scene["blockout_sdf"],
        support_mode="struts",
        strut_angle_deg=30.0,
    )
    sdf_45, info_45 = apply_sleeve_axial_support(
        scene["guide_sdf"],
        origin=scene["origin"],
        spacing=scene["spacing"],
        sites=scene["sites"],
        global_spec=scene["global_spec"],
        points=scene["points"],
        labels=scene["labels"],
        blockout_sdf=scene["blockout_sdf"],
        support_mode="struts",
        strut_angle_deg=45.0,
    )
    assert info_30["strut_angle_deg"] == pytest.approx(30.0)
    assert info_45["strut_angle_deg"] == pytest.approx(45.0)
    assert not np.allclose(sdf_30, sdf_45)


def test_smin_poly_smooth_union_blends_without_sharp_notch():
    a = np.linspace(-1.0, 1.0, 41, dtype=np.float32)
    b = np.zeros_like(a)
    blended = smin_poly(a, b, k=0.5)
    hard = np.minimum(a, b)
    # Smooth min is strictly <= hard min inside the blend band and equals hard min outside.
    assert np.all(blended <= hard + 1e-6)
    mid = np.argmin(np.abs(a))
    assert float(blended[mid]) == pytest.approx(-0.5 * 0.25, abs=1e-5)


def test_pipeline_support_mode_none_regression_and_clinical_checks():
    pts_path = ROOT / "data" / "upper_mod.pts"
    json_path = ROOT / "data" / "upper_mod_sleeve_params.json"
    stl_path = ROOT / "data" / "upper_mod.stl"
    blockout_npz = ROOT / "upper_mod_blockout.npz"
    if not (pts_path.is_file() and json_path.is_file() and stl_path.is_file()):
        pytest.skip("Clinical upper_mod data files not present.")

    with open(json_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    scan_mesh = pv.read(str(stl_path)).triangulate()
    engine = MacroBackboneSDFEngine(str(pts_path), voxel_size=0.45)
    npz_arg = str(blockout_npz) if blockout_npz.is_file() else None

    mesh_default, vol_default = engine.compute_backbone_sdf(
        cfg["implant_sites"],
        cfg["sleeve_standard_spec"],
        scan_mesh=scan_mesh,
        blockout_npz=npz_arg,
        return_volume=True,
    )
    mesh_none, vol_none = engine.compute_backbone_sdf(
        cfg["implant_sites"],
        cfg["sleeve_standard_spec"],
        scan_mesh=scan_mesh,
        blockout_npz=npz_arg,
        support_mode="none",
        return_volume=True,
    )
    np.testing.assert_array_equal(vol_default["guide_sdf"], vol_none["guide_sdf"])
    np.testing.assert_array_equal(mesh_default.points, mesh_none.points)
    assert vol_none["buccal_lingual_struts"] == "2+1"

    for mode in ("ribs", "struts"):
        mesh_sup, vol_sup = engine.compute_backbone_sdf(
            cfg["implant_sites"],
            cfg["sleeve_standard_spec"],
            scan_mesh=scan_mesh,
            blockout_npz=npz_arg,
            support_mode=mode,
            return_volume=True,
        )
        assert vol_sup["buccal_lingual_struts"] == "1+1"
        rep = evaluate_sleeve_supports(mesh_sup, vol_sup, scan_mesh=scan_mesh, drill_clearance_target_mm=2.0)
        assert rep["global_scan_intrusion"]["max_intrusion_mm"] == 0.0
        assert len(rep["sleeves"]) == len(cfg["implant_sites"])
        for s in rep["sleeves"]:
            assert s["drill_clearance_mm"] >= 2.0
            assert s["max_scan_intrusion_mm"] == 0.0
            assert s["connected_to_rest_pad"] is True
