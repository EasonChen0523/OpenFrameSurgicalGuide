"""倒凹填補：蘑菇倒凹要被填上，沒有倒凹的形狀在軸向範圍內幾乎不變，咬合平面要找回已知法線。"""

import sys
from pathlib import Path

import numpy as np
import pyvista as pv
import pytest
from skimage.measure import marching_cubes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ScanBlockoutHeightfield import (  # noqa: E402
    _bilinear,
    _ray_cast_first,
    apply_conservative_height,
    cast_heightfield,
    evaluate_union_sdf,
)
from ScanUndercutBlockout import (  # noqa: E402
    blockout_to_mesh,
    compute_blockout,
    estimate_insertion_direction,
    insertion_frame,
    load_segmentation_points,
    main,
    occupancy_to_sdf,
    propagate_occupancy,
    sample_sdf,
)


def _mesh_from_sdf(volume, origin, pitch):
    verts, faces, _, _ = marching_cubes(volume, level=0.0, spacing=(pitch, pitch, pitch))
    verts = verts + np.asarray(origin, dtype=np.float64)
    packed = np.column_stack(
        [np.full(len(faces), 3, dtype=np.int64), faces.astype(np.int64)]
    ).ravel()
    return pv.PolyData(verts, packed)


def make_mushroom(pitch=0.32):
    """寬帽在上、細柄在下。帽緣下方、柄以外的空間是沿 -z 的倒凹。"""
    stem_r = 1.15
    cap_r = 3.5
    cap_z = 6.0
    mins = np.array([-4.4, -4.4, -0.8])
    maxs = np.array([4.4, 4.4, 10.6])
    counts = np.ceil((maxs - mins) / pitch).astype(int) + 1
    axes = [mins[i] + np.arange(counts[i]) * pitch for i in range(3)]
    xx, yy, zz = np.meshgrid(*axes, indexing="ij")
    radial = np.sqrt(xx * xx + yy * yy) - stem_r
    axial = np.maximum(-zz, zz - 6.5)
    stem = np.maximum(radial, axial)
    cap = np.sqrt(xx * xx + yy * yy + (zz - cap_z) ** 2) - cap_r
    return _mesh_from_sdf(np.minimum(stem, cap), mins, pitch)


def _rotate_y(points, degrees):
    theta = np.deg2rad(degrees)
    cosine, sine = np.cos(theta), np.sin(theta)
    rotation = np.array(
        [[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]],
        dtype=np.float64,
    )
    return points @ rotation.T, rotation


def make_tilted_arch(direction, n_teeth=8, seed=0, include_gingiva=True):
    """牙尖貼在一張已知平面上，牙冠與牙齦沿著 direction 往組織側延伸。"""
    direction = np.asarray(direction, dtype=np.float64)
    direction = direction / np.linalg.norm(direction)
    axes = insertion_frame(direction)
    u_axis, v_axis, w_axis = axes[:, 0], axes[:, 1], axes[:, 2]
    rng = np.random.default_rng(seed)
    chunks = []
    labels = []
    for index, along in enumerate(np.linspace(-24.0, 24.0, n_teeth)):
        center = along * u_axis + (14.0 * np.cos(along / 16.0)) * v_axis
        body_n = 50
        lateral = rng.normal(size=(body_n, 2)) * np.array([2.2, 2.2])
        depth = np.abs(rng.normal(size=body_n)) * 1.6
        tip_lateral = rng.normal(size=(18, 2)) * 1.1
        tip_depth = rng.uniform(0.0, 0.12, size=18)
        cervical_lateral = rng.normal(size=(18, 2)) * 2.0
        cervical_depth = 3.2 + (index % 3) * 1.3 + np.abs(rng.normal(size=18)) * 0.3
        lateral = np.vstack([lateral, tip_lateral, cervical_lateral])
        depth = np.concatenate([depth, tip_depth, cervical_depth])
        crown = center + lateral[:, 0:1] * u_axis + lateral[:, 1:2] * v_axis + depth[:, None] * w_axis
        chunks.append(crown)
        labels.append(np.full(len(crown), float(index + 1)))
        if include_gingiva:
            gum_lateral = rng.normal(size=(24, 2)) * 2.4
            gum_depth = 7.5 + np.abs(rng.normal(size=24))
            gum = center + gum_lateral[:, 0:1] * u_axis + gum_lateral[:, 1:2] * v_axis + gum_depth[:, None] * w_axis
            chunks.append(gum)
            labels.append(np.full(len(gum), -1.0))
    return np.vstack(chunks), np.concatenate(labels)


def _angle_deg(a, b):
    cosine = float(np.clip(np.dot(a, b), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def test_propagate_fills_downstream_not_approach():
    occupied = np.zeros((1, 1, 5), dtype=bool)
    occupied[0, 0, 1] = True
    filled = propagate_occupancy(occupied)
    assert filled[0, 0].tolist() == [False, True, True, True, True]


def test_occupancy_sdf_is_negative_inside():
    occupied = np.zeros((7, 7, 7), dtype=bool)
    occupied[2:5, 2:5, 2:5] = True
    sdf = occupancy_to_sdf(occupied, (0.5, 0.5, 0.5))
    assert sdf[3, 3, 3] < 0
    assert sdf[0, 0, 0] > 0


def test_mushroom_undercut_is_filled_and_box_is_not():
    mushroom = make_mushroom()
    grid = compute_blockout(
        mushroom,
        voxel_size=0.45,
        padding=1.6,
        insertion=(0.0, 0.0, -1.0),
        blockout_gap=0.0,
    )
    under = np.array([2.4, 0.0, 1.5])
    outside = np.array([4.3, 0.0, 1.5])
    above = np.array([0.0, 0.0, 10.5])
    stem = np.array([0.0, 0.0, 3.0])
    assert sample_sdf(grid, stem, field="scan") < -0.4
    assert sample_sdf(grid, under, field="scan") > 0.4
    assert sample_sdf(grid, under, field="values") < -0.4
    assert sample_sdf(grid, outside, field="values") > 0.3
    assert sample_sdf(grid, above, field="values") > 0.3

    box = pv.Box(bounds=(-3.0, 3.0, -3.0, 3.0, 0.0, 8.0)).triangulate()
    boxed = compute_blockout(
        box,
        voxel_size=0.5,
        padding=1.5,
        insertion=(0.0, 0.0, -1.0),
        blockout_gap=0.0,
    )
    assert sample_sdf(boxed, np.array([0.0, 0.0, 4.0]), field="scan") < -1.0
    assert sample_sdf(boxed, np.array([0.0, 0.0, 4.0]), field="values") < -1.0
    assert sample_sdf(boxed, np.array([0.0, 4.0, 4.0]), field="values") > 0.4
    assert sample_sdf(boxed, np.array([0.0, 0.0, 9.2]), field="values") > 0.3

    added = (boxed.values <= 0.0) & (boxed.scan_values > 0.0)
    assert np.count_nonzero(added) > 0
    coords = np.argwhere(added).astype(np.float64) * boxed.spacing
    world = boxed.origin + coords @ boxed.axes.T
    assert world[:, 2].max() < 0.8
    assert np.all(np.abs(world[:, 0]) <= 3.0 + 1.25)
    assert np.all(np.abs(world[:, 1]) <= 3.0 + 1.25)

    surface = blockout_to_mesh(boxed)
    step = max(1, len(surface.points) // 40)
    samples = []
    for point in surface.points[::step]:
        try:
            samples.append(abs(sample_sdf(boxed, point)))
        except ValueError:
            continue
    assert len(samples) >= 8
    assert np.median(samples) < 1.0


def test_tilted_mushroom_still_fills_under_the_cap():
    mushroom = make_mushroom()
    rotated_points, rotation = _rotate_y(np.asarray(mushroom.points), 32.0)
    mushroom.points = rotated_points
    insertion = rotation @ np.array([0.0, 0.0, -1.0])
    grid = compute_blockout(
        mushroom,
        voxel_size=0.5,
        padding=1.8,
        insertion=insertion,
        blockout_gap=0.0,
    )
    under = rotation @ np.array([2.4, 0.0, 1.5])
    outside = rotation @ np.array([4.3, 0.0, 1.5])
    assert abs(insertion[0]) > 0.2
    assert sample_sdf(grid, under, field="scan") > 0.3
    assert sample_sdf(grid, under, field="values") < -0.3
    assert sample_sdf(grid, outside, field="values") > 0.2
    np.testing.assert_allclose(grid.axes.T @ grid.axes, np.eye(3), atol=1e-8)
    np.testing.assert_allclose(grid.insertion, grid.axes[:, 2], atol=1e-8)
    assert np.linalg.det(grid.axes) > 0.0


def test_blockout_gap_moves_surface_outward():
    box = pv.Box(bounds=(-2.0, 2.0, -2.0, 2.0, 0.0, 4.0)).triangulate()
    base = compute_blockout(box, voxel_size=0.6, padding=1.0, insertion=(0.0, 0.0, -1.0), blockout_gap=0.0)
    grown = compute_blockout(box, voxel_size=0.6, padding=1.0, insertion=(0.0, 0.0, -1.0), blockout_gap=0.35)
    diff = base.values.astype(np.float64) - grown.values.astype(np.float64)
    assert np.allclose(diff, 0.35, atol=1e-3)


def test_plane_fit_recovers_known_normal():
    for raw in ((0.25, -0.4, 0.88), (0.15, 0.22, -0.96)):
        expected = np.array(raw, dtype=np.float64)
        expected /= np.linalg.norm(expected)
        for gingiva in (True, False):
            points, labels = make_tilted_arch(expected, seed=3, include_gingiva=gingiva)
            estimated = estimate_insertion_direction(points, labels, source_name="tilted_arch.pts")
            assert _angle_deg(estimated, expected) < 4.0


def test_real_arches_seat_from_the_occlusal_side():
    upper_pts, upper_labels = load_segmentation_points(str(ROOT / "data" / "upper_mod.pts"))
    upper = estimate_insertion_direction(upper_pts, upper_labels, source_name="upper_mod.pts")
    assert upper[2] > 0.9

    lower_pts, lower_labels = load_segmentation_points(str(ROOT / "data" / "lower_mod.pts"))
    lower = estimate_insertion_direction(lower_pts, lower_labels, source_name="lower_mod.pts")
    assert lower[2] < -0.9


def test_missing_stl_exits_with_message(tmp_path, capsys):
    code = main(
        [
            "--stl",
            str(tmp_path / "missing.stl"),
            "--insertion",
            "0",
            "0",
            "-1",
            "--out-npz",
            str(tmp_path / "out.npz"),
        ]
    )
    assert code == 1
    err = capsys.readouterr().err
    assert "找不到" in err
    assert "missing.stl" in err


def test_auto_without_points_exits(tmp_path, capsys):
    sphere = pv.Sphere(radius=1.0)
    stl_path = tmp_path / "sphere.stl"
    sphere.save(stl_path)
    code = main(
        [
            "--stl",
            str(stl_path),
            "--insertion",
            "auto",
            "--pts",
            str(tmp_path / "missing.pts"),
            "--out-npz",
            str(tmp_path / "out.npz"),
        ]
    )
    assert code == 1
    err = capsys.readouterr().err
    assert "找不到" in err
    assert "missing.pts" in err


def test_zero_insertion_exits(tmp_path, capsys):
    sphere = pv.Sphere(radius=1.0)
    stl_path = tmp_path / "sphere.stl"
    sphere.save(stl_path)
    code = main(
        [
            "--stl",
            str(stl_path),
            "--insertion",
            "0",
            "0",
            "0",
            "--out-npz",
            str(tmp_path / "out.npz"),
        ]
    )
    assert code == 1
    err = capsys.readouterr().err
    assert "長度" in err


def test_heightfield_fills_mushroom_undercut_and_spares_the_box():
    mushroom = make_mushroom()
    height, u0, v0, spacing, axes = cast_heightfield(
        mushroom.triangulate(), (0.0, 0.0, -1.0), ray_spacing=0.35, padding=0.4
    )
    under = evaluate_union_sdf([2.4, 0.0, 1.5], mushroom, height, u0, v0, spacing, axes)
    outside = evaluate_union_sdf([4.6, 0.0, 1.5], mushroom, height, u0, v0, spacing, axes)
    above = evaluate_union_sdf([0.0, 0.0, 10.6], mushroom, height, u0, v0, spacing, axes)
    stem = evaluate_union_sdf([0.0, 0.0, 3.0], mushroom, height, u0, v0, spacing, axes)
    assert under[0] < -0.3
    assert outside[0] > 0.3
    assert above[0] > 0.3
    assert stem[0] < -0.3

    box = pv.Box(bounds=(-3.0, 3.0, -3.0, 3.0, 0.0, 8.0)).triangulate()
    height, u0, v0, spacing, axes = cast_heightfield(
        box, (0.0, 0.0, -1.0), ray_spacing=0.4, padding=0.4
    )
    above_box = evaluate_union_sdf([0.0, 0.0, 8.4], box, height, u0, v0, spacing, axes)
    inside = evaluate_union_sdf([0.0, 0.0, 4.0], box, height, u0, v0, spacing, axes)
    lateral = evaluate_union_sdf([0.0, 4.2, 4.0], box, height, u0, v0, spacing, axes)
    assert above_box[0] > 0.15
    assert inside[0] < -0.3
    assert lateral[0] > 0.3


def test_heightfield_cli_writes_mesh(tmp_path):
    sphere = pv.Sphere(radius=2.0, theta_resolution=24, phi_resolution=24)
    stl_path = tmp_path / "sphere.stl"
    sphere.save(stl_path)
    out_npz = tmp_path / "out.npz"
    out_stl = tmp_path / "out.stl"
    code = main(
        [
            "--stl",
            str(stl_path),
            "--insertion",
            "0",
            "0",
            "-1",
            "--method",
            "heightfield",
            "--ray-spacing",
            "0.4",
            "--band-voxel",
            "0.4",
            "--band",
            "0.8",
            "--smooth-iterations",
            "0",
            "--no-project-scan",
            "--out-npz",
            str(out_npz),
            "--out-stl",
            str(out_stl),
        ]
    )
    assert code == 0
    assert out_npz.is_file() and out_stl.is_file()
    stored = np.load(out_npz)
    assert stored["values"].ndim == 2
    assert stored["values_kind"].item() == "height"
    assert np.allclose(stored["insertion"], [0.0, 0.0, -1.0], atol=1e-6)


def test_conservative_filter_spreads_the_upstream_height():
    height = np.full((7, 7), 4.0)
    height[3, 3] = 0.0
    plain = apply_conservative_height(height, ray_spacing=1.0, radius_mm=0.0, draft_deg=0.0)
    filled = apply_conservative_height(height, ray_spacing=1.0, radius_mm=1.5, draft_deg=0.0)
    drafted = apply_conservative_height(height, ray_spacing=1.0, radius_mm=1.5, draft_deg=45.0)
    assert plain[3, 4] == 4.0
    assert filled[3, 4] == 0.0
    assert filled[3, 3] == 0.0
    assert drafted[3, 4] < filled[3, 4]
    assert drafted[3, 3] == 0.0


def test_gap_moves_the_seating_surface_outward():
    box = pv.Box(bounds=(-2.0, 2.0, -2.0, 2.0, 0.0, 6.0)).triangulate()
    height, u0, v0, spacing, axes = cast_heightfield(box, (0.0, 0.0, 1.0), ray_spacing=0.4, padding=0.3)
    before = evaluate_union_sdf([0.0, 0.0, -0.2], box, height, u0, v0, spacing, axes, gap=0.0)
    after = evaluate_union_sdf([0.0, 0.0, -0.2], box, height, u0, v0, spacing, axes, gap=0.5)
    # 就位方向 +z，入口在較小的 z。間隙把表面往入口推，z=-0.2 會從外側變成內側。
    assert before[0] > 0.05
    assert after[0] < -0.05


def test_plain_sampling_underfills_a_wall_between_rays():
    plate = pv.Box(bounds=(-2.0, 0.55, -2.0, 2.0, 0.0, 4.0)).triangulate()
    height, u0, v0, spacing, axes = cast_heightfield(plate, (0.0, 0.0, 1.0), ray_spacing=1.0, padding=0.0)
    conservative = apply_conservative_height(height, spacing, radius_mm=1.5, draft_deg=0.0)
    # 牆面在 x=0.55，射線間距 1 mm，落在兩條射線之間的欄位會被普通取樣漏掉。
    xs = np.arange(-1.5, 1.4, 0.1)
    origins = np.column_stack([xs, np.zeros_like(xs), np.full_like(xs, -1.0)])
    hits, ids = _ray_cast_first(plate, origins, np.array([0.0, 0.0, 1.0]))
    true_z = np.full(len(xs), np.nan)
    if len(ids):
        true_z[ids] = hits[:, 2]
    local_u = origins @ axes[:, 0]
    local_v = origins @ axes[:, 1]
    plain_h = _bilinear(height, u0, v0, spacing, local_u, local_v)
    cons_h = _bilinear(conservative, u0, v0, spacing, local_u, local_v)
    # 框架的 w 就是 +z。少填 = 填補高度比真正的第一交點更下游。
    hit = np.isfinite(true_z)
    plain_violation = np.where(hit & np.isfinite(plain_h), plain_h - true_z, np.where(hit, 1.0, 0.0))
    cons_violation = np.where(hit & np.isfinite(cons_h), cons_h - true_z, np.where(hit, 1.0, 0.0))
    assert np.max(plain_violation) > 0.2
    assert np.max(cons_violation) <= 1e-6
    assert np.count_nonzero(cons_violation > 1e-6) == 0
