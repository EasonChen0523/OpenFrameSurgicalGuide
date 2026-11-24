"""Verify guide wall thickness and scan intrusion, and save before/after cross-sections.

Usage:
    python CheckGuideCrossSection.py \
        --pts data/upper_mod.pts \
        --json data/upper_mod_sleeve_params.json \
        --stl data/upper_mod.stl \
        --out-dir docs/cross_sections
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from scipy import ndimage

from OpenFrameGuide_CompleteEngine import (
    DEFAULT_CLEARANCE_GAP,
    DEFAULT_WALL_THICKNESS,
    MacroBackboneSDFEngine,
    log,
    require_input_file,
)
from ScanBlockoutHeightfield import _implicit_distances, _mesh_sign


def _sample_volume(vol: np.ndarray, points: np.ndarray, origin: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    idx = ((np.asarray(points, dtype=np.float64) - origin) / spacing).T
    return ndimage.map_coordinates(vol, idx, order=1, mode="nearest")


def measure_arch_wall_thickness(
    guide_sdf: np.ndarray,
    blockout_sdf: np.ndarray,
    origin: np.ndarray,
    spacing: np.ndarray,
    spline_points: np.ndarray,
    n_samples: int = 80,
    s_min: float = -1.5,
    s_max: float = 5.0,
    s_steps: int = 326,
) -> dict:
    """Probe outward normals along an arch spline and measure local guide wall thickness.

    At each sample point along ``spline_points``, we walk along the unit outward
    gradient of ``blockout_sdf`` and measure the contiguous negative interval
    where ``guide_sdf <= 0``.
    """
    gx, gy, gz = np.gradient(blockout_sdf, spacing[0], spacing[1], spacing[2])
    pts = np.asarray(spline_points, dtype=np.float64)
    n_samples = min(int(n_samples), len(pts))
    indices = np.linspace(0, len(pts) - 1, n_samples, dtype=int)
    s_grid = np.linspace(s_min, s_max, s_steps)

    thicknesses = []
    inner_offsets = []
    outer_offsets = []
    blockout_intrusions = []

    for idx_pt in indices:
        p = pts[idx_pt]
        c_idx = ((p - origin) / spacing).reshape(3, 1)
        g = np.array(
            [
                ndimage.map_coordinates(gx, c_idx, order=1, mode="nearest")[0],
                ndimage.map_coordinates(gy, c_idx, order=1, mode="nearest")[0],
                ndimage.map_coordinates(gz, c_idx, order=1, mode="nearest")[0],
            ],
            dtype=np.float64,
        )
        gn = float(np.linalg.norm(g))
        if gn < 1e-6:
            continue
        g /= gn
        val0 = float(ndimage.map_coordinates(blockout_sdf, c_idx, order=1, mode="nearest")[0])
        p_surface = p - val0 * g

        ray_pts = p_surface[None, :] + s_grid[:, None] * g[None, :]
        g_vals = _sample_volume(guide_sdf, ray_pts, origin, spacing)
        b_vals = _sample_volume(blockout_sdf, ray_pts, origin, spacing)

        inside = g_vals <= 0.0
        if not np.any(inside):
            thicknesses.append(0.0)
            inner_offsets.append(float("nan"))
            outer_offsets.append(float("nan"))
            blockout_intrusions.append(0.0)
            continue

        # Select the contiguous negative run closest to the spline center.
        inside_idx = np.where(inside)[0]
        splits = np.where(np.diff(inside_idx) > 1)[0] + 1
        runs = np.split(inside_idx, splits)
        best_run = max(runs, key=len)
        i0, i1 = int(best_run[0]), int(best_run[-1])

        s_in = float(s_grid[i0])
        s_out = float(s_grid[i1])
        if i0 > 0 and g_vals[i0 - 1] > 0.0 and g_vals[i0] < 0.0:
            t0 = g_vals[i0 - 1] / (g_vals[i0 - 1] - g_vals[i0])
            s_in = float(s_grid[i0 - 1] + t0 * (s_grid[i0] - s_grid[i0 - 1]))
        if i1 < len(s_grid) - 1 and g_vals[i1] < 0.0 and g_vals[i1 + 1] > 0.0:
            t1 = -g_vals[i1] / (g_vals[i1 + 1] - g_vals[i1])
            s_out = float(s_grid[i1] + t1 * (s_grid[i1 + 1] - s_grid[i1]))

        thicknesses.append(max(0.0, s_out - s_in))
        inner_offsets.append(s_in)
        outer_offsets.append(s_out)
        min_b = float(np.min(b_vals[best_run]))
        blockout_intrusions.append(max(0.0, -min_b))

    arr = np.asarray(thicknesses, dtype=np.float64)
    intr = np.asarray(blockout_intrusions, dtype=np.float64)
    return {
        "samples": arr,
        "min_thickness_mm": float(np.min(arr)) if len(arr) else 0.0,
        "p5_thickness_mm": float(np.percentile(arr, 5)) if len(arr) else 0.0,
        "median_thickness_mm": float(np.median(arr)) if len(arr) else 0.0,
        "max_thickness_mm": float(np.max(arr)) if len(arr) else 0.0,
        "inner_offsets_mm": np.asarray(inner_offsets, dtype=np.float64),
        "outer_offsets_mm": np.asarray(outer_offsets, dtype=np.float64),
        "max_blockout_intrusion_mm": float(np.max(intr)) if len(intr) else 0.0,
    }


def measure_scan_intrusion(guide_mesh: pv.PolyData, scan_mesh: pv.PolyData) -> dict:
    """Compute exact intrusion of guide mesh vertices into the intraoral scan mesh."""
    surface = scan_mesh.triangulate()
    sign = _mesh_sign(surface)
    pts = np.asarray(guide_mesh.points, dtype=np.float64)
    if len(pts) == 0:
        return {"min_scan_sdf_mm": float("nan"), "max_intrusion_mm": 0.0, "intruding_vertices": 0}
    scan_sdf = _implicit_distances(surface, pts, sign)
    min_sdf = float(np.min(scan_sdf))
    return {
        "min_scan_sdf_mm": min_sdf,
        "max_intrusion_mm": float(max(0.0, -min_sdf)),
        "intruding_vertices": int(np.count_nonzero(scan_sdf < 0.0)),
    }


def _slice_frame(
    spline_points: np.ndarray,
    idx: int,
    blockout_sdf: np.ndarray,
    grad_xyz,
    origin: np.ndarray,
    spacing: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (surface_origin, outward_normal, binormal) for a perpendicular cross-section."""
    pts = np.asarray(spline_points, dtype=np.float64)
    i_prev = max(0, idx - 5)
    i_next = min(len(pts) - 1, idx + 5)
    tangent = pts[i_next] - pts[i_prev]
    t_norm = float(np.linalg.norm(tangent))
    tangent = tangent / t_norm if t_norm > 1e-6 else np.array([1.0, 0.0, 0.0])

    p = pts[idx]
    c_idx = ((p - origin) / spacing).reshape(3, 1)
    gx, gy, gz = grad_xyz
    normal = np.array(
        [
            ndimage.map_coordinates(gx, c_idx, order=1, mode="nearest")[0],
            ndimage.map_coordinates(gy, c_idx, order=1, mode="nearest")[0],
            ndimage.map_coordinates(gz, c_idx, order=1, mode="nearest")[0],
        ],
        dtype=np.float64,
    )
    normal = normal - np.dot(normal, tangent) * tangent
    n_norm = float(np.linalg.norm(normal))
    normal = normal / n_norm if n_norm > 1e-6 else np.array([0.0, 1.0, 0.0])
    binormal = np.cross(tangent, normal)
    binormal /= float(np.linalg.norm(binormal)) + 1e-12

    val0 = float(ndimage.map_coordinates(blockout_sdf, c_idx, order=1, mode="nearest")[0])
    p_surface = p - val0 * normal
    return p_surface, normal, binormal


def save_before_after_cross_sections(
    before_raw_sdf: np.ndarray,
    before_sub_sdf: np.ndarray,
    after_sdf: np.ndarray,
    blockout_sdf: np.ndarray,
    before_origin: np.ndarray,
    before_spacing: np.ndarray,
    after_origin: np.ndarray,
    after_spacing: np.ndarray,
    buccal_spline: np.ndarray,
    lingual_spline: np.ndarray,
    gap: float,
    wall_thickness: float,
    out_dir: str,
) -> list[str]:
    """Render side-by-side before/after cross-section PNGs at sample positions along the arch."""
    os.makedirs(out_dir, exist_ok=True)
    grad_xyz = np.gradient(blockout_sdf, after_spacing[0], after_spacing[1], after_spacing[2])

    sample_specs = [
        ("section_01_buccal_posterior.png", "Buccal Posterior (20%)", buccal_spline, 0.20),
        ("section_02_buccal_anterior.png", "Buccal Anterior (50%)", buccal_spline, 0.50),
        ("section_03_lingual_anterior.png", "Lingual Anterior (50%)", lingual_spline, 0.50),
        ("section_04_lingual_posterior.png", "Lingual Posterior (80%)", lingual_spline, 0.80),
    ]

    u_vals = np.linspace(-3.5, 5.5, 220)  # outward normal axis (mm)
    v_vals = np.linspace(-5.0, 5.0, 220)  # tangential/occlusal-gingival axis (mm)
    uu, vv = np.meshgrid(u_vals, v_vals, indexing="xy")

    saved_paths = []
    for filename, title, spline_pts, frac in sample_specs:
        idx = int(round(frac * (len(spline_pts) - 1)))
        p0, n_vec, b_vec = _slice_frame(
            spline_pts, idx, blockout_sdf, grad_xyz, after_origin, after_spacing
        )
        world = p0[None, :] + uu.ravel()[:, None] * n_vec[None, :] + vv.ravel()[:, None] * b_vec[None, :]

        b_slice = _sample_volume(blockout_sdf, world, after_origin, after_spacing).reshape(uu.shape)
        before_raw_slice = _sample_volume(before_raw_sdf, world, before_origin, before_spacing).reshape(uu.shape)
        before_sub_slice = _sample_volume(before_sub_sdf, world, after_origin, after_spacing).reshape(uu.shape)
        after_slice = _sample_volume(after_sdf, world, after_origin, after_spacing).reshape(uu.shape)

        # Local center-ray thickness at v = 0
        mid_row = len(v_vals) // 2
        before_inside = u_vals[before_sub_slice[mid_row] <= 0.0]
        before_thick = float(before_inside[-1] - before_inside[0]) if len(before_inside) >= 2 else 0.0
        before_raw_inside = b_slice[before_raw_slice <= 0.0]
        before_intr = float(max(0.0, -np.min(before_raw_inside))) if len(before_raw_inside) else 0.0

        after_inside = u_vals[after_slice[mid_row] <= 0.0]
        after_thick = float(after_inside[-1] - after_inside[0]) if len(after_inside) >= 2 else 0.0
        after_b_vals = b_slice[after_slice <= 0.0]
        after_intr = float(max(0.0, -np.min(after_b_vals))) if len(after_b_vals) else 0.0

        fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), dpi=150, sharex=True, sharey=True)
        fig.suptitle(f"Guide Cross-Section Comparison — {title}", fontsize=13, fontweight="bold")

        panels = [
            (
                axes[0],
                f"Before: Spline Tube − Block-out\nwall={before_thick:.2f} mm, raw intrusion={before_intr:.2f} mm",
                before_sub_slice,
                before_raw_slice,
                "#d9534f",
            ),
            (
                axes[1],
                f"After: Shell Band smax (D-Profile)\nwall={after_thick:.2f} mm, intrusion={after_intr:.2f} mm",
                after_slice,
                None,
                "#1f77b4",
            ),
        ]

        for ax, subtitle, guide_slice, raw_slice, fill_color in panels:
            # Block-out scan interior
            ax.contourf(uu, vv, b_slice, levels=[-1e3, 0.0], colors=["#d9dfe6"], alpha=0.95)
            ax.contour(uu, vv, b_slice, levels=[0.0], colors=["#334155"], linewidths=1.8)
            # Shell band reference isolines: inner c and outer c + t_wall
            ax.contour(
                uu,
                vv,
                b_slice,
                levels=[gap, gap + wall_thickness],
                colors=["#0f766e", "#64748b"],
                linestyles=["--", ":"],
                linewidths=[1.2, 1.2],
            )
            # Guide cross-section
            if np.any(guide_slice <= 0.0):
                ax.contourf(uu, vv, guide_slice, levels=[-1e3, 0.0], colors=[fill_color], alpha=0.65)
                ax.contour(uu, vv, guide_slice, levels=[0.0], colors=[fill_color], linewidths=2.0)
            if raw_slice is not None and np.any(raw_slice <= 0.0):
                ax.contour(
                    uu,
                    vv,
                    raw_slice,
                    levels=[0.0],
                    colors=["#991b1b"],
                    linestyles="--",
                    linewidths=1.4,
                )

            ax.set_title(subtitle, fontsize=10.5)
            ax.set_xlabel("Outward Normal from Block-out Surface (mm)")
            ax.set_aspect("equal")
            ax.grid(True, linestyle=":", alpha=0.45)

        axes[0].set_ylabel("Tooth Height Axis (mm)")
        legend_handles = [
            plt.Line2D([0], [0], color="#334155", lw=1.8, label="Block-out surface (d=0)"),
            plt.Line2D([0], [0], color="#0f766e", lw=1.2, ls="--", label=f"Inner gap c={gap:.2f} mm"),
            plt.Line2D([0], [0], color="#64748b", lw=1.2, ls=":", label=f"Outer shell c+t={gap+wall_thickness:.2f} mm"),
            plt.Line2D([0], [0], color="#991b1b", lw=1.4, ls="--", label="Before: raw tube (intruding)"),
            plt.Line2D([0], [0], color="#d9534f", lw=6, alpha=0.65, label="Before: subtracted crescent"),
            plt.Line2D([0], [0], color="#1f77b4", lw=6, alpha=0.65, label="After: D-profile shell band"),
        ]
        fig.legend(handles=legend_handles, loc="lower center", ncol=3, fontsize=8.5, frameon=True)
        fig.tight_layout(rect=[0.0, 0.11, 1.0, 0.94])

        out_path = os.path.join(out_dir, filename)
        fig.savefig(out_path)
        plt.close(fig)
        saved_paths.append(out_path)
        log(f"已寫入剖面比較圖: {out_path}")

    return saved_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="檢查導板沿牙弓之最小壁厚（目標 >= 2.5 mm）與最大口掃穿透（目標 0），並輸出前後剖面比較圖。"
    )
    parser.add_argument("--pts", default="data/upper_mod.pts", help="分牙點雲路徑")
    parser.add_argument("--json", default="data/upper_mod_sleeve_params.json", help="套筒參數 JSON")
    parser.add_argument("--stl", default="data/upper_mod.stl", help="口掃 STL 網格")
    parser.add_argument("--blockout-npz", default=None, help="倒凹填補 .npz（省略時自動由口掃計算）")
    parser.add_argument("--voxel-size", type=float, default=0.3, help="體素間距（毫米），預設 0.3")
    parser.add_argument("--gap", type=float, default=DEFAULT_CLEARANCE_GAP, help="內表面間隙 c（毫米），預設 0.12")
    parser.add_argument("--wall-thickness", type=float, default=DEFAULT_WALL_THICKNESS, help="殼層壁厚 t_wall（毫米），預設 3.0")
    parser.add_argument("--min-wall-target", type=float, default=2.5, help="最小壁厚門檻（毫米），預設 2.5")
    parser.add_argument("--samples", type=int, default=80, help="每側牙弓沿線取樣點數，預設 80")
    parser.add_argument("--out-dir", default="docs/cross_sections", help="前後剖面比較圖輸出資料夾")
    parser.add_argument("--no-images", action="store_true", help="不輸出剖面圖，僅回報指標")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    require_input_file(args.pts, "點雲檔 (--pts)", "請提供存在的分牙點雲檔。")
    require_input_file(args.json, "套筒參數檔 (--json)", "請提供存在的套筒參數 JSON。")
    require_input_file(args.stl, "口掃網格 (--stl)", "請提供存在的口掃 STL。")
    if args.blockout_npz is not None:
        require_input_file(args.blockout_npz, "倒凹填補檔 (--blockout-npz)", "請提供存在的 .npz。")

    with open(args.json, "r", encoding="utf-8") as f:
        config = json.load(f)
    global_spec = config["sleeve_standard_spec"]
    sites = config["implant_sites"]

    scan_mesh = pv.read(args.stl).triangulate()
    engine = MacroBackboneSDFEngine(args.pts, voxel_size=args.voxel_size)

    log("計算修復後導板（等厚殼層帶 + smax D 形剖面）...")
    after_mesh, after_vol = engine.compute_backbone_sdf(
        sites,
        global_spec,
        scan_mesh=scan_mesh,
        blockout_npz=args.blockout_npz,
        gap=args.gap,
        wall_thickness=args.wall_thickness,
        return_volume=True,
    )

    buccal_stats = measure_arch_wall_thickness(
        after_vol["guide_sdf"],
        after_vol["blockout_sdf"],
        after_vol["origin"],
        after_vol["spacing"],
        after_vol["buccal_spline"],
        n_samples=args.samples,
    )
    lingual_stats = measure_arch_wall_thickness(
        after_vol["guide_sdf"],
        after_vol["blockout_sdf"],
        after_vol["origin"],
        after_vol["spacing"],
        after_vol["lingual_spline"],
        n_samples=args.samples,
    )
    intrusion_stats = measure_scan_intrusion(after_mesh, scan_mesh)

    min_wall = min(buccal_stats["min_thickness_mm"], lingual_stats["min_thickness_mm"])
    max_intrusion = intrusion_stats["max_intrusion_mm"]

    if not args.no_images:
        log("計算修復前導板（舊版圓管骨架 + 倒凹差集）以輸出前後剖面圖...")
        _, before_vol = engine.compute_backbone_sdf(
            sites,
            global_spec,
            scan_mesh=None,
            blockout_npz=None,
            return_volume=True,
        )
        # Resample legacy tube SDF onto the after-grid so boolean subtraction aligns with blockout_sdf
        nx, ny, nz = after_vol["blockout_sdf"].shape
        ax = after_vol["origin"][0] + np.arange(nx) * after_vol["spacing"][0]
        ay = after_vol["origin"][1] + np.arange(ny) * after_vol["spacing"][1]
        az = after_vol["origin"][2] + np.arange(nz) * after_vol["spacing"][2]
        xv, yv, zv = np.meshgrid(ax, ay, az, indexing="ij")
        after_pts = np.column_stack([xv.ravel(), yv.ravel(), zv.ravel()])
        before_on_after = _sample_volume(
            before_vol["guide_sdf"], after_pts, before_vol["origin"], before_vol["spacing"]
        ).reshape((nx, ny, nz))
        before_sub_sdf = np.maximum(before_on_after, np.float32(args.gap) - after_vol["blockout_sdf"])

        save_before_after_cross_sections(
            before_raw_sdf=before_vol["guide_sdf"],
            before_sub_sdf=before_sub_sdf,
            after_sdf=after_vol["guide_sdf"],
            blockout_sdf=after_vol["blockout_sdf"],
            before_origin=before_vol["origin"],
            before_spacing=before_vol["spacing"],
            after_origin=after_vol["origin"],
            after_spacing=after_vol["spacing"],
            buccal_spline=after_vol["buccal_spline"],
            lingual_spline=after_vol["lingual_spline"],
            gap=args.gap,
            wall_thickness=args.wall_thickness,
            out_dir=args.out_dir,
        )

    wall_ok = min_wall >= args.min_wall_target
    intrusion_ok = max_intrusion <= 0.0

    print("\n=== Guide Cross-Section Check Report ===")
    print(f"Shell band parameters : c = {args.gap:.2f} mm, t_wall = {args.wall_thickness:.2f} mm")
    print(
        f"Buccal wall thickness : min = {buccal_stats['min_thickness_mm']:.3f} mm, "
        f"p5 = {buccal_stats['p5_thickness_mm']:.3f} mm, "
        f"median = {buccal_stats['median_thickness_mm']:.3f} mm"
    )
    print(
        f"Lingual wall thickness: min = {lingual_stats['min_thickness_mm']:.3f} mm, "
        f"p5 = {lingual_stats['p5_thickness_mm']:.3f} mm, "
        f"median = {lingual_stats['median_thickness_mm']:.3f} mm"
    )
    print(
        f"Min arch wall thickness: {min_wall:.3f} mm "
        f"(target >= {args.min_wall_target:.2f} mm) -> {'PASS' if wall_ok else 'FAIL'}"
    )
    print(
        f"Max intrusion into scan: {max_intrusion:.4f} mm "
        f"(min scan SDF = {intrusion_stats['min_scan_sdf_mm']:.4f} mm, "
        f"intruding verts = {intrusion_stats['intruding_vertices']}, target = 0) "
        f"-> {'PASS' if intrusion_ok else 'FAIL'}"
    )

    return 0 if (wall_ok and intrusion_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
