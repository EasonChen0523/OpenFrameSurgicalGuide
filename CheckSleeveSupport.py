"""Verify sleeve axial support geometry, drill-path clearance, scan intrusion, and rest-pad connectivity.

Also generates before/after side views through each sleeve and occlusal 3D views
for documentation.

Usage:
    python CheckSleeveSupport.py \
        --pts data/upper_mod.pts \
        --json data/upper_mod_sleeve_params.json \
        --stl data/upper_mod.stl \
        --blockout-npz upper_mod_blockout.npz \
        --support-mode ribs \
        --out-dir docs/sleeve_support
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

from CheckGuideCrossSection import _sample_volume, measure_scan_intrusion
from OpenFrameGuide_CompleteEngine import (
    DEFAULT_CLEARANCE_GAP,
    DEFAULT_WALL_THICKNESS,
    MacroBackboneSDFEngine,
    log,
    require_input_file,
)
from ScanBlockoutHeightfield import _implicit_distances, _mesh_sign
from SleeveAxialSupport import (
    DEFAULT_BLEND_RADIUS,
    DEFAULT_DRILL_CLEARANCE_MM,
    DEFAULT_STRUT_ANGLE_DEG,
    VALID_SUPPORT_MODES,
)


def _measure_ray_thickness(
    guide_sdf: np.ndarray,
    origin: np.ndarray,
    spacing: np.ndarray,
    center_pt: np.ndarray,
    direction: np.ndarray,
    half_range: float = 4.0,
    steps: int = 161,
) -> float:
    """Measure contiguous guide thickness (guide_sdf <= 0) along a line through center_pt."""
    d = np.asarray(direction, dtype=np.float64)
    d = d / (float(np.linalg.norm(d)) + 1e-12)
    s_grid = np.linspace(-half_range, half_range, steps)
    ray_pts = np.asarray(center_pt, dtype=np.float64)[None, :] + s_grid[:, None] * d[None, :]
    vals = _sample_volume(guide_sdf, ray_pts, origin, spacing)

    inside = vals <= 0.0
    if not np.any(inside):
        return 0.0

    # Pick the contiguous negative interval containing or closest to s = 0.
    inside_idx = np.where(inside)[0]
    splits = np.where(np.diff(inside_idx) > 1)[0] + 1
    runs = np.split(inside_idx, splits)
    mid_idx = steps // 2
    best_run = min(runs, key=lambda r: min(abs(int(r[0]) - mid_idx), abs(int(r[-1]) - mid_idx)))

    i0, i1 = int(best_run[0]), int(best_run[-1])
    s0, s1 = float(s_grid[i0]), float(s_grid[i1])
    if i0 > 0 and vals[i0 - 1] > 0.0 and vals[i0] < 0.0:
        t0 = vals[i0 - 1] / (vals[i0 - 1] - vals[i0])
        s0 = float(s_grid[i0 - 1] + t0 * (s_grid[i0] - s_grid[i0 - 1]))
    if i1 < steps - 1 and vals[i1] < 0.0 and vals[i1 + 1] > 0.0:
        t1 = -vals[i1] / (vals[i1 + 1] - vals[i1])
        s1 = float(s_grid[i1] + t1 * (s_grid[i1 + 1] - s_grid[i1]))
    return max(0.0, s1 - s0)


def measure_member_min_thickness(
    guide_sdf: np.ndarray,
    origin: np.ndarray,
    spacing: np.ndarray,
    sleeve_record: dict,
    member: dict,
    n_stations: int = 9,
) -> float:
    """Measure minimum cross-sectional thickness along a rib or strut member."""
    sc = np.asarray(sleeve_record["sleeve_center"], dtype=np.float64)
    vec = np.asarray(sleeve_record["axis"], dtype=np.float64)
    u_dir = np.asarray(member["u_dir"], dtype=np.float64)
    w_dir = np.asarray(member["w_dir"], dtype=np.float64)

    thicknesses = []
    if member["kind"] == "strut" and "polyline" in member:
        poly = np.asarray(member["polyline"], dtype=np.float64)
        # Exclude immediate sleeve/pad junction endpoints.
        station_indices = np.linspace(2, max(2, len(poly) - 3), min(n_stations, max(1, len(poly) - 4)), dtype=int)
        for idx in station_indices:
            p = poly[idx]
            t_w = _measure_ray_thickness(guide_sdf, origin, spacing, p, w_dir)
            tang = poly[min(len(poly) - 1, idx + 1)] - poly[max(0, idx - 1)]
            tang /= float(np.linalg.norm(tang)) + 1e-12
            inplane_n = np.cross(w_dir, tang)
            inplane_n /= float(np.linalg.norm(inplane_n)) + 1e-12
            t_n = _measure_ray_thickness(guide_sdf, origin, spacing, p, inplane_n)
            t_local = min(t_w, t_n)
            if t_local > 0.0:
                thicknesses.append(t_local)
    else:
        if "centerline" in member:
            cline = np.asarray(member["centerline"], dtype=np.float64)
            station_indices = np.linspace(
                3, max(3, len(cline) - 4), min(n_stations, max(1, len(cline) - 6)), dtype=int
            )
            for idx in station_indices:
                t_w = _measure_ray_thickness(guide_sdf, origin, spacing, cline[idx], w_dir)
                if t_w > 0.0:
                    thicknesses.append(t_w)
        else:
            u0 = float(member["u_start"]) + 0.6
            u1 = float(member["u_end"]) - 0.6
            if u1 <= u0:
                u0 = u1 = 0.5 * (float(member["u_start"]) + float(member["u_end"]))
            us = np.linspace(u0, u1, n_stations)
            pad_c = np.asarray(member["pad_center"], dtype=np.float64)
            h_end = float(np.dot(pad_c - sc, vec))
            span = max(float(member["u_end"]) - float(member["u_start"]), 1e-4)
            for u in us:
                s = np.clip((u - float(member["u_start"])) / span, 0.0, 1.0)
                h_mid = s * h_end
                p = sc + u * u_dir + h_mid * vec
                t_w = _measure_ray_thickness(guide_sdf, origin, spacing, p, w_dir)
                if t_w > 0.0:
                    thicknesses.append(t_w)

    return float(min(thicknesses)) if thicknesses else 0.0


def measure_sleeve_drill_clearance(
    guide_mesh: pv.PolyData,
    sleeve_center: np.ndarray,
    sleeve_axis: np.ndarray,
    sleeve_height: float,
    cylinder_radius_mm: float = DEFAULT_DRILL_CLEARANCE_MM,
    max_probe_mm: float = 10.0,
) -> dict:
    """Measure axial clearance below a sleeve opening within a cylinder of radius ``cylinder_radius_mm``.

    Inspects all guide mesh vertices strictly below the sleeve opening
    (``h < -sleeve_height/2 - 0.05``) inside ``r < cylinder_radius_mm - 0.05``.
    If no vertices intrude, axial clearance is reported as ``max_probe_mm``
    (>= 2.0 mm target).
    """
    pts = np.asarray(guide_mesh.points, dtype=np.float64)
    sc = np.asarray(sleeve_center, dtype=np.float64)
    vec = np.asarray(sleeve_axis, dtype=np.float64)
    vec = vec / (float(np.linalg.norm(vec)) + 1e-12)
    half_h = 0.5 * float(sleeve_height)

    if len(pts) == 0:
        return {"drill_clearance_mm": float(max_probe_mm), "obstructing_vertices": 0}

    local = pts - sc
    h = local @ vec
    radial = local - np.outer(h, vec)
    r = np.linalg.norm(radial, axis=1)

    # Vertices strictly inside the sub-sleeve drill clearance cylinder.
    below_depth = -half_h - h  # > 0 means below the sleeve opening along -vec
    in_cyl = (below_depth > 0.05) & (below_depth <= max_probe_mm) & (r < float(cylinder_radius_mm) - 0.05)
    n_obs = int(np.count_nonzero(in_cyl))
    if n_obs == 0:
        return {"drill_clearance_mm": float(max_probe_mm), "obstructing_vertices": 0}

    min_drop = float(np.min(below_depth[in_cyl]))
    return {"drill_clearance_mm": min_drop, "obstructing_vertices": n_obs}


def check_rest_pad_connectivity(
    guide_sdf: np.ndarray,
    origin: np.ndarray,
    spacing: np.ndarray,
    sleeve_record: dict,
) -> dict:
    """Verify via 3D connected components that a sleeve is connected to its occlusal rest pads."""
    solid = guide_sdf <= 0.0
    labeled, _ = ndimage.label(solid)
    orig = np.asarray(origin, dtype=np.float64)
    step = np.asarray(spacing, dtype=np.float64)
    shape = np.asarray(guide_sdf.shape)

    sc = np.asarray(sleeve_record["sleeve_center"], dtype=np.float64)
    vec = np.asarray(sleeve_record["axis"], dtype=np.float64)
    r_mid = 0.5 * (float(sleeve_record["outer_radius"]) + float(sleeve_record["inner_radius"]))

    # Find sleeve component ID from voxels on the sleeve wall ring.
    ref = np.array([1.0, 0.0, 0.0]) if abs(vec[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(vec, ref)
    e1 /= float(np.linalg.norm(e1)) + 1e-12
    e2 = np.cross(vec, e1)

    sleeve_labels = set()
    for ang in np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False):
        p = sc + r_mid * (np.cos(ang) * e1 + np.sin(ang) * e2)
        ijk = np.clip(np.round((p - orig) / step).astype(int), 0, shape - 1)
        cid = int(labeled[ijk[0], ijk[1], ijk[2]])
        if cid > 0:
            sleeve_labels.add(cid)

    connected_pad_labels = []
    for anc in sleeve_record["anchors"]:
        pc = np.asarray(anc["pad_center"], dtype=np.float64)
        ijk = np.round((pc - orig) / step).astype(int)
        rad = np.maximum(1, np.ceil(1.5 / step).astype(int))
        lo = np.clip(ijk - rad, 0, shape - 1)
        hi = np.clip(ijk + rad + 1, lo + 1, shape)
        sub_labels = set(np.unique(labeled[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]).tolist())
        sub_labels.discard(0)
        if sleeve_labels & sub_labels:
            connected_pad_labels.append(anc["label"])

    return {
        "connected": len(connected_pad_labels) > 0,
        "connected_pads": connected_pad_labels,
        "total_pads": len(sleeve_record["anchors"]),
    }


def evaluate_sleeve_supports(
    guide_mesh: pv.PolyData,
    vol: dict,
    scan_mesh: pv.PolyData | None = None,
    drill_clearance_target_mm: float = DEFAULT_DRILL_CLEARANCE_MM,
) -> dict:
    """Compute per-sleeve support thickness, drill clearance, scan intrusion, and connectivity."""
    guide_sdf = vol["guide_sdf"]
    origin = vol["origin"]
    spacing = vol["spacing"]
    support_info = vol.get("support_info") or {"support_mode": "none", "sleeves": []}

    global_intrusion = (
        measure_scan_intrusion(guide_mesh, scan_mesh)
        if scan_mesh is not None
        else {"min_scan_sdf_mm": float("nan"), "max_intrusion_mm": 0.0, "intruding_vertices": 0}
    )

    scan_surface = scan_mesh.triangulate() if scan_mesh is not None else None
    scan_sign = _mesh_sign(scan_surface) if scan_surface is not None else 1.0
    mesh_pts = np.asarray(guide_mesh.points, dtype=np.float64)

    per_sleeve = []
    for rec in support_info.get("sleeves", []):
        member_thicknesses = [
            measure_member_min_thickness(guide_sdf, origin, spacing, rec, m)
            for m in rec.get("members", [])
        ]
        min_thick = float(min(member_thicknesses)) if member_thicknesses else 0.0

        clearance = measure_sleeve_drill_clearance(
            guide_mesh,
            rec["sleeve_center"],
            rec["axis"],
            rec["height"],
            cylinder_radius_mm=drill_clearance_target_mm,
        )
        conn = check_rest_pad_connectivity(guide_sdf, origin, spacing, rec)

        local_max_intr = 0.0
        if scan_surface is not None and len(mesh_pts) > 0:
            d_to_sc = np.linalg.norm(mesh_pts - np.asarray(rec["sleeve_center"], dtype=np.float64), axis=1)
            local_pts = mesh_pts[d_to_sc <= 16.0]
            if len(local_pts) > 0:
                s_vals = _implicit_distances(scan_surface, local_pts, scan_sign)
                local_max_intr = float(max(0.0, -float(np.min(s_vals))))

        per_sleeve.append(
            {
                "site_id": rec["site_id"],
                "site_index": rec["site_index"],
                "min_support_thickness_mm": min_thick,
                "drill_clearance_mm": clearance["drill_clearance_mm"],
                "obstructing_vertices": clearance["obstructing_vertices"],
                "max_scan_intrusion_mm": local_max_intr,
                "connected_to_rest_pad": conn["connected"],
                "connected_pads": conn["connected_pads"],
                "total_pads": conn["total_pads"],
            }
        )

    return {
        "support_mode": support_info.get("support_mode", "none"),
        "global_scan_intrusion": global_intrusion,
        "sleeves": per_sleeve,
    }


def save_sleeve_side_views(
    vol_none: dict,
    vol_ribs: dict,
    vol_struts: dict,
    out_dir: str,
    drill_clearance_mm: float = DEFAULT_DRILL_CLEARANCE_MM,
) -> list[str]:
    """Render before/after 2D side cross-section views through each sleeve's mesial-distal plane."""
    os.makedirs(out_dir, exist_ok=True)
    saved = []

    sleeves = (vol_ribs.get("support_info") or {}).get("sleeves", [])
    for rec in sleeves:
        sc = np.asarray(rec["sleeve_center"], dtype=np.float64)
        vec = np.asarray(rec["axis"], dtype=np.float64)
        anchors = rec["anchors"]
        if not anchors:
            continue

        # Plane horizontal axis u_dir runs along the mesial-distal axis through the sleeve.
        d0 = np.asarray(anchors[0]["occlusal_anchor"], dtype=np.float64) - sc
        u_dir = d0 - np.dot(d0, vec) * vec
        u_dir /= float(np.linalg.norm(u_dir)) + 1e-12

        u_vals = np.linspace(-13.5, 13.5, 280)
        h_vals = np.linspace(-6.5, 9.5, 220)
        uu, hh = np.meshgrid(u_vals, h_vals, indexing="xy")
        world = sc[None, :] + uu.ravel()[:, None] * u_dir[None, :] + hh.ravel()[:, None] * vec[None, :]

        b_slice = _sample_volume(
            vol_ribs["blockout_sdf"], world, vol_ribs["origin"], vol_ribs["spacing"]
        ).reshape(uu.shape)
        s_none = _sample_volume(
            vol_none["guide_sdf"], world, vol_none["origin"], vol_none["spacing"]
        ).reshape(uu.shape)
        s_ribs = _sample_volume(
            vol_ribs["guide_sdf"], world, vol_ribs["origin"], vol_ribs["spacing"]
        ).reshape(uu.shape)
        s_struts = _sample_volume(
            vol_struts["guide_sdf"], world, vol_struts["origin"], vol_struts["spacing"]
        ).reshape(uu.shape)

        fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=150, sharex=True, sharey=True)
        site_id = rec["site_id"] if rec["site_id"] is not None else rec["site_index"] + 1
        fig.suptitle(
            f"Sleeve Site {site_id} — Mesial-Distal Side Section (Before vs. Axial Support)",
            fontsize=13,
            fontweight="bold",
        )

        half_h = 0.5 * float(rec["height"])
        panels = [
            (axes[0], "Before: support_mode='none'\n(No axial support under sleeve)", s_none, "#d9534f"),
            (axes[1], "After: support_mode='ribs'\n(2.0 x 5.0 mm vertical ribs + rest pads)", s_ribs, "#1f77b4"),
            (axes[2], "After: support_mode='struts'\n(40 deg inclined arch struts + rest pads)", s_struts, "#0f766e"),
        ]

        for ax, title, g_slice, color in panels:
            ax.contourf(uu, hh, b_slice, levels=[-1e3, 0.0], colors=["#d9dfe6"], alpha=0.95)
            ax.contour(uu, hh, b_slice, levels=[0.0], colors=["#334155"], linewidths=1.5)
            if np.any(g_slice <= 0.0):
                ax.contourf(uu, hh, g_slice, levels=[-1e3, 0.0], colors=[color], alpha=0.7)
                ax.contour(uu, hh, g_slice, levels=[0.0], colors=[color], linewidths=1.8)

            # Highlight the >= 2.0 mm sub-sleeve drill-path clearance cylinder.
            rect = plt.Rectangle(
                (-drill_clearance_mm, -half_h - drill_clearance_mm),
                2.0 * drill_clearance_mm,
                drill_clearance_mm,
                fill=False,
                edgecolor="#dc2626",
                linestyle="--",
                linewidth=1.5,
            )
            ax.add_patch(rect)
            ax.axvline(0.0, color="#64748b", linestyle=":", linewidth=1.0, alpha=0.7)

            ax.set_title(title, fontsize=10.5)
            ax.set_xlabel("Mesial-Distal Axis through Sleeve (mm)")
            ax.set_aspect("equal")
            ax.grid(True, linestyle=":", alpha=0.4)

        axes[0].set_ylabel("Implant Axis (+Occlusal / -Apical, mm)")
        legend_handles = [
            plt.Line2D([0], [0], color="#334155", lw=1.5, label="Blocked-out scan surface"),
            plt.Line2D([0], [0], color="#dc2626", lw=1.5, ls="--", label="2.0 mm sub-sleeve drill clearance"),
            plt.Line2D([0], [0], color="#d9534f", lw=6, alpha=0.7, label="Before (none)"),
            plt.Line2D([0], [0], color="#1f77b4", lw=6, alpha=0.7, label="After (ribs)"),
            plt.Line2D([0], [0], color="#0f766e", lw=6, alpha=0.7, label="After (struts)"),
        ]
        fig.legend(handles=legend_handles, loc="lower center", ncol=5, fontsize=8.5, frameon=True)
        fig.tight_layout(rect=[0.0, 0.09, 1.0, 0.93])

        out_path = os.path.join(out_dir, f"sleeve_{int(site_id):02d}_side_comparison.png")
        fig.savefig(out_path)
        plt.close(fig)
        saved.append(out_path)
        log(f"已寫入套筒側視剖面比較圖: {out_path}")

    return saved


def save_3d_occlusal_and_side_views(
    scan_mesh: pv.PolyData,
    mesh_none: pv.PolyData,
    mesh_ribs: pv.PolyData,
    mesh_struts: pv.PolyData,
    out_dir: str,
) -> list[str]:
    """Render 3D before/after occlusal and buccal-side comparison PNGs off-screen."""
    os.makedirs(out_dir, exist_ok=True)
    saved = []

    configs = [
        ("Before: support_mode='none'", mesh_none, "#d9534f"),
        ("After: support_mode='ribs'", mesh_ribs, "#1f77b4"),
        ("After: support_mode='struts' (40 deg)", mesh_struts, "#0f766e"),
    ]

    # 1. Occlusal view (looking from -Z toward +Z for upper jaw so occlusal surfaces face camera).
    occlusal_imgs = []
    for _, guide_mesh, color in configs:
        pl = pv.Plotter(off_screen=True, window_size=(760, 680))
        pl.set_background("white")
        pl.add_mesh(scan_mesh, color="#e2e8f0", opacity=1.0, smooth_shading=True)
        pl.add_mesh(guide_mesh, color=color, opacity=1.0, smooth_shading=True)
        center = scan_mesh.center
        pl.camera_position = [
            (center[0], center[1], center[2] - 115.0),
            center,
            (0.0, 1.0, 0.0),
        ]
        img = pl.screenshot(return_img=True)
        pl.close()
        occlusal_imgs.append(img)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4), dpi=150)
    fig.suptitle("Occlusal View Comparison — Before vs. Sleeve Axial Supports", fontsize=13, fontweight="bold")
    for ax, (title, _, _), img in zip(axes, configs, occlusal_imgs):
        ax.imshow(img)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    occ_path = os.path.join(out_dir, "occlusal_view_comparison.png")
    fig.savefig(occ_path)
    plt.close(fig)
    saved.append(occ_path)
    log(f"已寫入咬合面 3D 比較圖: {occ_path}")

    # 2. Lateral / buccal 3D view focused on the two implant sleeves (left side of arch, -X).
    side_imgs = []
    for _, guide_mesh, color in configs:
        pl = pv.Plotter(off_screen=True, window_size=(760, 680))
        pl.set_background("white")
        pl.add_mesh(scan_mesh, color="#e2e8f0", opacity=1.0, smooth_shading=True)
        pl.add_mesh(guide_mesh, color=color, opacity=1.0, smooth_shading=True)
        focus = (-19.5, 7.5, 4.0)
        pl.camera_position = [
            (focus[0] - 58.0, focus[1] - 10.0, focus[2] - 12.0),
            focus,
            (0.0, 0.0, -1.0),
        ]
        img = pl.screenshot(return_img=True)
        pl.close()
        side_imgs.append(img)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4), dpi=150)
    fig.suptitle("3D Buccal Side View — Implant Sleeves & Occlusal Rest Pads", fontsize=13, fontweight="bold")
    for ax, (title, _, _), img in zip(axes, configs, side_imgs):
        ax.imshow(img)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    side_path = os.path.join(out_dir, "sleeve_3d_side_comparison.png")
    fig.savefig(side_path)
    plt.close(fig)
    saved.append(side_path)
    log(f"已寫入套筒側視 3D 比較圖: {side_path}")

    return saved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="檢查套筒軸向支撐最小厚度、鑽針安全間隙（>=2.0 mm）、口掃穿透（0）與咬合墊連通性。"
    )
    parser.add_argument("--pts", default="data/upper_mod.pts", help="分牙點雲路徑")
    parser.add_argument("--json", default="data/upper_mod_sleeve_params.json", help="套筒參數 JSON")
    parser.add_argument("--stl", default="data/upper_mod.stl", help="口掃 STL 網格")
    parser.add_argument("--blockout-npz", default=None, help="倒凹填補 .npz（省略時自動計算）")
    parser.add_argument("--voxel-size", type=float, default=0.3, help="體素間距（毫米），預設 0.3")
    parser.add_argument("--gap", type=float, default=DEFAULT_CLEARANCE_GAP, help="內表面間隙 c（毫米），預設 0.12")
    parser.add_argument("--wall-thickness", type=float, default=DEFAULT_WALL_THICKNESS, help="殼層壁厚 t_wall（毫米），預設 3.0")
    parser.add_argument(
        "--support-mode",
        choices=VALID_SUPPORT_MODES,
        default="ribs",
        help="要檢查的支撐模式（none / ribs / struts），預設 ribs",
    )
    parser.add_argument("--strut-angle-deg", type=float, default=DEFAULT_STRUT_ANGLE_DEG, help="斜撐角度（度），預設 40")
    parser.add_argument("--blend-radius", type=float, default=DEFAULT_BLEND_RADIUS, help="平滑聯集半徑（毫米），預設 0.5")
    parser.add_argument("--drill-clearance", type=float, default=DEFAULT_DRILL_CLEARANCE_MM, help="鑽針安全間隙目標（毫米），預設 2.0")
    parser.add_argument("--out-dir", default="docs/sleeve_support", help="前後比較圖輸出資料夾")
    parser.add_argument("--save-views", action="store_true", help="同時計算 none/ribs/struts 並輸出前後比較圖")
    return parser


def _print_report(report: dict, drill_clearance_target: float) -> bool:
    mode = report["support_mode"]
    g_intr = report["global_scan_intrusion"]
    all_ok = g_intr["max_intrusion_mm"] <= 0.0

    print(f"\n=== Sleeve Axial Support Check Report (mode={mode}) ===")
    print(
        f"Global scan intrusion : max = {g_intr['max_intrusion_mm']:.4f} mm "
        f"(min scan SDF = {g_intr['min_scan_sdf_mm']:.4f} mm, "
        f"intruding verts = {g_intr['intruding_vertices']}, target = 0) "
        f"-> {'PASS' if g_intr['max_intrusion_mm'] <= 0.0 else 'FAIL'}"
    )
    for s in report["sleeves"]:
        clear_ok = s["drill_clearance_mm"] >= drill_clearance_target
        intr_ok = s["max_scan_intrusion_mm"] <= 0.0
        conn_ok = s["connected_to_rest_pad"]
        all_ok = all_ok and clear_ok and intr_ok and conn_ok
        print(
            f"  Site {s['site_id']}: "
            f"min_thickness={s['min_support_thickness_mm']:.3f} mm | "
            f"drill_clearance={s['drill_clearance_mm']:.3f} mm (target>={drill_clearance_target:.1f} -> {'PASS' if clear_ok else 'FAIL'}) | "
            f"max_intrusion={s['max_scan_intrusion_mm']:.4f} mm ({'PASS' if intr_ok else 'FAIL'}) | "
            f"connected_pads={s['connected_pads']} ({len(s['connected_pads'])}/{s['total_pads']} -> {'PASS' if conn_ok else 'FAIL'})"
        )
    return all_ok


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

    if args.save_views:
        mesh_none, vol_none = engine.compute_backbone_sdf(
            sites,
            global_spec,
            scan_mesh=scan_mesh,
            blockout_npz=args.blockout_npz,
            gap=args.gap,
            wall_thickness=args.wall_thickness,
            support_mode="none",
            return_volume=True,
        )
        mesh_ribs, vol_ribs = engine.compute_backbone_sdf(
            sites,
            global_spec,
            scan_mesh=scan_mesh,
            blockout_npz=args.blockout_npz,
            gap=args.gap,
            wall_thickness=args.wall_thickness,
            support_mode="ribs",
            support_blend_radius=args.blend_radius,
            drill_clearance_mm=args.drill_clearance,
            return_volume=True,
        )
        mesh_struts, vol_struts = engine.compute_backbone_sdf(
            sites,
            global_spec,
            scan_mesh=scan_mesh,
            blockout_npz=args.blockout_npz,
            gap=args.gap,
            wall_thickness=args.wall_thickness,
            support_mode="struts",
            strut_angle_deg=args.strut_angle_deg,
            support_blend_radius=args.blend_radius,
            drill_clearance_mm=args.drill_clearance,
            return_volume=True,
        )

        rep_ribs = evaluate_sleeve_supports(mesh_ribs, vol_ribs, scan_mesh, args.drill_clearance)
        rep_struts = evaluate_sleeve_supports(mesh_struts, vol_struts, scan_mesh, args.drill_clearance)
        ok_ribs = _print_report(rep_ribs, args.drill_clearance)
        ok_struts = _print_report(rep_struts, args.drill_clearance)

        save_sleeve_side_views(vol_none, vol_ribs, vol_struts, args.out_dir, args.drill_clearance)
        save_3d_occlusal_and_side_views(scan_mesh, mesh_none, mesh_ribs, mesh_struts, args.out_dir)
        return 0 if (ok_ribs and ok_struts) else 1

    mesh, vol = engine.compute_backbone_sdf(
        sites,
        global_spec,
        scan_mesh=scan_mesh,
        blockout_npz=args.blockout_npz,
        gap=args.gap,
        wall_thickness=args.wall_thickness,
        support_mode=args.support_mode,
        strut_angle_deg=args.strut_angle_deg,
        support_blend_radius=args.blend_radius,
        drill_clearance_mm=args.drill_clearance,
        return_volume=True,
    )
    report = evaluate_sleeve_supports(mesh, vol, scan_mesh, args.drill_clearance)
    ok = _print_report(report, args.drill_clearance)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
