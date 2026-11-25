"""Arch-orthogonal planar cross-occlusal loop generation (Scheme A + Scheme B fallback).

Replaces the legacy 3-point spline + unconstrained 3D nearest-point projection
with a strictly planar loop per tooth lying in the plane P_i that is:
1. Perpendicular to the occlusal plane (contains the occlusal normal u_occ), and
2. Orthogonal to the smooth arch centerline tangent e_t at that tooth.

Inside plane P_i, the loop connects the exact plane-spline intersections on the
lingual and buccal backbones by tracing the ``blockout_sdf == target_level``
contour in polar coordinates around the tooth's mid-crown pivot (Scheme A).
When ``blockout_sdf`` is unavailable, it falls back to projecting a thin tooth
point-cloud slice onto plane P_i (Scheme B).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def _normalize(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if n < 1e-12:
        raise ValueError("Cannot normalize a zero-length vector.")
    return arr / n


def _resample_polyline(pts: np.ndarray, n_out: int = 200) -> np.ndarray:
    """Uniformly resample a 3D polyline by arc length."""
    arr = np.asarray(pts, dtype=np.float64)
    if len(arr) < 2:
        return np.repeat(arr[:1], n_out, axis=0)
    seg = np.linalg.norm(np.diff(arr, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(s[-1])
    if total < 1e-9:
        return np.repeat(arr[:1], n_out, axis=0)
    s_new = np.linspace(0.0, total, n_out)
    return np.column_stack([np.interp(s_new, s, arr[:, k]) for k in range(3)])


def _compute_smooth_arch_centerline(
    buccal_spline: np.ndarray,
    lingual_spline: np.ndarray,
    n_samples: int = 200,
    smooth_sigma: float = 6.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a smooth arch centerline and unit tangents from buccal & lingual splines."""
    b = _resample_polyline(buccal_spline, n_samples)
    l = _resample_polyline(lingual_spline, n_samples)
    # Align direction of lingual spline with buccal spline.
    if np.linalg.norm(b[0] - l[0]) > np.linalg.norm(b[0] - l[-1]):
        l = l[::-1].copy()
    mid = 0.5 * (b + l)
    if smooth_sigma > 0.0 and len(mid) >= 5:
        mid = ndimage.gaussian_filter1d(mid, sigma=float(smooth_sigma), axis=0, mode="nearest")
    tang = np.gradient(mid, axis=0)
    t_norm = np.linalg.norm(tang, axis=1, keepdims=True)
    tang = np.where(t_norm > 1e-8, tang / np.maximum(t_norm, 1e-8), 0.0)
    return mid, tang


def _intersect_polyline_with_plane(
    polyline: np.ndarray,
    plane_origin: np.ndarray,
    plane_normal: np.ndarray,
) -> np.ndarray:
    """Find the intersection of a 3D polyline with a plane closest to ``plane_origin``."""
    pts = np.asarray(polyline, dtype=np.float64)
    o = np.asarray(plane_origin, dtype=np.float64)
    n = _normalize(plane_normal)

    d = (pts - o) @ n
    crossings = []
    for i in range(len(pts) - 1):
        d0, d1 = float(d[i]), float(d[i + 1])
        if d0 == 0.0:
            crossings.append(pts[i])
        elif d0 * d1 < 0.0:
            t = d0 / (d0 - d1)
            crossings.append(pts[i] + t * (pts[i + 1] - pts[i]))
    if float(d[-1]) == 0.0:
        crossings.append(pts[-1])

    if crossings:
        arr = np.asarray(crossings, dtype=np.float64)
        idx = int(np.argmin(np.linalg.norm(arr - o, axis=1)))
        return arr[idx]

    # Fallback: project the closest polyline point onto the plane.
    idx = int(np.argmin(np.linalg.norm(pts - o, axis=1)))
    p = pts[idx]
    return p - float(np.dot(p - o, n)) * n


def _trace_planar_sdf_loop(
    blockout_sdf: np.ndarray,
    origin: np.ndarray,
    spacing: np.ndarray,
    plane_origin: np.ndarray,
    e_n: np.ndarray,
    u_occ: np.ndarray,
    pt_lingual: np.ndarray,
    pt_buccal: np.ndarray,
    target_level: float,
    n_angles: int = 65,
    r_max: float = 14.0,
    r_steps: int = 141,
    smooth_sigma: float = 1.6,
) -> np.ndarray:
    """Scheme A: trace the ``blockout_sdf == target_level`` arch in plane P_i via polar rays."""
    orig = np.asarray(origin, dtype=np.float64)
    step = np.asarray(spacing, dtype=np.float64)
    c0 = np.asarray(plane_origin, dtype=np.float64)

    n_L = float(np.dot(pt_lingual - c0, e_n))
    z_L = float(np.dot(pt_lingual - c0, u_occ))
    n_B = float(np.dot(pt_buccal - c0, e_n))
    z_B = float(np.dot(pt_buccal - c0, u_occ))

    # Mid-crown pivot slightly apical to the backbone endpoints so the crown is star-shaped.
    n0 = 0.5 * (n_L + n_B)
    z0 = min(z_L, z_B) - 0.5

    theta_L = float(np.arctan2(z_L - z0, n_L - n0))
    theta_B = float(np.arctan2(z_B - z0, n_B - n0))
    r_L = float(np.hypot(n_L - n0, z_L - z0))
    r_B = float(np.hypot(n_B - n0, z_B - z0))

    # Ensure sweep goes over the occlusal top (+u_occ, angle ~ pi/2).
    if theta_L < theta_B:
        theta_L += 2.0 * np.pi
    thetas = np.linspace(theta_L, theta_B, int(n_angles))

    r_grid = np.linspace(0.0, float(r_max), int(r_steps))
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    # Evaluate blockout_sdf on all (n_angles x r_steps) ray points inside plane P_i.
    nn = n0 + np.outer(cos_t, r_grid)
    zz = z0 + np.outer(sin_t, r_grid)
    world = c0[None, :] + nn.ravel()[:, None] * e_n[None, :] + zz.ravel()[:, None] * u_occ[None, :]
    idx = ((world - orig) / step).T
    vals = ndimage.map_coordinates(blockout_sdf, idx, order=1, mode="nearest").reshape((len(thetas), len(r_grid)))

    radii = np.empty(len(thetas), dtype=np.float64)
    for i in range(len(thetas)):
        col = vals[i]
        inside = np.where(col <= float(target_level))[0]
        if len(inside) == 0:
            # Interpolate between endpoint radii if a ray misses the tooth.
            frac = i / max(len(thetas) - 1, 1)
            radii[i] = (1.0 - frac) * r_L + frac * r_B
            continue
        k = int(inside[-1])
        if k < len(r_grid) - 1 and col[k] <= float(target_level) < col[k + 1]:
            denom = float(col[k + 1] - col[k])
            t = (float(target_level) - float(col[k])) / denom if abs(denom) > 1e-8 else 0.0
            radii[i] = float(r_grid[k] + t * (r_grid[k + 1] - r_grid[k]))
        else:
            radii[i] = float(r_grid[k])

    # Smooth the 1D radial profile while preserving exact lingual & buccal backbone endpoints.
    radii[0] = r_L
    radii[-1] = r_B
    if smooth_sigma > 0.0 and len(radii) >= 5:
        r_sm = ndimage.gaussian_filter1d(radii, sigma=float(smooth_sigma), mode="nearest")
        # Blend endpoints back to exact backbone radii over the first/last 4 samples.
        blend = np.ones(len(radii), dtype=np.float64)
        k_end = min(4, len(radii) // 4)
        if k_end > 0:
            ramp = np.linspace(0.0, 1.0, k_end + 1)
            blend[: k_end + 1] = ramp
            blend[-(k_end + 1) :] = ramp[::-1]
        radii = blend * r_sm + (1.0 - blend) * np.linspace(r_L, r_B, len(radii))
        radii[0] = r_L
        radii[-1] = r_B

    n_curve = n0 + radii * cos_t
    z_curve = z0 + radii * sin_t
    return (c0[None, :] + n_curve[:, None] * e_n[None, :] + z_curve[:, None] * u_occ[None, :]).astype(np.float32)


def _trace_planar_pointcloud_loop(
    tooth_pts: np.ndarray,
    plane_origin: np.ndarray,
    e_n: np.ndarray,
    u_occ: np.ndarray,
    e_t: np.ndarray,
    pt_lingual: np.ndarray,
    pt_buccal: np.ndarray,
    slice_half_width: float = 1.2,
    n_angles: int = 45,
) -> np.ndarray:
    """Scheme B fallback: project a thin tooth point-cloud slice onto plane P_i."""
    c0 = np.asarray(plane_origin, dtype=np.float64)
    rel = np.asarray(tooth_pts, dtype=np.float64) - c0
    d_t = rel @ e_t
    mask = np.abs(d_t) <= float(slice_half_width)
    pts_slice = rel[mask] if int(np.count_nonzero(mask)) >= 12 else rel

    n_pts = pts_slice @ e_n
    z_pts = pts_slice @ u_occ

    n_L = float(np.dot(pt_lingual - c0, e_n))
    z_L = float(np.dot(pt_lingual - c0, u_occ))
    n_B = float(np.dot(pt_buccal - c0, e_n))
    z_B = float(np.dot(pt_buccal - c0, u_occ))

    n0 = 0.5 * (n_L + n_B)
    z0 = min(z_L, z_B) - 0.5

    theta_L = float(np.arctan2(z_L - z0, n_L - n0))
    theta_B = float(np.arctan2(z_B - z0, n_B - n0))
    r_L = float(np.hypot(n_L - n0, z_L - z0))
    r_B = float(np.hypot(n_B - n0, z_B - z0))
    if theta_L < theta_B:
        theta_L += 2.0 * np.pi

    p_ang = np.arctan2(z_pts - z0, n_pts - n0)
    p_ang = np.where(p_ang < theta_B - 0.5, p_ang + 2.0 * np.pi, p_ang)
    p_rad = np.hypot(n_pts - n0, z_pts - z0)

    thetas = np.linspace(theta_L, theta_B, int(n_angles))
    d_ang = abs(float(thetas[1] - thetas[0])) * 1.6 if len(thetas) > 1 else 0.2
    radii = np.empty(len(thetas), dtype=np.float64)
    for i, th in enumerate(thetas):
        in_bin = np.abs(p_ang - th) <= d_ang
        if np.any(in_bin):
            radii[i] = float(np.percentile(p_rad[in_bin], 92.0))
        else:
            frac = i / max(len(thetas) - 1, 1)
            radii[i] = (1.0 - frac) * r_L + frac * r_B

    radii = ndimage.gaussian_filter1d(radii, sigma=1.5, mode="nearest")
    radii[0] = r_L
    radii[-1] = r_B

    n_curve = n0 + radii * np.cos(thetas)
    z_curve = z0 + radii * np.sin(thetas)
    return (c0[None, :] + n_curve[:, None] * e_n[None, :] + z_curve[:, None] * u_occ[None, :]).astype(np.float32)


def build_planar_occlusal_loops(
    points: np.ndarray,
    labels: np.ndarray,
    buccal_spline: np.ndarray,
    lingual_spline: np.ndarray,
    occ_axis: np.ndarray,
    blockout_sdf: np.ndarray | None = None,
    origin: np.ndarray | None = None,
    spacing: np.ndarray | None = None,
    target_level: float = 1.17,
    n_angles: int = 65,
) -> tuple[list[np.ndarray], list[dict]]:
    """Build strictly planar, arch-orthogonal cross-occlusal loops for every segmented tooth.

    Returns ``(loop_segments, loop_metadata)`` where each loop is an ``(M, 3)``
    float32 polyline lying identically in plane ``P_i`` perpendicular to the
    occlusal plane and orthogonal to the smooth arch centerline tangent.
    """
    pts = np.asarray(points, dtype=np.float64)
    labs = np.asarray(labels, dtype=np.float64)
    u_occ = _normalize(occ_axis)

    centerline, tangents = _compute_smooth_arch_centerline(buccal_spline, lingual_spline)
    valid_labels = sorted(int(l) for l in np.unique(labs) if l != -1.0)

    loops: list[np.ndarray] = []
    metadata: list[dict] = []

    for lab in valid_labels:
        tooth_pts = pts[labs == float(lab)]
        if len(tooth_pts) < 10:
            continue
        c_i = np.mean(tooth_pts, axis=0)

        # Smooth arch tangent at this tooth's closest point on the arch centerline.
        c_idx = int(np.argmin(np.linalg.norm(centerline - c_i, axis=1)))
        t_raw = tangents[c_idx]
        t_proj = t_raw - float(np.dot(t_raw, u_occ)) * u_occ
        if float(np.linalg.norm(t_proj)) < 1e-6:
            continue
        e_t = _normalize(t_proj)
        e_n = _normalize(np.cross(u_occ, e_t))

        pt_l = _intersect_polyline_with_plane(lingual_spline, c_i, e_t)
        pt_b = _intersect_polyline_with_plane(buccal_spline, c_i, e_t)

        # Ensure +e_n points from lingual toward buccal.
        if float(np.dot(pt_b - pt_l, e_n)) < 0.0:
            e_n = -e_n

        if blockout_sdf is not None and origin is not None and spacing is not None:
            loop_pts = _trace_planar_sdf_loop(
                blockout_sdf=blockout_sdf,
                origin=origin,
                spacing=spacing,
                plane_origin=c_i,
                e_n=e_n,
                u_occ=u_occ,
                pt_lingual=pt_l,
                pt_buccal=pt_b,
                target_level=target_level,
                n_angles=n_angles,
            )
            method = "sdf_planar"
        else:
            loop_pts = _trace_planar_pointcloud_loop(
                tooth_pts=tooth_pts,
                plane_origin=c_i,
                e_n=e_n,
                u_occ=u_occ,
                e_t=e_t,
                pt_lingual=pt_l,
                pt_buccal=pt_b,
                n_angles=min(n_angles, 45),
            )
            method = "pointcloud_planar"

        max_plane_dev = float(np.max(np.abs((loop_pts.astype(np.float64) - c_i) @ e_t)))
        loops.append(loop_pts)
        metadata.append(
            {
                "tooth_label": lab,
                "plane_origin": c_i,
                "plane_normal": e_t,
                "buccal_axis": e_n,
                "occlusal_axis": u_occ,
                "pt_lingual": pt_l,
                "pt_buccal": pt_b,
                "max_plane_deviation_mm": max_plane_dev,
                "method": method,
            }
        )

    return loops, metadata
