"""Axial support structures under implant sleeves (vertical ribs or inclined arch struts).

Provides two selectable axial load-transfer modes that connect each implant
sleeve's lower outer wall to occlusal rest pads on the neighboring mesial and
distal teeth:

- ``support_mode="ribs"`` (Option A): vertical ribs (default 2.0 mm thick x
  5.0 mm deep, spanning the 5 mm sleeve height) running from the sleeve's lower
  outer wall sideways to occlusal rest pads on neighboring teeth.
- ``support_mode="struts"`` (Option B): inclined arch struts at 30-45 degrees
  (``strut_angle_deg``, default 40 deg) from the sleeve's lower outer wall to
  occlusal rest pads on neighboring teeth.
- ``support_mode="none"``: no-op passthrough that reproduces the original guide
  SDF bit-for-bit.

Constraints enforced analytically on the SDF:
- Occlusal rest pads use the same shell-band offset (``gap = 0.12 mm``) on the
  blocked-out scan so they seat on neighboring occlusal surfaces without
  intruding.
- Smooth-min union (``blend_radius``, default 0.5 mm) eliminates sharp notches
  at sleeve and pad junctions.
- Strict drill-path clearance of at least ``drill_clearance_mm`` (default 2.0 mm)
  below the sleeve opening along the implant axis (no material in the drill
  path or in a 2.0 mm cylinder around it).
- Zero intrusion into the blocked-out scan (``scan SDF >= 0`` at every guide
  vertex).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


VALID_SUPPORT_MODES = ("none", "ribs", "struts")
DEFAULT_SUPPORT_MODE = "none"
DEFAULT_STRUT_ANGLE_DEG = 40.0
DEFAULT_BLEND_RADIUS = 0.5
DEFAULT_DRILL_CLEARANCE_MM = 2.0
DEFAULT_RIB_THICKNESS_MM = 2.0
DEFAULT_RIB_DEPTH_MM = 5.0
DEFAULT_STRUT_RADIUS_MM = 1.15
DEFAULT_PAD_RADIUS_MM = 2.8
DEFAULT_PAD_THICKNESS_MM = 2.2
DEFAULT_CLEARANCE_GAP = 0.12


def validate_support_params(
    support_mode: str,
    strut_angle_deg: float = DEFAULT_STRUT_ANGLE_DEG,
    blend_radius: float = DEFAULT_BLEND_RADIUS,
    drill_clearance_mm: float = DEFAULT_DRILL_CLEARANCE_MM,
) -> None:
    """Validate axial support configuration parameters."""
    if support_mode not in VALID_SUPPORT_MODES:
        raise ValueError(
            f"Unsupported support_mode={support_mode!r}; expected one of {VALID_SUPPORT_MODES}."
        )
    if not (0.0 < float(strut_angle_deg) < 90.0):
        raise ValueError(f"strut_angle_deg must be in (0, 90), got {strut_angle_deg}.")
    if float(blend_radius) < 0.0:
        raise ValueError(f"blend_radius must be >= 0, got {blend_radius}.")
    if float(drill_clearance_mm) < 0.0:
        raise ValueError(f"drill_clearance_mm must be >= 0, got {drill_clearance_mm}.")


def smin_poly(sdf_a: np.ndarray, sdf_b: np.ndarray, k: float = DEFAULT_BLEND_RADIUS) -> np.ndarray:
    """C1-continuous polynomial smooth minimum (smooth union)."""
    a = np.asarray(sdf_a, dtype=np.float32)
    b = np.asarray(sdf_b, dtype=np.float32)
    if float(k) <= 0.0:
        return np.minimum(a, b)
    k_f32 = np.float32(k)
    h = np.maximum(k_f32 - np.abs(a - b), np.float32(0.0)) / k_f32
    return np.minimum(a, b) - h * h * k_f32 * np.float32(0.25)


def smax_poly(sdf_a: np.ndarray, sdf_b: np.ndarray, k: float = 0.4) -> np.ndarray:
    """C1-continuous polynomial smooth maximum (conservative smooth intersection)."""
    a = np.asarray(sdf_a, dtype=np.float32)
    b = np.asarray(sdf_b, dtype=np.float32)
    if float(k) <= 0.0:
        return np.maximum(a, b)
    k_f32 = np.float32(k)
    h = np.maximum(k_f32 - np.abs(a - b), np.float32(0.0)) / k_f32
    return np.maximum(a, b) + h * h * k_f32 * np.float32(0.25)


def _normalize(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if n < 1e-12:
        raise ValueError("Cannot normalize a zero-length vector.")
    return arr / n


def _site_geometry(site: dict, global_spec: dict) -> dict:
    """Extract normalized sleeve geometric parameters for a single implant site."""
    spec = dict(global_spec)
    spec.update(site)
    platform_center = np.asarray(site["platform_center"], dtype=np.float64)
    axis = _normalize(site["insertion_vector"])
    offset = float(spec.get("platform_offset", 3.0))
    height = float(spec.get("height", 5.0))
    outer_d = float(spec.get("outer_diameter", 4.0))
    inner_d = float(spec.get("inner_diameter", 2.3))
    has_stopper = bool(spec.get("has_stopper", True))
    stopper_inner_d = float(spec.get("stopper_inner_diameter", 2.0)) if has_stopper else inner_d
    stopper_h = float(spec.get("stopper_height", 2.0))
    sleeve_center = platform_center + axis * (offset + 0.5 * height)
    return {
        "site_id": site.get("site_id"),
        "platform_center": platform_center,
        "axis": axis,
        "offset": offset,
        "height": height,
        "half_h": 0.5 * height,
        "outer_radius": 0.5 * outer_d,
        "inner_radius": 0.5 * inner_d,
        "stopper_inner_radius": 0.5 * stopper_inner_d,
        "stopper_height": stopper_h,
        "sleeve_center": sleeve_center,
    }


def find_neighboring_occlusal_anchors(
    sleeve_center: np.ndarray,
    sleeve_axis: np.ndarray,
    points: np.ndarray,
    labels: np.ndarray,
    max_neighbor_dist_mm: float = 18.0,
    arch_tangent: np.ndarray | None = None,
    occlusal_loop_metadata: list[dict] | None = None,
    blockout_sdf: np.ndarray | None = None,
    origin: np.ndarray | None = None,
    spacing: np.ndarray | None = None,
) -> list[dict]:
    """Identify mesial/distal neighboring teeth and align their rest anchors to a single arch-tangent plane.

    All anchors for a sleeve lie strictly in one vertical mesial-distal plane
    ``Q_sleeve`` containing ``sleeve_center``, ``sleeve_axis``, and the smooth
    arch tangent ``u_arch`` (or the collinear neighbor axis when no arch tangent
    is supplied). When ``occlusal_loop_metadata`` is provided, each anchor is
    placed at the exact intersection of ``Q_sleeve`` with the neighboring tooth's
    planar cross-occlusal loop plane so the rib/strut forms a clean T-junction.
    """
    pts = np.asarray(points, dtype=np.float64)
    labs = np.asarray(labels, dtype=np.float64)
    sc = np.asarray(sleeve_center, dtype=np.float64)
    vec = _normalize(sleeve_axis)

    unique_labels = sorted(int(l) for l in np.unique(labs) if l != -1.0)
    candidates = []
    for lab in unique_labels:
        tooth_pts = pts[labs == float(lab)]
        if len(tooth_pts) < 10:
            continue
        tooth_center = np.mean(tooth_pts, axis=0)
        d = tooth_center - sc
        d_perp = d - np.dot(d, vec) * vec
        dist_xy = float(np.linalg.norm(d_perp))
        if dist_xy <= 2.0 or dist_xy > float(max_neighbor_dist_mm):
            continue

        # Fallback occlusal surface reference from the top 15% of points along +vec.
        proj = tooth_pts @ vec
        occ_thresh = float(np.percentile(proj, 85.0))
        occ_pts = tooth_pts[proj >= occ_thresh]
        occ_h_fallback = float(np.median((occ_pts - sc) @ vec))

        candidates.append(
            {
                "label": lab,
                "tooth_center": tooth_center,
                "occ_h_fallback": occ_h_fallback,
                "center_u_dir": d_perp / dist_xy,
                "center_dist": dist_xy,
            }
        )

    if not candidates:
        return []

    candidates.sort(key=lambda c: c["center_dist"])
    selected = [candidates[0]]
    u0 = candidates[0]["center_u_dir"]

    # Pick the closest tooth on the opposite side of the sleeve along the arch.
    for cand in candidates[1:]:
        if float(np.dot(cand["center_u_dir"], u0)) < -0.3:
            selected.append(cand)
            break

    # Determine the single collinear mesial-distal axis u_arch (perpendicular to vec)
    # defining the sleeve's vertical support plane Q_sleeve.
    u_arch = None
    if arch_tangent is not None:
        t_raw = np.asarray(arch_tangent, dtype=np.float64)
        t_perp = t_raw - float(np.dot(t_raw, vec)) * vec
        if float(np.linalg.norm(t_perp)) > 1e-6:
            u_arch = _normalize(t_perp)
    if u_arch is None:
        if len(selected) >= 2:
            d12 = selected[0]["tooth_center"] - selected[1]["tooth_center"]
            d12_perp = d12 - float(np.dot(d12, vec)) * vec
            u_arch = _normalize(d12_perp) if float(np.linalg.norm(d12_perp)) > 1e-6 else selected[0]["center_u_dir"]
        else:
            u_arch = selected[0]["center_u_dir"]

    loop_meta_by_label = {int(m["tooth_label"]): m for m in (occlusal_loop_metadata or [])}
    orig = np.asarray(origin, dtype=np.float64) if origin is not None else None
    step = np.asarray(spacing, dtype=np.float64) if spacing is not None else None

    for cand in selected:
        sign = 1.0 if float(np.dot(cand["center_u_dir"], u_arch)) >= 0.0 else -1.0
        u_dir = sign * u_arch

        # Place anchor on the neighboring tooth's planar cross-occlusal loop plane P_T if available.
        u_proj_center = float(np.dot(cand["tooth_center"] - sc, u_dir))
        u_pad = max(3.0, u_proj_center)
        meta = loop_meta_by_label.get(int(cand["label"]))
        if meta is not None:
            p_orig = np.asarray(meta["plane_origin"], dtype=np.float64)
            p_norm = np.asarray(meta["plane_normal"], dtype=np.float64)
            denom = float(np.dot(u_dir, p_norm))
            if abs(denom) > 0.25:
                u_hit = float(np.dot(p_orig - sc, p_norm)) / denom
                u_lo = max(3.0, u_proj_center - 2.5)
                u_hi = u_proj_center + 2.5
                if u_lo <= u_hit <= u_hi:
                    u_pad = u_hit

        # Sample the exact blocked-out occlusal surface height along +vec at (u_pad, w = 0).
        h_occ = cand["occ_h_fallback"]
        if blockout_sdf is not None and orig is not None and step is not None:
            h_grid = np.linspace(-4.0, max(12.0, h_occ + 4.0), 129)
            col_pts = sc[None, :] + u_pad * u_dir[None, :] + h_grid[:, None] * vec[None, :]
            idx = ((col_pts - orig) / step).T
            b_vals = ndimage.map_coordinates(blockout_sdf, idx, order=1, mode="nearest")
            inside = np.where(b_vals <= 0.0)[0]
            if len(inside) > 0:
                k = int(inside[-1])
                if k < len(h_grid) - 1 and b_vals[k] <= 0.0 < b_vals[k + 1]:
                    denom_b = float(b_vals[k + 1] - b_vals[k])
                    t = -float(b_vals[k]) / denom_b if abs(denom_b) > 1e-8 else 0.0
                    h_occ = float(h_grid[k] + t * (h_grid[k + 1] - h_grid[k]))
                else:
                    h_occ = float(h_grid[k])

        cand["occlusal_anchor"] = sc + u_pad * u_dir + h_occ * vec
        cand["horizontal_dist"] = float(u_pad)
        cand["u_dir"] = u_dir

    return selected


def _capsule_chain_sdf(pts: np.ndarray, polyline: np.ndarray, radius: float) -> np.ndarray:
    """Exact SDF of a union of capsules along a 3D polyline."""
    p = np.asarray(pts, dtype=np.float32)
    poly = np.asarray(polyline, dtype=np.float32)
    min_dist_sq = np.full(len(p), np.float32(1e12), dtype=np.float32)
    for i in range(len(poly) - 1):
        a = poly[i]
        b = poly[i + 1]
        ab = b - a
        ab_len_sq = float(np.dot(ab, ab))
        ap = p - a
        if ab_len_sq < 1e-10:
            dist_sq = np.sum(ap * ap, axis=1)
        else:
            t = np.clip((ap @ ab) / np.float32(ab_len_sq), np.float32(0.0), np.float32(1.0))
            diff = ap - np.outer(t, ab)
            dist_sq = np.sum(diff * diff, axis=1)
        min_dist_sq = np.minimum(min_dist_sq, dist_sq)
    return np.sqrt(min_dist_sq) - np.float32(radius)


def build_occlusal_rest_pad_sdf(
    pts: np.ndarray,
    blockout_vals: np.ndarray | None,
    anchor_pt: np.ndarray,
    sleeve_axis: np.ndarray,
    gap: float = DEFAULT_CLEARANCE_GAP,
    pad_radius: float = DEFAULT_PAD_RADIUS_MM,
    pad_thickness: float = DEFAULT_PAD_THICKNESS_MM,
) -> np.ndarray:
    """Build an occlusal rest pad SDF on a neighboring tooth's occlusal surface.

    When ``blockout_vals`` is provided, the pad is formed by smooth-intersecting
    the same shell band (``gap`` to ``gap + pad_thickness``) with a cylindrical
    footprint centered at ``anchor_pt``, ensuring exact clearance ``gap`` and
    zero intrusion into the blocked-out scan.
    """
    p = np.asarray(pts, dtype=np.float32)
    vec = _normalize(sleeve_axis).astype(np.float32)
    pad_mid = (
        np.asarray(anchor_pt, dtype=np.float64)
        + np.asarray(vec, dtype=np.float64) * (float(gap) + 0.5 * float(pad_thickness))
    ).astype(np.float32)

    rel = p - pad_mid
    h_rel = rel @ vec
    radial = rel - np.outer(h_rel, vec)
    r_lat = np.linalg.norm(radial, axis=1).astype(np.float32)

    # Footprint cylinder tall enough to cover contoured cusps/fissures on the occlusal table.
    h_half = np.float32(0.5 * float(pad_thickness) + 1.8)
    d_r = r_lat - np.float32(pad_radius)
    d_h = np.abs(h_rel) - h_half
    mask_sdf = (
        np.sqrt(np.maximum(d_r, np.float32(0.0)) ** 2 + np.maximum(d_h, np.float32(0.0)) ** 2)
        + np.minimum(np.maximum(d_r, d_h), np.float32(0.0))
    ).astype(np.float32)

    if blockout_vals is None:
        h_half_plain = np.float32(0.5 * float(pad_thickness))
        d_h_plain = np.abs(h_rel) - h_half_plain
        return (
            np.sqrt(np.maximum(d_r, np.float32(0.0)) ** 2 + np.maximum(d_h_plain, np.float32(0.0)) ** 2)
            + np.minimum(np.maximum(d_r, d_h_plain), np.float32(0.0))
        ).astype(np.float32)

    b = np.asarray(blockout_vals, dtype=np.float32)
    c = np.float32(gap)
    outer = np.float32(float(gap) + float(pad_thickness))
    pad_shell = np.maximum(c - b, b - outer)
    return smax_poly(pad_shell, mask_sdf, k=0.4)


def _sample_surface_height_profile(
    blockout_sdf: np.ndarray | None,
    origin: np.ndarray | None,
    spacing: np.ndarray | None,
    sleeve_center: np.ndarray,
    u_dir: np.ndarray,
    vec: np.ndarray,
    u_samples: np.ndarray,
    h_min: float,
    h_max: float,
    dilate_mm: float = 1.2,
) -> np.ndarray | None:
    """Sample the blocked-out scan crest height h_surf(u) along +vec in the (u, h) plane.

    Returns a 1D array of the same length as ``u_samples`` dilated laterally by
    ``dilate_mm`` so supports clear steep proximal tooth walls before hitting them.
    """
    if blockout_sdf is None or origin is None or spacing is None:
        return None
    orig = np.asarray(origin, dtype=np.float64)
    step = np.asarray(spacing, dtype=np.float64)
    sc = np.asarray(sleeve_center, dtype=np.float64)

    n_u = len(u_samples)
    h_grid = np.linspace(h_min, h_max, 96)
    uu, hh = np.meshgrid(u_samples, h_grid, indexing="ij")
    pts = sc[None, :] + uu.ravel()[:, None] * u_dir[None, :] + hh.ravel()[:, None] * vec[None, :]
    idx = ((pts - orig) / step).T
    b_vals = ndimage.map_coordinates(blockout_sdf, idx, order=1, mode="nearest").reshape((n_u, len(h_grid)))

    h_surf = np.full(n_u, h_min, dtype=np.float64)
    for i in range(n_u):
        inside = np.where(b_vals[i] <= 0.0)[0]
        if len(inside) > 0:
            h_surf[i] = float(h_grid[inside[-1]])

    # Dilate laterally so the rib/strut clears vertical proximal walls with full thickness.
    du = float(u_samples[1] - u_samples[0]) if n_u > 1 else 1.0
    win = max(1, int(np.ceil(float(dilate_mm) / max(du, 1e-4))))
    if win > 0:
        h_surf = ndimage.maximum_filter1d(h_surf, size=2 * win + 1, mode="nearest")
    return h_surf


def build_vertical_rib_sdf(
    pts: np.ndarray,
    sleeve_center: np.ndarray,
    sleeve_axis: np.ndarray,
    sleeve_outer_radius: float,
    sleeve_height: float,
    pad_anchor: np.ndarray,
    gap: float = DEFAULT_CLEARANCE_GAP,
    pad_thickness: float = DEFAULT_PAD_THICKNESS_MM,
    rib_thickness: float = DEFAULT_RIB_THICKNESS_MM,
    rib_depth: float = DEFAULT_RIB_DEPTH_MM,
    blockout_sdf: np.ndarray | None = None,
    origin: np.ndarray | None = None,
    spacing: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Build a vertical rib SDF (2.0 mm thick x 5.0 mm deep) from sleeve to rest pad.

    At the sleeve outer wall, the rib spans the full sleeve height
    ``[-sleeve_height/2, +sleeve_height/2]`` (5.0 mm deep) and runs sideways to
    the neighboring tooth's occlusal rest pad while maintaining ``rib_thickness``
    (2.0 mm) in the buccal-lingual direction and clearing steep marginal ridges.
    """
    sc = np.asarray(sleeve_center, dtype=np.float64)
    vec = _normalize(sleeve_axis)
    anchor = np.asarray(pad_anchor, dtype=np.float64)

    d = anchor - sc
    u_vec = d - np.dot(d, vec) * vec
    L = float(np.linalg.norm(u_vec))
    u_dir = u_vec / max(L, 1e-6)
    w_dir = _normalize(np.cross(vec, u_dir))

    rel = np.asarray(pts, dtype=np.float32) - sc.astype(np.float32)
    u = rel @ u_dir.astype(np.float32)
    w = rel @ w_dir.astype(np.float32)
    h = rel @ vec.astype(np.float32)

    # Start slightly inside the sleeve outer wall (well outside the inner bore) for solid fusion.
    u_start = float(sleeve_outer_radius) - 0.25
    u_end = L
    u_samples = np.linspace(u_start, u_end, 41)
    s_samples = np.linspace(0.0, 1.0, 41)

    h_top_start = 0.5 * float(rib_depth)
    h_pad_top = float(np.dot(d, vec)) + float(gap) + float(pad_thickness)
    h_top_profile = h_top_start * (1.0 - s_samples) + h_pad_top * s_samples

    # Ensure the rib crest rides cleanly above any steep proximal marginal ridge.
    h_min_probe = -0.5 * float(sleeve_height) - 2.0
    h_max_probe = max(h_top_start, h_pad_top) + 3.0
    h_surf = _sample_surface_height_profile(
        blockout_sdf, origin, spacing, sc, u_dir, vec, u_samples, h_min_probe, h_max_probe, dilate_mm=1.0
    )
    if h_surf is not None:
        h_clear = h_surf + float(gap) + max(float(pad_thickness), 2.2)
        # Keep the sleeve attachment at u_start pinned to the sleeve top height.
        ramp = np.clip((u_samples - u_start) / 1.2, 0.0, 1.0)
        h_top_profile = np.maximum(h_top_profile, h_top_start * (1.0 - ramp) + h_clear * ramp)
        h_top_profile = ndimage.gaussian_filter1d(h_top_profile, sigma=1.2, mode="nearest")
        h_top_profile[0] = h_top_start
        h_top_profile[-1] = max(h_top_profile[-1], h_pad_top)

    h_bot_profile = h_top_profile - float(rib_depth)
    # Clamp bottom at sleeve outer wall so rib never dips below -half_depth near the sleeve.
    h_bot_profile[0] = -0.5 * float(rib_depth)

    u_clamped = np.clip(u, np.float32(u_start), np.float32(u_end))
    h_top = np.interp(u_clamped, u_samples.astype(np.float32), h_top_profile.astype(np.float32)).astype(np.float32)
    h_bot = np.interp(u_clamped, u_samples.astype(np.float32), h_bot_profile.astype(np.float32)).astype(np.float32)

    d_u = np.maximum(np.float32(u_start) - u, u - np.float32(u_end))
    d_w = np.abs(w) - np.float32(0.5 * float(rib_thickness))
    d_h = np.maximum(h_bot - h, h - h_top)

    # Exact Euclidean distance outside the rib, negative signed depth inside.
    out_dist = np.sqrt(
        np.maximum(d_u, np.float32(0.0)) ** 2
        + np.maximum(d_w, np.float32(0.0)) ** 2
        + np.maximum(d_h, np.float32(0.0)) ** 2
    )
    in_dist = np.minimum(np.maximum(d_u, np.maximum(d_w, d_h)), np.float32(0.0))
    rib_sdf = (out_dist + in_dist).astype(np.float32)

    # Centerline points along the solid part of the rib (above any tooth surface) for verification.
    if h_surf is not None:
        h_center_profile = np.maximum(0.5 * (h_top_profile + h_bot_profile), h_surf + float(gap) + 1.0)
        h_center_profile = np.minimum(h_center_profile, h_top_profile - 0.6)
    else:
        h_center_profile = 0.5 * (h_top_profile + h_bot_profile)
    centerline = sc[None, :] + u_samples[:, None] * u_dir[None, :] + h_center_profile[:, None] * vec[None, :]
    mid_pt = centerline[len(centerline) // 2].copy()

    info = {
        "kind": "rib",
        "u_dir": u_dir,
        "w_dir": w_dir,
        "u_start": u_start,
        "u_end": u_end,
        "midpoint": mid_pt,
        "centerline": centerline,
        "thickness_mm": float(rib_thickness),
        "depth_mm": float(rib_depth),
    }
    return rib_sdf, info


def build_inclined_strut_sdf(
    pts: np.ndarray,
    sleeve_center: np.ndarray,
    sleeve_axis: np.ndarray,
    sleeve_outer_radius: float,
    sleeve_height: float,
    pad_anchor: np.ndarray,
    gap: float = DEFAULT_CLEARANCE_GAP,
    pad_thickness: float = DEFAULT_PAD_THICKNESS_MM,
    strut_angle_deg: float = DEFAULT_STRUT_ANGLE_DEG,
    strut_radius: float = DEFAULT_STRUT_RADIUS_MM,
    n_segments: int = 20,
    blockout_sdf: np.ndarray | None = None,
    origin: np.ndarray | None = None,
    spacing: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Build an inclined arch strut SDF from the sleeve's lower outer wall to a rest pad.

    Launches from the sleeve's lower outer wall at ``strut_angle_deg`` (30-45 deg,
    default 40 deg) and arches smoothly over the neighboring tooth's marginal
    ridge into the occlusal rest pad center.
    """
    sc = np.asarray(sleeve_center, dtype=np.float64)
    vec = _normalize(sleeve_axis)
    anchor = np.asarray(pad_anchor, dtype=np.float64)

    d = anchor - sc
    u_vec = d - np.dot(d, vec) * vec
    L = float(np.linalg.norm(u_vec))
    u_dir = u_vec / max(L, 1e-6)
    w_dir = _normalize(np.cross(vec, u_dir))

    # Anchor on the sleeve's lower outer wall so bottom stays flush with h = -sleeve_height/2.
    u0 = float(sleeve_outer_radius) - 0.2
    h0 = -0.5 * float(sleeve_height) + float(strut_radius)
    u2 = L
    h2 = float(np.dot(d, vec)) + float(gap) + 0.5 * float(pad_thickness)

    theta = np.radians(float(strut_angle_deg))
    s_dir = 1.0 if h2 >= h0 else -1.0
    chord = float(np.hypot(u2 - u0, h2 - h0))
    d_ctrl = 0.55 * chord
    u1 = float(np.clip(u0 + d_ctrl * np.cos(theta), u0 + 0.4, max(u0 + 0.4, u2 - 0.4)))
    h1 = h0 + s_dir * (u1 - u0) * float(np.tan(theta))

    t = np.linspace(0.0, 1.0, int(n_segments) + 1)
    u_curve = (1.0 - t) ** 2 * u0 + 2.0 * (1.0 - t) * t * u1 + t**2 * u2
    h_curve = (1.0 - t) ** 2 * h0 + 2.0 * (1.0 - t) * t * h1 + t**2 * h2

    # Arch cleanly over steep proximal tooth walls so zero-intrusion clipping never pinches the strut.
    h_min_probe = min(h0, h2) - 3.0
    h_max_probe = max(h0, h2) + 3.0
    h_surf = _sample_surface_height_profile(
        blockout_sdf,
        origin,
        spacing,
        sc,
        u_dir,
        vec,
        u_curve,
        h_min_probe,
        h_max_probe,
        dilate_mm=float(strut_radius) + 0.2,
    )
    if h_surf is not None:
        h_clear = h_surf + float(gap) + float(strut_radius) + 0.15
        ramp = np.clip((u_curve - u0) / 1.0, 0.0, 1.0)
        h_lifted = np.maximum(h_curve, h0 * (1.0 - ramp) + h_clear * ramp)
        h_smooth = ndimage.gaussian_filter1d(h_lifted, sigma=1.0, mode="nearest")
        # Guarantee full clearance at every station past the sleeve wall while pinning endpoints.
        h_curve = np.maximum(h_smooth, h0 * (1.0 - ramp) + (h_surf + float(gap) + float(strut_radius)) * ramp)
        h_curve[0] = h0
        h_curve[-1] = max(h2, h_curve[-1])

    polyline = sc[None, :] + u_curve[:, None] * u_dir[None, :] + h_curve[:, None] * vec[None, :]

    strut_sdf = _capsule_chain_sdf(pts, polyline, radius=float(strut_radius))
    mid_pt = polyline[len(polyline) // 2].copy()

    info = {
        "kind": "strut",
        "u_dir": u_dir,
        "w_dir": w_dir,
        "u_start": u0,
        "u_end": u2,
        "midpoint": mid_pt,
        "strut_angle_deg": float(strut_angle_deg),
        "strut_radius_mm": float(strut_radius),
        "polyline": polyline,
    }
    return strut_sdf, info


def build_drill_clearance_sdf(
    pts: np.ndarray,
    sleeve_center: np.ndarray,
    sleeve_axis: np.ndarray,
    sleeve_height: float,
    drill_clearance_mm: float = DEFAULT_DRILL_CLEARANCE_MM,
    inner_radius: float = 1.15,
    stopper_inner_radius: float = 1.0,
    stopper_height: float = 2.0,
) -> np.ndarray:
    """Build the forbidden drill-path & sub-sleeve clearance SDF (negative inside forbidden zone).

    Protects:
    1. A cylinder of radius ``drill_clearance_mm`` (default 2.0 mm) extending
       below the sleeve opening (``h < -sleeve_height/2``) along the implant axis.
    2. The stepped internal sleeve bore and occlusal drill-entry cylinder
       (``h >= -sleeve_height/2``).
    """
    p = np.asarray(pts, dtype=np.float32)
    sc = np.asarray(sleeve_center, dtype=np.float32)
    vec = _normalize(sleeve_axis).astype(np.float32)
    half_h = np.float32(0.5 * float(sleeve_height))

    local = p - sc
    h = local @ vec
    radial = local - np.outer(h, vec)
    r = np.linalg.norm(radial, axis=1).astype(np.float32)

    # 1. Sub-sleeve clearance cylinder: r <= drill_clearance_mm for h < -half_h.
    d_below = np.maximum(r - np.float32(drill_clearance_mm), h + half_h)

    # 2. Stepped sleeve bore + occlusal entry cylinder (h >= -half_h).
    upper_bottom = -half_h + np.float32(stopper_height)
    d_bore_lower = np.maximum(r - np.float32(stopper_inner_radius), -half_h - h)
    d_bore_upper = np.maximum(r - np.float32(inner_radius), upper_bottom - h)
    d_bore = np.minimum(d_bore_lower, d_bore_upper)

    return np.minimum(d_below, d_bore).astype(np.float32)


def _local_box_slices(
    box_min: np.ndarray,
    box_max: np.ndarray,
    origin: np.ndarray,
    spacing: np.ndarray,
    shape: tuple[int, int, int],
) -> tuple[slice, slice, slice]:
    lo = np.floor((box_min - origin) / spacing).astype(int)
    hi = np.ceil((box_max - origin) / spacing).astype(int) + 1
    lo = np.clip(lo, 0, np.asarray(shape) - 1)
    hi = np.clip(hi, lo + 1, np.asarray(shape))
    return slice(int(lo[0]), int(hi[0])), slice(int(lo[1]), int(hi[1])), slice(int(lo[2]), int(hi[2]))


def apply_sleeve_axial_support(
    guide_sdf: np.ndarray,
    origin: np.ndarray,
    spacing: np.ndarray,
    sites: list[dict],
    global_spec: dict,
    points: np.ndarray,
    labels: np.ndarray,
    blockout_sdf: np.ndarray | None = None,
    scan_mesh=None,
    gap: float = DEFAULT_CLEARANCE_GAP,
    support_mode: str = DEFAULT_SUPPORT_MODE,
    strut_angle_deg: float = DEFAULT_STRUT_ANGLE_DEG,
    blend_radius: float = DEFAULT_BLEND_RADIUS,
    drill_clearance_mm: float = DEFAULT_DRILL_CLEARANCE_MM,
    rib_thickness_mm: float = DEFAULT_RIB_THICKNESS_MM,
    rib_depth_mm: float = DEFAULT_RIB_DEPTH_MM,
    strut_radius_mm: float = DEFAULT_STRUT_RADIUS_MM,
    pad_radius_mm: float = DEFAULT_PAD_RADIUS_MM,
    pad_thickness_mm: float = DEFAULT_PAD_THICKNESS_MM,
    buccal_spline: np.ndarray | None = None,
    lingual_spline: np.ndarray | None = None,
    occlusal_loop_metadata: list[dict] | None = None,
) -> tuple[np.ndarray, dict]:
    """Add axial support structures under each sleeve to ``guide_sdf``.

    When ``support_mode == "none"``, returns ``guide_sdf`` untouched so the
    baseline guide output is reproduced bit-for-bit.
    """
    validate_support_params(
        support_mode=support_mode,
        strut_angle_deg=strut_angle_deg,
        blend_radius=blend_radius,
        drill_clearance_mm=drill_clearance_mm,
    )

    if support_mode == "none" or not sites:
        return guide_sdf, {
            "support_mode": support_mode,
            "strut_angle_deg": float(strut_angle_deg),
            "blend_radius": float(blend_radius),
            "drill_clearance_mm": float(drill_clearance_mm),
            "sleeves": [],
            "support_sdf": None,
        }

    shape = guide_sdf.shape
    orig = np.asarray(origin, dtype=np.float64)
    step = np.asarray(spacing, dtype=np.float64)
    support_sdf = np.full(shape, np.float32(1e3), dtype=np.float32)

    sleeve_records = []
    site_geoms = [_site_geometry(site, global_spec) for site in sites]

    arch_centerline = None
    arch_tangents = None
    if buccal_spline is not None and lingual_spline is not None:
        from PlanarOcclusalLoops import _compute_smooth_arch_centerline

        arch_centerline, arch_tangents = _compute_smooth_arch_centerline(buccal_spline, lingual_spline)

    for idx, geom in enumerate(site_geoms):
        arch_tang = None
        if arch_centerline is not None and arch_tangents is not None:
            c_idx = int(np.argmin(np.linalg.norm(arch_centerline - geom["sleeve_center"], axis=1)))
            arch_tang = arch_tangents[c_idx]

        anchors = find_neighboring_occlusal_anchors(
            geom["sleeve_center"],
            geom["axis"],
            points,
            labels,
            arch_tangent=arch_tang,
            occlusal_loop_metadata=occlusal_loop_metadata,
            blockout_sdf=blockout_sdf,
            origin=orig,
            spacing=step,
        )
        record = {
            "site_index": idx,
            "site_id": geom["site_id"],
            "sleeve_center": geom["sleeve_center"],
            "axis": geom["axis"],
            "height": geom["height"],
            "outer_radius": geom["outer_radius"],
            "inner_radius": geom["inner_radius"],
            "stopper_inner_radius": geom["stopper_inner_radius"],
            "stopper_height": geom["stopper_height"],
            "anchors": [],
            "members": [],
        }

        if not anchors:
            sleeve_records.append(record)
            continue

        # Local bounding box covering this sleeve, all its rest pads, and blend margin.
        key_pts = [
            geom["sleeve_center"] - geom["axis"] * (geom["half_h"] + drill_clearance_mm),
            geom["sleeve_center"] + geom["axis"] * (geom["half_h"] + 1.0),
        ]
        for anc in anchors:
            key_pts.append(anc["occlusal_anchor"])
            key_pts.append(anc["occlusal_anchor"] + geom["axis"] * (float(gap) + float(pad_thickness_mm)))
        key_arr = np.asarray(key_pts, dtype=np.float64)
        margin = max(float(pad_radius_mm), float(rib_depth_mm), float(geom["outer_radius"])) + float(blend_radius) + 2.5
        sx, sy, sz = _local_box_slices(
            np.min(key_arr, axis=0) - margin,
            np.max(key_arr, axis=0) + margin,
            orig,
            step,
            shape,
        )

        xs = orig[0] + np.arange(sx.start, sx.stop) * step[0]
        ys = orig[1] + np.arange(sy.start, sy.stop) * step[1]
        zs = orig[2] + np.arange(sz.start, sz.stop) * step[2]
        xv, yv, zv = np.meshgrid(xs, ys, zs, indexing="ij")
        sub_shape = xv.shape
        sub_pts = np.column_stack([xv.ravel(), yv.ravel(), zv.ravel()]).astype(np.float32)
        blockout_sub = blockout_sdf[sx, sy, sz].ravel() if blockout_sdf is not None else None

        site_support = np.full(len(sub_pts), np.float32(1e3), dtype=np.float32)

        for anc in anchors:
            pad_sdf = build_occlusal_rest_pad_sdf(
                sub_pts,
                blockout_sub,
                anc["occlusal_anchor"],
                geom["axis"],
                gap=gap,
                pad_radius=pad_radius_mm,
                pad_thickness=pad_thickness_mm,
            )

            if support_mode == "ribs":
                member_sdf, member_info = build_vertical_rib_sdf(
                    sub_pts,
                    geom["sleeve_center"],
                    geom["axis"],
                    geom["outer_radius"],
                    geom["height"],
                    anc["occlusal_anchor"],
                    gap=gap,
                    pad_thickness=pad_thickness_mm,
                    rib_thickness=rib_thickness_mm,
                    rib_depth=rib_depth_mm,
                    blockout_sdf=blockout_sdf,
                    origin=orig,
                    spacing=step,
                )
            else:
                member_sdf, member_info = build_inclined_strut_sdf(
                    sub_pts,
                    geom["sleeve_center"],
                    geom["axis"],
                    geom["outer_radius"],
                    geom["height"],
                    anc["occlusal_anchor"],
                    gap=gap,
                    pad_thickness=pad_thickness_mm,
                    strut_angle_deg=strut_angle_deg,
                    strut_radius=strut_radius_mm,
                    blockout_sdf=blockout_sdf,
                    origin=orig,
                    spacing=step,
                )

            branch_sdf = smin_poly(member_sdf, pad_sdf, k=blend_radius)
            site_support = smin_poly(site_support, branch_sdf, k=blend_radius)

            pad_center = anc["occlusal_anchor"] + geom["axis"] * (float(gap) + 0.5 * float(pad_thickness_mm))
            record["anchors"].append(
                {
                    "label": anc["label"],
                    "occlusal_anchor": anc["occlusal_anchor"],
                    "pad_center": pad_center,
                    "horizontal_dist": anc["horizontal_dist"],
                }
            )
            member_info["tooth_label"] = anc["label"]
            member_info["pad_center"] = pad_center
            record["members"].append(member_info)

        support_sdf[sx, sy, sz] = np.minimum(support_sdf[sx, sy, sz], site_support.reshape(sub_shape))
        sleeve_records.append(record)

    # Refine block-out SDF with exact scan distances near the new support surfaces
    # so zero-intrusion clipping guarantees scan SDF >= 0 at every guide vertex.
    blockout_for_clip = blockout_sdf
    if blockout_sdf is not None:
        if scan_mesh is not None:
            from ScanBlockoutHeightfield import _implicit_distances, _mesh_sign

            blockout_for_clip = blockout_sdf.copy()
            near_support = (
                (support_sdf <= np.float32(blend_radius + 0.8))
                & (blockout_sdf >= np.float32(-0.8))
                & (blockout_sdf <= np.float32(1.0))
            )
            if np.any(near_support):
                surface = scan_mesh.triangulate()
                sign = _mesh_sign(surface)
                ijk = np.argwhere(near_support)
                query_pts = orig[None, :] + ijk * step[None, :]
                exact_scan = _implicit_distances(surface, query_pts, sign).astype(np.float32)
                blockout_for_clip[near_support] = np.minimum(blockout_for_clip[near_support], exact_scan)

        support_sdf = np.maximum(support_sdf, np.float32(gap) - blockout_for_clip)

    # Smooth-min union of axial supports with the guide SDF (no sharp notches).
    updated_sdf = smin_poly(guide_sdf, support_sdf, k=blend_radius)

    # Strictly enforce zero scan intrusion after smooth union.
    if blockout_for_clip is not None:
        updated_sdf = np.maximum(updated_sdf, np.float32(gap) - blockout_for_clip)

    # Strictly enforce drill-path clearance below every sleeve opening and inside the stepped bore.
    for geom in site_geoms:
        r_pad = max(float(drill_clearance_mm), float(geom["outer_radius"])) + float(blend_radius) + 2.0
        p_lo = geom["sleeve_center"] - geom["axis"] * (geom["half_h"] + 25.0)
        p_hi = geom["sleeve_center"] + geom["axis"] * (geom["half_h"] + 15.0)
        pts_box = np.vstack([p_lo, p_hi])
        sx, sy, sz = _local_box_slices(
            np.min(pts_box, axis=0) - r_pad,
            np.max(pts_box, axis=0) + r_pad,
            orig,
            step,
            shape,
        )
        xs = orig[0] + np.arange(sx.start, sx.stop) * step[0]
        ys = orig[1] + np.arange(sy.start, sy.stop) * step[1]
        zs = orig[2] + np.arange(sz.start, sz.stop) * step[2]
        xv, yv, zv = np.meshgrid(xs, ys, zs, indexing="ij")
        sub_pts = np.column_stack([xv.ravel(), yv.ravel(), zv.ravel()]).astype(np.float32)
        excl = build_drill_clearance_sdf(
            sub_pts,
            geom["sleeve_center"],
            geom["axis"],
            geom["height"],
            drill_clearance_mm=drill_clearance_mm,
            inner_radius=geom["inner_radius"],
            stopper_inner_radius=geom["stopper_inner_radius"],
            stopper_height=geom["stopper_height"],
        ).reshape(xv.shape)
        updated_sdf[sx, sy, sz] = np.maximum(updated_sdf[sx, sy, sz], -excl)

    return updated_sdf, {
        "support_mode": support_mode,
        "strut_angle_deg": float(strut_angle_deg),
        "blend_radius": float(blend_radius),
        "drill_clearance_mm": float(drill_clearance_mm),
        "sleeves": sleeve_records,
        "support_sdf": support_sdf,
    }
