import numpy as np
import pyvista as pv
import json
import os
import argparse
import time
from scipy import ndimage
from scipy.spatial import KDTree

from PlanarOcclusalLoops import _resample_polyline, build_planar_occlusal_loops
from SleeveAxialSupport import (
    DEFAULT_BLEND_RADIUS,
    DEFAULT_DRILL_CLEARANCE_MM,
    DEFAULT_STRUT_ANGLE_DEG,
    DEFAULT_SUPPORT_MODE,
    VALID_SUPPORT_MODES,
    apply_sleeve_axial_support,
    validate_support_params,
)

DEFAULT_CLEARANCE_GAP = 0.12
DEFAULT_WALL_THICKNESS = 3.0


def build_shell_band_sdf(blockout_sdf, gap=DEFAULT_CLEARANCE_GAP, wall_thickness=DEFAULT_WALL_THICKNESS):
    """Build a uniform-thickness shell band SDF on the undercut block-out SDF.

    Inner surface sits at offset ``gap`` (default 0.12 mm) outside the block-out
    surface; outer surface sits at ``gap + wall_thickness`` (default 3.12 mm).
    Negative values lie strictly inside the shell band.
    """
    if wall_thickness <= 0:
        raise ValueError("wall_thickness 必須大於 0。")
    if gap < 0:
        raise ValueError("gap 必須大於或等於 0。")
    d = np.asarray(blockout_sdf, dtype=np.float32)
    c = np.float32(gap)
    outer = np.float32(gap + wall_thickness)
    return np.maximum(c - d, d - outer)


def _signed_edt_from_occupancy(occupied, spacing):
    """Half-voxel-centered 3D Euclidean signed distance transform (inside negative)."""
    step = np.broadcast_to(np.asarray(spacing, dtype=np.float64), (3,))
    inside = np.asarray(occupied, dtype=bool)
    dist_in = ndimage.distance_transform_edt(inside, sampling=step)
    dist_out = ndimage.distance_transform_edt(~inside, sampling=step)
    half_step = 0.5 * float(np.min(step))
    return np.where(inside, -(dist_in - half_step), dist_out - half_step).astype(np.float32)


def evaluate_blockout_sdf_on_grid(
    grid_pts,
    shape,
    spacing,
    blockout_npz=None,
    scan_mesh=None,
    insertion=None,
    pts_points=None,
    pts_labels=None,
    pts_name="",
    ray_spacing=0.2,
):
    """Evaluate a 3D Euclidean undercut block-out SDF on the guide voxel grid.

    Supports:
    - 3D voxel block-out ``.npz`` (from ``ScanUndercutBlockout.py --method legacy``)
    - 2D heightfield block-out ``.npz`` (from ``ScanUndercutBlockout.py --method heightfield``)
    - On-the-fly heightfield block-out from ``scan_mesh`` + ``insertion`` (or auto-estimated
      from ``pts_points`` / ``pts_labels``) without modifying the block-out modules.
    """
    from ScanBlockoutHeightfield import (
        _bilinear,
        apply_conservative_height,
        cast_heightfield,
        default_conservative_radius,
    )
    from ScanUndercutBlockout import estimate_insertion_direction

    if blockout_npz is not None:
        with np.load(blockout_npz) as data:
            values = data["values"]
            axes = np.asarray(data["axes"], dtype=np.float64)
            if values.ndim == 3:
                origin_b = np.asarray(data["origin"], dtype=np.float64)
                spacing_b = np.asarray(data["spacing"], dtype=np.float64)
                local_idx = ((np.asarray(grid_pts, dtype=np.float64) - origin_b) @ axes) / spacing_b
                sampled = ndimage.map_coordinates(
                    values.astype(np.float32, copy=False),
                    local_idx.T,
                    order=1,
                    mode="nearest",
                )
                return sampled.reshape(shape).astype(np.float32)
            if values.ndim == 2:
                height = np.asarray(values, dtype=np.float64)
                u0 = float(data["u0"])
                v0 = float(data["v0"])
                rs = float(data["ray_spacing"])
                blockout_gap = float(data["blockout_gap"]) if "blockout_gap" in data else 0.0
                local = np.asarray(grid_pts, dtype=np.float64) @ axes
                hs = _bilinear(height, u0, v0, rs, local[:, 0], local[:, 1])
                occupied = (np.isfinite(hs) & (local[:, 2] >= hs - blockout_gap)).reshape(shape)
                return _signed_edt_from_occupancy(occupied, spacing)
            raise ValueError(f"不支援的 blockout .npz 維度: {values.ndim}")

    if scan_mesh is None:
        raise ValueError("需要提供 blockout_npz 或 scan_mesh 才能計算倒凹填補殼層。")

    if insertion is None:
        if pts_points is None or pts_labels is None:
            raise ValueError("未提供就位方向時，需要分牙點雲以自動估計就位方向。")
        insertion = estimate_insertion_direction(pts_points, pts_labels, source_name=pts_name)

    surface = scan_mesh.triangulate() if not isinstance(scan_mesh, pv.PolyData) else scan_mesh.triangulate()
    plain_h, u0, v0, rs, axes = cast_heightfield(surface, insertion, ray_spacing=ray_spacing, padding=0.4)
    height = apply_conservative_height(
        plain_h,
        rs,
        radius_mm=default_conservative_radius(rs),
        draft_deg=0.0,
    )
    local = np.asarray(grid_pts, dtype=np.float64) @ axes
    hs = _bilinear(height, u0, v0, rs, local[:, 0], local[:, 1])
    occupied = (np.isfinite(hs) & (local[:, 2] >= hs)).reshape(shape)
    return _signed_edt_from_occupancy(occupied, spacing)


def _project_points_to_sdf_level(
    points,
    sdf_vol,
    grad_xyz,
    origin,
    spacing,
    target_value,
    iters=6,
    is_curve=False,
    max_inward_shift=0.0,
    max_outward_shift=2.5,
    smooth_sigma=15.0,
):
    """Project 3D points along the SDF gradient onto ``sdf == target_value``.

    When ``is_curve=True``, projection is restricted to the plane perpendicular
    to the local curve tangent and inward pull across edentulous gaps is clamped
    (``max_inward_shift``) so the backbone never tears toward adjacent teeth or
    dives onto the buccal gingiva.
    """
    p0 = np.asarray(points, dtype=np.float64)
    p = p0.copy()
    orig = np.asarray(origin, dtype=np.float64)
    step = np.asarray(spacing, dtype=np.float64)
    gx, gy, gz = grad_xyz

    tangents = None
    if is_curve and len(p0) >= 3:
        t = np.zeros_like(p0)
        t[1:-1] = p0[2:] - p0[:-2]
        t[0] = p0[1] - p0[0]
        t[-1] = p0[-1] - p0[-2]
        t_norm = np.linalg.norm(t, axis=1, keepdims=True)
        tangents = np.where(t_norm > 1e-8, t / np.maximum(t_norm, 1e-8), 0.0)

    for _ in range(iters):
        idx = ((p - orig) / step).T
        val = ndimage.map_coordinates(sdf_vol, idx, order=1, mode="nearest")
        g = np.column_stack(
            [
                ndimage.map_coordinates(gx, idx, order=1, mode="nearest"),
                ndimage.map_coordinates(gy, idx, order=1, mode="nearest"),
                ndimage.map_coordinates(gz, idx, order=1, mode="nearest"),
            ]
        )
        if tangents is not None:
            g = g - np.sum(g * tangents, axis=1, keepdims=True) * tangents
        g_norm = np.linalg.norm(g, axis=1, keepdims=True)
        valid = g_norm[:, 0] > 1e-6
        if not np.any(valid):
            break
        unit_g = np.zeros_like(g)
        unit_g[valid] = g[valid] / g_norm[valid]
        delta = val - target_value  # > 0 means pull inward (-unit_g); < 0 means push outward (+unit_g)
        p[valid] -= delta[valid, None] * unit_g[valid]

        if is_curve:
            disp = p - p0
            signed_shift = np.sum(disp * unit_g, axis=1)
            clamped_shift = np.clip(signed_shift, -float(max_inward_shift), float(max_outward_shift))
            excess = signed_shift - clamped_shift
            p[valid] -= excess[valid, None] * unit_g[valid]

    if is_curve and smooth_sigma > 0.0 and len(p) >= 5:
        p = ndimage.gaussian_filter1d(p, sigma=float(smooth_sigma), axis=0, mode="nearest")
    return p.astype(np.float32)

def log(msg):
    t = time.strftime("%H:%M:%S", time.localtime())
    print(f"[{t}] {msg}", flush=True)

def require_input_file(path, role, hint):
    if not os.path.isfile(path):
        raise SystemExit(f"錯誤：找不到{role}: {path}\n{hint}")

class MacroBackboneSDFEngine:
    """
    基於 AI 分牙點雲的真實骨架路徑提取引擎（自動整合套筒連接路徑）
    """
    def __init__(self, point_cloud_path, voxel_size=0.3):
        log(f"載入 AI 分牙點雲資料源: {point_cloud_path}")
        try:
            data = np.loadtxt(point_cloud_path, delimiter=None)
        except ValueError:
            data = np.loadtxt(point_cloud_path, delimiter=',')
            
        self.point_cloud_path = point_cloud_path
        self.points = data[:, :3]
        self.labels = data[:, 3]
        self.voxel_size = voxel_size  # 補上這行屬性賦值
        
        crown_mask = self.labels != -1.0
        self.crown_points = self.points[crown_mask]
        
        min_bound = np.min(self.crown_points[:, :2], axis=0)
        max_bound = np.max(self.crown_points[:, :2], axis=0)
        self.arch_center = (min_bound + max_bound) / 2.0
        
        filename = os.path.basename(point_cloud_path).lower()
        self.is_upper = False if ('lower' in filename or 'mandible' in filename) else True

    def _project_to_tooth_surface(self, pts, tooth_points):
        tooth_kdtree = KDTree(tooth_points)
        projected_pts = []
        for pt in pts:
            dist, idx = tooth_kdtree.query(pt)
            projected_pts.append(tooth_points[idx])
        return np.array(projected_pts)

    def extract_skeletons(self):
        valid_labels = sorted([int(l) for l in np.unique(self.labels) if l != -1.0])
        raw_tooth_list = []

        for label in valid_labels:
            mask = self.labels == float(label)
            tooth_pts = self.points[mask]
            if len(tooth_pts) < 10:
                continue
            center_3d = np.mean(tooth_pts, axis=0)
            ray_dir = center_3d[:2] - self.arch_center
            angle = np.arctan2(ray_dir[1], ray_dir[0])
            raw_tooth_list.append({
                "label": label, "mask": mask, "points": tooth_pts, "center": center_3d, "raw_angle": angle
            })

        if len(raw_tooth_list) < 2:
            raise ValueError("有效分牙數量不足，無法建構完整的牙弓骨架。")

        raw_tooth_list.sort(key=lambda t: t["raw_angle"])
        max_gap = 0
        cut_angle = 0
        n = len(raw_tooth_list)
        
        for i in range(n):
            a1 = raw_tooth_list[i]["raw_angle"]
            a2 = raw_tooth_list[0]["raw_angle"] + 2 * np.pi if i == n - 1 else raw_tooth_list[i+1]["raw_angle"]
            gap = a2 - a1
            if gap > max_gap:
                max_gap = gap
                cut_angle = a1 + gap / 2.0

        for t in raw_tooth_list:
            t["angle"] = (t["raw_angle"] - cut_angle) % (2 * np.pi)

        sorted_teeth = sorted(raw_tooth_list, key=lambda t: t["angle"])
        ordered_centers = np.array([t["center"][:2] for t in sorted_teeth])
        
        buccal_points, lingual_points, surface_occ_loops = [], [], []

        for i, t in enumerate(sorted_teeth):
            tooth_pts = t["points"]
            tooth_xy = tooth_pts[:, :2]
            center_xy = t["center"][:2]
            
            if i == 0:
                tangent = ordered_centers[1] - ordered_centers[0]
            elif i == len(ordered_centers) - 1:
                tangent = ordered_centers[-1] - ordered_centers[-2]
            else:
                tangent = ordered_centers[i+1] - ordered_centers[i-1]
                
            tangent /= (np.linalg.norm(tangent) + 1e-6)
            normal = np.array([-tangent[1], tangent[0]])
            if np.dot(normal, center_xy - self.arch_center) < 0:
                normal = -normal
                
            projections = np.dot(tooth_xy - center_xy, normal)
            pt_b_xy = center_xy + normal * np.max(projections)
            pt_l_xy = center_xy + normal * np.min(projections)
            
            kdtree_t = KDTree(tooth_xy)
            pt_b = tooth_pts[kdtree_t.query(pt_b_xy)[1]]
            pt_l = tooth_pts[kdtree_t.query(pt_l_xy)[1]]
            
            tooth_to_pts = tooth_pts[:, :2] - center_xy
            distances_along_tangent = np.dot(tooth_to_pts, tangent)
            slice_mask = np.abs(distances_along_tangent) < 1.5
            slice_pts = tooth_pts[slice_mask] if np.sum(slice_mask) > 5 else tooth_pts
            
            z_vals = slice_pts[:, 2]
            pt_o = slice_pts[np.argmin(z_vals)] if self.is_upper else slice_pts[np.argmax(z_vals)]
            
            t["buccal"] = pt_b
            t["lingual"] = pt_l
            t["occlusal"] = pt_o
            
            buccal_points.append(pt_b)
            lingual_points.append(pt_l)
            
            raw_loop_pts = np.array([pt_l, pt_o, pt_b])
            temp_spline = pv.Spline(raw_loop_pts, n_points=15)
            clinging_loop = self._project_to_tooth_surface(temp_spline.points, tooth_pts)
            surface_occ_loops.append(clinging_loop)

        surface_terminal_loops = []
        if len(sorted_teeth) >= 2:
            term_left = sorted_teeth[0]
            term_right = sorted_teeth[-1]

            for term, neighbor_t in [(term_left, sorted_teeth[1]), (term_right, sorted_teeth[-2])]:
                if "lingual" not in term or "buccal" not in term:
                    continue
                distal_dir = term["center"][:2] - neighbor_t["center"][:2]
                distal_dir /= (np.linalg.norm(distal_dir) + 1e-6)
                
                tooth_xy = term["points"][:, :2]
                distal_projs = np.dot(tooth_xy - term["center"][:2], distal_dir)
                pt_distal = term["points"][np.argmax(distal_projs)]
                
                raw_term_loop = np.array([term["lingual"], pt_distal, term["buccal"]])
                temp_term_spline = pv.Spline(raw_term_loop, n_points=15)
                clinging_term_loop = self._project_to_tooth_surface(temp_term_spline.points, term["points"])
                surface_terminal_loops.append(clinging_term_loop)

        return np.array(buccal_points), np.array(lingual_points), surface_occ_loops, surface_terminal_loops

    @staticmethod
    def _smin_poly(sdf_a, sdf_b, k=0.8):
        """C1 連續多項式平滑聯集，消除連接臂與套筒交界處之銳角應力集中"""
        k_f32 = np.float32(k)
        h = np.maximum(k_f32 - np.abs(sdf_a - sdf_b), np.float32(0.0)) / k_f32
        return np.minimum(sdf_a, sdf_b) - h * h * k_f32 * np.float32(0.25)

    @staticmethod
    def _smax_poly(sdf_a, sdf_b, k=0.6):
        """C1 連續多項式平滑交集（smooth max），用於骨架帶與等厚殼層交集形成 D 形剖面"""
        k_f32 = np.float32(k)
        h = np.maximum(k_f32 - np.abs(sdf_a - sdf_b), np.float32(0.0)) / k_f32
        return np.maximum(sdf_a, sdf_b) + h * h * k_f32 * np.float32(0.25)

    def compute_backbone_sdf(
        self,
        sites,
        global_spec,
        scan_mesh=None,
        blockout_npz=None,
        insertion=None,
        gap=DEFAULT_CLEARANCE_GAP,
        wall_thickness=DEFAULT_WALL_THICKNESS,
        band_radius=2.3,
        loop_band_radius=2.1,
        smax_k=0.6,
        support_mode=DEFAULT_SUPPORT_MODE,
        strut_angle_deg=DEFAULT_STRUT_ANGLE_DEG,
        support_blend_radius=DEFAULT_BLEND_RADIUS,
        drill_clearance_mm=DEFAULT_DRILL_CLEARANCE_MM,
        planar_occlusal_loops=True,
        return_volume=False,
    ):
        validate_support_params(
            support_mode=support_mode,
            strut_angle_deg=strut_angle_deg,
            blend_radius=support_blend_radius,
            drill_clearance_mm=drill_clearance_mm,
        )
        log("正在提取 AI 分牙點雲的真實骨架路徑與防穿透套筒表面連接點...")
        b_pts, l_pts, occ_loops, term_loops = self.extract_skeletons()
        
        # 1. 主幹保留頰側與舌側核心大動脈 (高密度採樣)
        buccal_spline = pv.Spline(b_pts, n_points=1500)
        lingual_spline = pv.Spline(l_pts, n_points=1200)
        backbone_segments = [buccal_spline.points, lingual_spline.points]
        
        # 2. 跨咬合面橫樑與末端迴路 (貼附牙弓) 與套筒連接臂分開收集
        occ_loop_segments = [pv.Spline(loop, n_points=250).points for loop in occ_loops]
        term_loop_segments = [pv.Spline(t_loop, n_points=250).points for t_loop in term_loops]
        arch_loop_segments = occ_loop_segments + term_loop_segments

        use_shell_band = (blockout_npz is not None) or (scan_mesh is not None)
        all_sleeve_centers = []
        spread_offset = 60  # 放大張開距離，使頰側 V 型雙分支清晰可見

        for site in sites:
            pt = np.array(site["platform_center"], dtype=float)
            vec = np.array(site["insertion_vector"], dtype=float)
            vec = vec / (np.linalg.norm(vec) + 1e-6)
            spec = global_spec.copy()
            spec.update(site)
            offset = spec.get("platform_offset", 3.0)
            height = spec.get("height", 5.0)
            all_sleeve_centers.append(pt + vec * (offset + height / 2.0))

        # 3. 建立邊界與 Voxel Grid (納入跨咬合面橫樑，確保覆蓋 c + t_wall 等厚殼層且不裁頂)
        combined_backbone_pts = np.vstack(backbone_segments).astype(np.float32)
        bounds_chunks = [combined_backbone_pts]
        if len(arch_loop_segments) > 0:
            bounds_chunks.append(np.vstack(arch_loop_segments).astype(np.float32))
        if len(all_sleeve_centers) > 0:
            bounds_chunks.append(np.array(all_sleeve_centers, dtype=np.float32))
        all_bounds_pts = np.vstack(bounds_chunks)
        pad = max(4.5, float(gap + wall_thickness + 1.8)) if use_shell_band else 4.5
        min_b = np.min(all_bounds_pts, axis=0) - pad
        max_b = np.max(all_bounds_pts, axis=0) + pad
        
        nx = int(np.ceil((max_b[0] - min_b[0]) / self.voxel_size))
        ny = int(np.ceil((max_b[1] - min_b[1]) / self.voxel_size))
        nz = int(np.ceil((max_b[2] - min_b[2]) / self.voxel_size))
        
        log(f"正在建構全局一體成型純數學 SDF 空間格子 (Voxel Grid: {nx} x {ny} x {nz})...")
        
        x = np.linspace(min_b[0], max_b[0], nx, dtype=np.float32)
        y = np.linspace(min_b[1], max_b[1], ny, dtype=np.float32)
        z = np.linspace(min_b[2], max_b[2], nz, dtype=np.float32)
        spacing = [
            float((max_b[0] - min_b[0]) / max(nx - 1, 1)),
            float((max_b[1] - min_b[1]) / max(ny - 1, 1)),
            float((max_b[2] - min_b[2]) / max(nz - 1, 1)),
        ]
        xv, yv, zv = np.meshgrid(x, y, z, indexing='ij')
        grid_pts = np.column_stack([xv.ravel(), yv.ravel(), zv.ravel()])

        blockout_sdf = None
        shell_sdf = None
        buccal_pts_used = buccal_spline.points.astype(np.float32)
        lingual_pts_used = lingual_spline.points.astype(np.float32)
        occlusal_loop_metadata = None

        if use_shell_band:
            log(f"正在建構倒凹填補等厚殼層帶 (c={gap:.2f} mm, t_wall={wall_thickness:.2f} mm) 與 D 形剖面平滑交集...")
            blockout_sdf = evaluate_blockout_sdf_on_grid(
                grid_pts,
                (nx, ny, nz),
                spacing,
                blockout_npz=blockout_npz,
                scan_mesh=scan_mesh,
                insertion=insertion,
                pts_points=self.points,
                pts_labels=self.labels,
                pts_name=self.point_cloud_path,
            )
            grad_xyz = np.gradient(blockout_sdf, spacing[0], spacing[1], spacing[2])
            target_level = float(gap) + 0.35 * float(wall_thickness)
            buccal_pts_used = _project_points_to_sdf_level(
                buccal_spline.points, blockout_sdf, grad_xyz, min_b, spacing, target_level, is_curve=True
            )
            lingual_pts_used = _project_points_to_sdf_level(
                lingual_spline.points, blockout_sdf, grad_xyz, min_b, spacing, target_level, is_curve=True
            )
            combined_backbone_pts = np.vstack([buccal_pts_used, lingual_pts_used]).astype(np.float32)

            skeleton_kdtree = KDTree(combined_backbone_pts)
            distances, _ = skeleton_kdtree.query(grid_pts, workers=-1)
            distances_3d = distances.astype(np.float32).reshape((nx, ny, nz))
            skeleton_band_sdf = distances_3d - np.float32(band_radius)

            if len(arch_loop_segments) > 0:
                if planar_occlusal_loops:
                    if insertion is not None:
                        occ_axis = -np.asarray(insertion, dtype=np.float64)
                    else:
                        from ScanUndercutBlockout import estimate_insertion_direction

                        occ_axis = -np.asarray(
                            estimate_insertion_direction(
                                self.points, self.labels, source_name=self.point_cloud_path
                            ),
                            dtype=np.float64,
                        )
                    planar_loops, occlusal_loop_metadata = build_planar_occlusal_loops(
                        self.points,
                        self.labels,
                        buccal_pts_used,
                        lingual_pts_used,
                        occ_axis=occ_axis,
                        blockout_sdf=blockout_sdf,
                        origin=min_b,
                        spacing=spacing,
                        target_level=target_level,
                    )
                    loop_chunks = [
                        _resample_polyline(lp, n_out=250).astype(np.float32) for lp in planar_loops
                    ]
                    for seg in term_loop_segments:
                        loop_chunks.append(
                            _project_points_to_sdf_level(
                                seg, blockout_sdf, grad_xyz, min_b, spacing, target_level, is_curve=True, smooth_sigma=1.5
                            )
                        )
                    projected_loops = np.vstack(loop_chunks) if loop_chunks else np.empty((0, 3), dtype=np.float32)
                else:
                    projected_loops = np.vstack(
                        [
                            _project_points_to_sdf_level(
                                seg, blockout_sdf, grad_xyz, min_b, spacing, target_level, is_curve=True, smooth_sigma=1.5
                            )
                            for seg in arch_loop_segments
                        ]
                    )
                if len(projected_loops) > 0:
                    loop_dists, _ = KDTree(projected_loops).query(grid_pts, workers=-1)
                    loop_band_sdf = (loop_dists.astype(np.float32) - np.float32(loop_band_radius)).reshape((nx, ny, nz))
                    skeleton_band_sdf = self._smin_poly(skeleton_band_sdf, loop_band_sdf, k=0.6)

            if scan_mesh is not None:
                from ScanBlockoutHeightfield import _implicit_distances, _mesh_sign

                surface = scan_mesh.triangulate()
                sign = _mesh_sign(surface)
                inner_band = (skeleton_band_sdf <= np.float32(0.8)) & (blockout_sdf >= np.float32(-0.8)) & (blockout_sdf <= np.float32(1.0))
                if np.any(inner_band):
                    exact_scan = _implicit_distances(surface, grid_pts[inner_band.ravel()], sign).astype(np.float32)
                    blockout_sdf[inner_band] = np.minimum(blockout_sdf[inner_band], exact_scan)

            shell_sdf = build_shell_band_sdf(blockout_sdf, gap=gap, wall_thickness=wall_thickness)
            global_sdf = self._smax_poly(shell_sdf, skeleton_band_sdf, k=smax_k)

            # 缺牙跨距平滑橋接龍骨：在有牙區完全包覆於 D 形殼層內，在缺牙區以等徑 t_wall 連續跨越
            bridge_radius = np.float32(wall_thickness * 0.5)
            bridge_sdf = np.maximum(distances_3d - bridge_radius, np.float32(gap) - blockout_sdf)
            global_sdf = self._smin_poly(global_sdf, bridge_sdf, k=1.5)

            # 套筒三腳架連接臂：連向投影後的主幹，與 D 形骨架聯集並裁切至間隙外（避免穿透口掃）
            buccal_ref = pv.PolyData(buccal_pts_used)
            lingual_ref = pv.PolyData(lingual_pts_used)
            tripod_segments = []
            for site in sites:
                pt = np.array(site["platform_center"], dtype=float)
                vec = np.array(site["insertion_vector"], dtype=float)
                vec = vec / (np.linalg.norm(vec) + 1e-6)
                spec = global_spec.copy()
                spec.update(site)
                offset = spec.get("platform_offset", 3.0)
                height = spec.get("height", 5.0)
                outer_d = spec.get("outer_diameter", 4.0)
                radius_outer = (outer_d / 2.0) - 0.2
                sleeve_actual_center = pt + vec * (offset + height / 2.0)

                b_idx = buccal_ref.find_closest_point(sleeve_actual_center)
                l_idx = lingual_ref.find_closest_point(sleeve_actual_center)
                if support_mode != "none":
                    # 啟用近遠心軸向支撐時，頰側與舌側改為 1+1 對稱單支架（四向十字結構）
                    b_indices = [b_idx]
                    l_indices = [l_idx]
                else:
                    b_indices = [
                        max(0, b_idx - spread_offset),
                        min(len(buccal_pts_used) - 1, b_idx + spread_offset),
                    ]
                    l_indices = [l_idx]

                for idx in b_indices:
                    b_pt = buccal_pts_used[idx]
                    dir_to_b = b_pt - sleeve_actual_center
                    dir_radial = dir_to_b - np.dot(dir_to_b, vec) * vec
                    norm_b = np.linalg.norm(dir_radial)
                    if norm_b > 1e-6:
                        dir_radial /= norm_b
                    sleeve_surface_b = sleeve_actual_center + dir_radial * radius_outer
                    tripod_segments.append(pv.Spline(np.array([sleeve_surface_b, b_pt]), n_points=200).points)

                for idx in l_indices:
                    l_pt = lingual_pts_used[idx]
                    dir_to_l = l_pt - sleeve_actual_center
                    dir_radial = dir_to_l - np.dot(dir_to_l, vec) * vec
                    norm_l = np.linalg.norm(dir_radial)
                    if norm_l > 1e-6:
                        dir_radial /= norm_l
                    sleeve_surface_l = sleeve_actual_center + dir_radial * radius_outer
                    tripod_segments.append(pv.Spline(np.array([sleeve_surface_l, l_pt]), n_points=200).points)

            if len(tripod_segments) > 0:
                tripod_pts = np.vstack(tripod_segments).astype(np.float32)
                tripod_dists, _ = KDTree(tripod_pts).query(grid_pts, workers=-1)
                tripod_sdf = (tripod_dists.astype(np.float32) - np.float32(1.0)).reshape((nx, ny, nz))
                global_sdf = self._smin_poly(global_sdf, tripod_sdf, k=0.6)

            # 確保 smin 平滑融合後內表面仍嚴格維持於間隙 c 外（零穿透口掃）
            global_sdf = np.maximum(global_sdf, np.float32(gap) - blockout_sdf)
        else:
            # 原始無口掃模式：保持舊有圓管骨架與連接臂邏輯
            if planar_occlusal_loops:
                occ_axis = np.array([0.0, 0.0, -1.0 if self.is_upper else 1.0], dtype=np.float64)
                planar_loops, occlusal_loop_metadata = build_planar_occlusal_loops(
                    self.points,
                    self.labels,
                    buccal_spline.points,
                    lingual_spline.points,
                    occ_axis=occ_axis,
                    blockout_sdf=None,
                )
                strut_segments = [
                    _resample_polyline(lp, n_out=250).astype(np.float32) for lp in planar_loops
                ] + list(term_loop_segments)
            else:
                strut_segments = list(arch_loop_segments)
            for site in sites:
                pt = np.array(site["platform_center"], dtype=float)
                vec = np.array(site["insertion_vector"], dtype=float)
                vec = vec / (np.linalg.norm(vec) + 1e-6)
                spec = global_spec.copy()
                spec.update(site)
                offset = spec.get("platform_offset", 3.0)
                height = spec.get("height", 5.0)
                outer_d = spec.get("outer_diameter", 4.0)
                radius_outer = (outer_d / 2.0) - 0.2
                sleeve_actual_center = pt + vec * (offset + height / 2.0)

                b_idx = buccal_spline.find_closest_point(sleeve_actual_center)
                l_idx = lingual_spline.find_closest_point(sleeve_actual_center)
                if support_mode != "none":
                    b_indices = [b_idx]
                    l_indices = [l_idx]
                else:
                    b_indices = [
                        max(0, b_idx - spread_offset),
                        min(len(buccal_spline.points) - 1, b_idx + spread_offset),
                    ]
                    l_indices = [l_idx]

                for idx in b_indices:
                    b_pt = buccal_spline.points[idx]
                    dir_to_b = b_pt - sleeve_actual_center
                    dir_radial = dir_to_b - np.dot(dir_to_b, vec) * vec
                    norm_b = np.linalg.norm(dir_radial)
                    if norm_b > 1e-6:
                        dir_radial /= norm_b
                    sleeve_surface_b = sleeve_actual_center + dir_radial * radius_outer
                    strut_segments.append(pv.Spline(np.array([sleeve_surface_b, b_pt]), n_points=200).points)

                for idx in l_indices:
                    l_pt = lingual_spline.points[idx]
                    dir_to_l = l_pt - sleeve_actual_center
                    dir_radial = dir_to_l - np.dot(dir_to_l, vec) * vec
                    norm_l = np.linalg.norm(dir_radial)
                    if norm_l > 1e-6:
                        dir_radial /= norm_l
                    sleeve_surface_l = sleeve_actual_center + dir_radial * radius_outer
                    strut_segments.append(pv.Spline(np.array([sleeve_surface_l, l_pt]), n_points=200).points)

            combined_strut_pts = np.vstack(strut_segments).astype(np.float32) if len(strut_segments) > 0 else None
            radius = np.float32(0.75)
            skeleton_kdtree = KDTree(combined_backbone_pts)
            distances, _ = skeleton_kdtree.query(grid_pts, workers=-1)
            global_sdf = (distances.astype(np.float32) - radius).reshape((nx, ny, nz))

            if combined_strut_pts is not None:
                strut_kdtree = KDTree(combined_strut_pts)
                strut_dists, _ = strut_kdtree.query(grid_pts, workers=-1)
                strut_sdf = (strut_dists.astype(np.float32) - radius).reshape((nx, ny, nz))
                global_sdf = self._smin_poly(global_sdf, strut_sdf, k=0.6)
        
        # 5. 套筒實體 smin 聯集與階梯內孔差集 (保護止檔階)
        for site in sites:
            pt = np.array(site["platform_center"], dtype=np.float32)
            vec = np.array(site["insertion_vector"], dtype=np.float32)
            vec = vec / (np.linalg.norm(vec) + np.float32(1e-6))
            
            spec = global_spec.copy()
            spec.update(site)
            offset = np.float32(spec.get("platform_offset", 3.0))
            height = np.float32(spec.get("height", 5.0))
            outer_d = np.float32(spec.get("outer_diameter", 4.0))
            inner_d = np.float32(spec.get("inner_diameter", 2.3))
            has_stopper = spec.get("has_stopper", True)
            stopper_inner_d = np.float32(spec.get("stopper_inner_diameter", 2.0)) if has_stopper else inner_d
            stopper_h = np.float32(spec.get("stopper_height", 2.0))
            
            sleeve_actual_center = pt + vec * (offset + height / np.float32(2.0))
            local_pts = grid_pts - sleeve_actual_center
            
            h_coords = np.dot(local_pts, vec)
            proj_vectors = local_pts - np.outer(h_coords, vec)
            r_coords = np.linalg.norm(proj_vectors, axis=1).astype(np.float32)
            
            half_h = height / np.float32(2.0)
            radius_1 = outer_d / np.float32(2.0)
            radius_upper = inner_d / np.float32(2.0)
            radius_lower = stopper_inner_d / np.float32(2.0)
            upper_bottom_limit = -half_h + stopper_h
            
            sdf_body = np.maximum(r_coords - radius_1, np.maximum(h_coords - half_h, -h_coords - half_h)).reshape((nx, ny, nz))
            
            sdf_hole_lower = np.maximum(r_coords - radius_lower, np.maximum(h_coords - (half_h + 0.5), -h_coords - (half_h + 0.5)))
            sdf_hole_upper = np.maximum(r_coords - radius_upper, np.maximum(h_coords - (half_h + 0.5), -(h_coords - upper_bottom_limit)))
            sdf_stepped_hole = np.minimum(sdf_hole_lower, sdf_hole_upper).reshape((nx, ny, nz))
            
            global_sdf = self._smin_poly(global_sdf, sdf_body, k=0.8)
            global_sdf = np.maximum(global_sdf, -sdf_stepped_hole)

        support_info = None
        if support_mode != "none":
            log(
                f"正在建構套筒軸向支撐 (support_mode={support_mode}, "
                f"strut_angle={strut_angle_deg:.1f}°, blend={support_blend_radius:.2f} mm, "
                f"drill_clearance={drill_clearance_mm:.2f} mm)..."
            )
            global_sdf, support_info = apply_sleeve_axial_support(
                global_sdf,
                origin=min_b,
                spacing=spacing,
                sites=sites,
                global_spec=global_spec,
                points=self.points,
                labels=self.labels,
                blockout_sdf=blockout_sdf,
                scan_mesh=scan_mesh,
                gap=gap,
                support_mode=support_mode,
                strut_angle_deg=strut_angle_deg,
                blend_radius=support_blend_radius,
                drill_clearance_mm=drill_clearance_mm,
                buccal_spline=buccal_pts_used,
                lingual_spline=lingual_pts_used,
                occlusal_loop_metadata=occlusal_loop_metadata,
            )

        log("正在透過 Marching Cubes 萃取一體成型 SDF 等值面網格...")
        grid = pv.ImageData()
        grid.dimensions = np.array([nx, ny, nz])
        grid.origin = min_b
        grid.spacing = spacing
        grid.point_data["values"] = global_sdf.ravel(order='F')
        
        contour = grid.contour([0.0], scalars="values", method='marching_cubes')
        if return_volume:
            return contour, {
                "guide_sdf": global_sdf,
                "blockout_sdf": blockout_sdf,
                "shell_sdf": shell_sdf,
                "origin": np.asarray(min_b, dtype=np.float64),
                "spacing": np.asarray(spacing, dtype=np.float64),
                "buccal_spline": buccal_pts_used,
                "lingual_spline": lingual_pts_used,
                "raw_buccal_spline": buccal_spline.points.astype(np.float32),
                "raw_lingual_spline": lingual_spline.points.astype(np.float32),
                "gap": float(gap),
                "wall_thickness": float(wall_thickness),
                "support_mode": support_mode,
                "buccal_lingual_struts": "1+1" if support_mode != "none" else "2+1",
                "planar_occlusal_loops": bool(planar_occlusal_loops),
                "occlusal_loop_metadata": occlusal_loop_metadata,
                "support_info": support_info,
            }
        return contour
def build_sdf_sleeve_grid(center, vector, spec, voxel_size=0.3, grid_range=15.0):
    """
    建構具備止檔階與精準端面對齊的 SDF 模擬套筒
    """
    c = np.array(center, dtype=float)
    v = np.array(vector, dtype=float)
    v = v / (np.linalg.norm(v) + 1e-6)
    
    offset = spec.get("platform_offset", 3.0)
    height = spec.get("height", 5.0)
    
    outer_d = spec.get("outer_diameter", 4.0)
    inner_d = spec.get("inner_diameter", 2.3)
    has_stopper = spec.get("has_stopper", True)
    stopper_inner_d = spec.get("stopper_inner_diameter", 2.0) if has_stopper else inner_d
    stopper_h = spec.get("stopper_height", 2.0)
    
    x = np.linspace(-grid_range, grid_range, int(2 * grid_range / voxel_size) + 1)
    y = np.linspace(-grid_range, grid_range, int(2 * grid_range / voxel_size) + 1)
    z = np.linspace(-grid_range, grid_range, int(2 * grid_range / voxel_size) + 1)
    nx, ny, nz = len(x), len(y), len(z)
    
    xv, yv, zv = np.meshgrid(x, y, z, indexing='ij')
    pts_coords = np.column_stack([xv.ravel(), yv.ravel(), zv.ravel()])
        
    radius_1 = outer_d / 2.0
    radius_upper = inner_d / 2.0
    radius_lower = stopper_inner_d / 2.0
    
    r_dist = np.sqrt(pts_coords[:, 0]**2 + pts_coords[:, 2]**2)
    y_coords = pts_coords[:, 1]
    half_h = height / 2.0
    
    sdf_body = np.maximum(r_dist - radius_1, np.maximum(y_coords - half_h, -y_coords - half_h))
    sdf_hole_lower = np.maximum(r_dist - radius_lower, np.maximum(y_coords - (half_h + 0.1), -y_coords - (half_h + 0.1)))
    upper_bottom_limit = -half_h + stopper_h
    sdf_hole_upper = np.maximum(r_dist - radius_upper, np.maximum(y_coords - (half_h + 0.1), -(y_coords - upper_bottom_limit)))
    
    sdf_step1 = np.maximum(sdf_body, -sdf_hole_lower)
    sdf_final = np.maximum(sdf_step1, -sdf_hole_upper)

    grid = pv.ImageData()
    grid.dimensions = np.array([nx, ny, nz])
    grid.origin = [-grid_range, -grid_range, -grid_range]
    grid.spacing = [voxel_size, voxel_size, voxel_size]
    grid.point_data["SDF_Value"] = sdf_final.astype(np.float32)
    
    contour = grid.contour([0.0], scalars="SDF_Value")
    
    default_dir = np.array([0.0, 1.0, 0.0])
    axis = np.cross(default_dir, v)
    axis_norm = np.linalg.norm(axis)
    
    if axis_norm > 1e-6:
        axis = axis / axis_norm
        angle = np.degrees(np.arccos(np.clip(np.dot(default_dir, v), -1.0, 1.0)))
        contour.rotate_vector(axis, angle, inplace=True)
    elif np.dot(default_dir, v) < 0:
        contour.rotate_x(180, inplace=True)
        
    sleeve_center = c + v * (offset + height / 2.0)
    contour.translate(sleeve_center, inplace=True)
    
    return contour


def main(
    pts_path,
    json_path,
    stl_path,
    blockout_npz=None,
    gap=DEFAULT_CLEARANCE_GAP,
    wall_thickness=DEFAULT_WALL_THICKNESS,
    support_mode=DEFAULT_SUPPORT_MODE,
    strut_angle_deg=DEFAULT_STRUT_ANGLE_DEG,
    support_blend_radius=DEFAULT_BLEND_RADIUS,
    drill_clearance_mm=DEFAULT_DRILL_CLEARANCE_MM,
    planar_occlusal_loops=True,
    out_stl=None,
    no_show=False,
):
    require_input_file(pts_path, "點雲檔 (--pts)", "請在專案根目錄執行，或改傳存在的 --pts。")
    require_input_file(
        json_path,
        "套筒參數檔 (--json)",
        "缺少此檔時不會再略過套筒、以無植牙套筒的方式繼續。",
    )
    require_input_file(
        stl_path,
        "口掃網格 (--stl)",
        "請改傳存在的 --stl。",
    )
    if blockout_npz is not None:
        require_input_file(blockout_npz, "倒凹填補檔 (--blockout-npz)", "請先以 ScanUndercutBlockout.py 產出 .npz 或省略此參數。")

    log("=== 開始執行 Open Frame 一體成型 SDF 導板生成引擎 ===")
    
    log(f"載入套筒參數設定檔: {json_path}")
    with open(json_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    global_spec = config["sleeve_standard_spec"]
    sites = config["implant_sites"]

    dental_mesh = pv.read(stl_path)
    backbone_engine = MacroBackboneSDFEngine(pts_path, voxel_size=0.3)
    integrated_guide_mesh = backbone_engine.compute_backbone_sdf(
        sites,
        global_spec,
        scan_mesh=dental_mesh,
        blockout_npz=blockout_npz,
        gap=gap,
        wall_thickness=wall_thickness,
        support_mode=support_mode,
        strut_angle_deg=strut_angle_deg,
        support_blend_radius=support_blend_radius,
        drill_clearance_mm=drill_clearance_mm,
        planar_occlusal_loops=planar_occlusal_loops,
    )

    if out_stl:
        integrated_guide_mesh.save(out_stl)
        log(f"已寫入導板網格: {out_stl}")

    if no_show:
        log("=== Open Frame 一體成型 SDF 導板生成完畢 ===")
        return

    plotter = pv.Plotter()
    plotter.set_background('slate_gray')
    plotter.add_mesh(dental_mesh, color='white', opacity=0.25, label="Water-tight Dental Model")
    
    with open(pts_path, 'r', encoding='utf-8', errors='ignore') as f:
        first_line = f.readline()
    data = np.loadtxt(pts_path, delimiter=',' if ',' in first_line else None)
    plotter.add_mesh(pv.PolyData(data[:, :3]), color='lightgray', point_size=3, render_points_as_spheres=True, opacity=0.15)
    
    for site in sites:
        pt = site["platform_center"]
        plotter.add_mesh(pv.PolyData(np.array([pt])), color='magenta', point_size=8, render_points_as_spheres=True)

    plotter.add_mesh(integrated_guide_mesh, color='orange', opacity=0.9, label="Integrated Open Frame Surgical Guide (D-Profile Shell)")

    plotter.add_legend()
    log("=== Open Frame 一體成型 SDF 導板生成完畢 ===")
    plotter.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Open Frame Guide Connected SDF Engine")
    parser.add_argument("--pts", type=str, default="data/upper_mod.pts")
    parser.add_argument("--json", type=str, default="data/upper_mod_sleeve_params.json")
    parser.add_argument("--stl", type=str, default="data/upper_mod.stl")
    parser.add_argument("--blockout-npz", type=str, default=None, help="ScanUndercutBlockout.py 產出的倒凹填補 .npz（省略時自動計算）")
    parser.add_argument("--gap", type=float, default=DEFAULT_CLEARANCE_GAP, help="內表面間隙 c（毫米），預設 0.12")
    parser.add_argument("--wall-thickness", type=float, default=DEFAULT_WALL_THICKNESS, help="殼層壁厚 t_wall（毫米），預設 3.0")
    parser.add_argument(
        "--support-mode",
        type=str,
        choices=VALID_SUPPORT_MODES,
        default=DEFAULT_SUPPORT_MODE,
        help="套筒軸向支撐模式：none / ribs / struts（預設 none）",
    )
    parser.add_argument(
        "--strut-angle-deg",
        type=float,
        default=DEFAULT_STRUT_ANGLE_DEG,
        help="struts 模式斜撐傾角（度，30-45），預設 40",
    )
    parser.add_argument(
        "--support-blend-radius",
        type=float,
        default=DEFAULT_BLEND_RADIUS,
        help="支撐與導板平滑聯集半徑（毫米），預設 0.5",
    )
    parser.add_argument(
        "--drill-clearance",
        type=float,
        default=DEFAULT_DRILL_CLEARANCE_MM,
        help="套筒下方沿植體軸向之鑽針安全間隙（毫米），預設 2.0",
    )
    parser.add_argument(
        "--legacy-occlusal-loops",
        action="store_true",
        help="停用垂直咬合面正交平面跨咬合環，改回舊版三特徵點自由 Spline",
    )
    parser.add_argument("--out-stl", type=str, default=None, help="另存導板網格 STL 路徑")
    parser.add_argument("--no-show", action="store_true", help="不開啟互動視窗")
    args = parser.parse_args()
    
    main(
        args.pts,
        args.json,
        args.stl,
        blockout_npz=args.blockout_npz,
        gap=args.gap,
        wall_thickness=args.wall_thickness,
        support_mode=args.support_mode,
        strut_angle_deg=args.strut_angle_deg,
        support_blend_radius=args.support_blend_radius,
        drill_clearance_mm=args.drill_clearance,
        planar_occlusal_loops=not args.legacy_occlusal_loops,
        out_stl=args.out_stl,
        no_show=args.no_show,
    )
