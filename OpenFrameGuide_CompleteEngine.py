import numpy as np
import pyvista as pv
import json
import os
import argparse
import time
from scipy.spatial import KDTree

def log(msg):
    t = time.strftime("%H:%M:%S", time.localtime())
    print(f"[{t}] {msg}", flush=True)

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

    def compute_backbone_sdf(self, sites, global_spec):
        log("正在提取 AI 分牙點雲的真實骨架路徑與防穿透套筒表面連接點...")
        b_pts, l_pts, occ_loops, term_loops = self.extract_skeletons()
        
        all_segments = []
        buccal_spline = pv.Spline(b_pts, n_points=150)
        lingual_spline = pv.Spline(l_pts, n_points=100)
        
        all_segments.append(buccal_spline.points)
        all_segments.append(lingual_spline.points)
        for loop in occ_loops:
            all_segments.append(pv.Spline(loop, n_points=30).points)
        for t_loop in term_loops:
            all_segments.append(pv.Spline(t_loop, n_points=30).points)
            
        all_sleeve_centers = []
        for site in sites:
            pt = np.array(site["platform_center"], dtype=float)
            vec = np.array(site["insertion_vector"], dtype=float)
            vec = vec / (np.linalg.norm(vec) + 1e-6)
            
            spec = global_spec.copy()
            spec.update(site)
            offset = spec.get("platform_offset", 3.0)
            height = spec.get("height", 5.0)
            outer_d = spec.get("outer_diameter", 4.0)
            radius_outer = (outer_d / 2.0) + 0.1
            
            sleeve_actual_center = pt + vec * (offset + height / 2.0)
            all_sleeve_centers.append(sleeve_actual_center)
            
            b_idx = buccal_spline.find_closest_point(sleeve_actual_center)
            b_pt = buccal_spline.points[b_idx]
            l_idx = lingual_spline.find_closest_point(sleeve_actual_center)
            l_pt = lingual_spline.points[l_idx]
            
            dir_to_b = b_pt - sleeve_actual_center
            norm_b = np.linalg.norm(dir_to_b)
            if norm_b > 1e-6:
                dir_to_b /= norm_b
            sleeve_surface_b = sleeve_actual_center + dir_to_b * radius_outer
            
            dir_to_l = l_pt - sleeve_actual_center
            norm_l = np.linalg.norm(dir_to_l)
            if norm_l > 1e-6:
                dir_to_l /= norm_l
            sleeve_surface_l = sleeve_actual_center + dir_to_l * radius_outer
            
            all_segments.append(pv.Spline(np.array([sleeve_surface_b, b_pt]), n_points=20).points)
            all_segments.append(pv.Spline(np.array([sleeve_surface_l, l_pt]), n_points=20).points)
            
        combined_pts = np.vstack(all_segments)
        
        # 確保 Voxel 範圍完整包覆骨架與所有套筒
        all_bounds_pts = np.vstack([combined_pts, np.array(all_sleeve_centers)]) if len(all_sleeve_centers) > 0 else combined_pts
        min_b = np.min(all_bounds_pts, axis=0) - 15.0
        max_b = np.max(all_bounds_pts, axis=0) + 15.0
        
        nx = int(np.ceil((max_b[0] - min_b[0]) / self.voxel_size))
        ny = int(np.ceil((max_b[1] - min_b[1]) / self.voxel_size))
        nz = int(np.ceil((max_b[2] - min_b[2]) / self.voxel_size))
        
        log(f"正在建構全局一體成型純數學 SDF 空間格子 (Voxel Grid: {nx} x {ny} x {nz})...")
        
        x = np.linspace(min_b[0], max_b[0], nx)
        y = np.linspace(min_b[1], max_b[1], ny)
        z = np.linspace(min_b[2], max_b[2], nz)
        xv, yv, zv = np.meshgrid(x, y, z, indexing='ij')
        grid_pts = np.column_stack([xv.ravel(), yv.ravel(), zv.ravel()])
        
        # 1. 骨架與連接臂的基礎 SDF
        skeleton_kdtree = KDTree(combined_pts)
        distances, _ = skeleton_kdtree.query(grid_pts)
        radius = 0.75
        global_sdf = (distances - radius).reshape((nx, ny, nz))
        
        # 2. 直接以解析幾何方式計算每個套筒的 SDF，並在陣列中做 np.minimum 聯集
        for site in sites:
            pt = np.array(site["platform_center"], dtype=float)
            vec = np.array(site["insertion_vector"], dtype=float)
            vec = vec / (np.linalg.norm(vec) + 1e-6)
            
            spec = global_spec.copy()
            spec.update(site)
            offset = spec.get("platform_offset", 3.0)
            height = spec.get("height", 5.0)
            outer_d = spec.get("outer_diameter", 4.0)
            inner_d = spec.get("inner_diameter", 2.3)
            has_stopper = spec.get("has_stopper", True)
            stopper_inner_d = spec.get("stopper_inner_diameter", 2.0) if has_stopper else inner_d
            stopper_h = spec.get("stopper_height", 2.0)
            
            sleeve_actual_center = pt + vec * (offset + height / 2.0)
            local_pts = grid_pts - sleeve_actual_center
            
            # 將空間點投影到以植牙向量為主的局部座標系
            # 利用點積計算沿著插植向量的高度軸 (h_coord) 與垂直半徑軸 (r_coord)
            h_coords = np.dot(local_pts, vec)
            proj_vectors = local_pts - np.outer(h_coords, vec)
            r_coords = np.linalg.norm(proj_vectors, axis=1)
            
            half_h = height / 2.0
            radius_1 = outer_d / 2.0
            radius_upper = inner_d / 2.0
            radius_lower = stopper_inner_d / 2.0
            upper_bottom_limit = -half_h + stopper_h
            
            # 圓柱本體 SDF
            sdf_body = np.maximum(r_coords - radius_1, np.maximum(h_coords - half_h, -h_coords - half_h))
            
            # 內部通道孔洞 SDF
            sdf_hole_lower = np.maximum(r_coords - radius_lower, np.maximum(h_coords - (half_h + 0.1), -h_coords - (half_h + 0.1)))
            sdf_hole_upper = np.maximum(r_coords - radius_upper, np.maximum(h_coords - (half_h + 0.1), -(h_coords - upper_bottom_limit)))
            
            sdf_sleeve = np.maximum(sdf_body, -np.minimum(sdf_hole_lower, sdf_hole_upper))
            sleeve_field = sdf_sleeve.reshape((nx, ny, nz))
            
            # 核心純數學聯集 (Union)
            global_sdf = np.minimum(global_sdf, sleeve_field)
            
        log("正在透過 Marching Cubes 萃取一體成型 SDF 等值面網格...")
        grid = pv.ImageData()
        grid.dimensions = np.array([nx, ny, nz])
        grid.origin = min_b
        grid.spacing = [self.voxel_size, self.voxel_size, self.voxel_size]
        grid.point_data["values"] = global_sdf.ravel(order='F')
        
        contour = grid.contour([0.0], scalars="values", method='marching_cubes')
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


def main(pts_path, json_path, stl_path):
    log("=== 開始執行 Open Frame 一體成型 SDF 導板生成引擎 ===")
    
    log(f"載入套筒參數設定檔: {json_path}")
    if os.path.exists(json_path):
        with open(json_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        global_spec = config["sleeve_standard_spec"]
        sites = config["implant_sites"]
    else:
        global_spec = {"inner_diameter": 2.3, "outer_diameter": 4.0, "height": 5.0, "platform_offset": 3.0, "has_stopper": True}
        sites = []
    
    backbone_engine = MacroBackboneSDFEngine(pts_path, voxel_size=0.3)
    integrated_guide_mesh = backbone_engine.compute_backbone_sdf(sites, global_spec)
    
    plotter = pv.Plotter()
    plotter.set_background('slate_gray')
    
    if os.path.exists(stl_path):
        dental_mesh = pv.read(stl_path)
        plotter.add_mesh(dental_mesh, color='white', opacity=0.25, label="Water-tight Dental Model")
    
    with open(pts_path, 'r', encoding='utf-8', errors='ignore') as f:
        first_line = f.readline()
    data = np.loadtxt(pts_path, delimiter=',' if ',' in first_line else None)
    plotter.add_mesh(pv.PolyData(data[:, :3]), color='lightgray', point_size=3, render_points_as_spheres=True, opacity=0.15)
    
    for site in sites:
        pt = site["platform_center"]
        plotter.add_mesh(pv.PolyData(np.array([pt])), color='magenta', point_size=8, render_points_as_spheres=True)

    plotter.add_mesh(integrated_guide_mesh, color='orange', opacity=0.9, label="Integrated Open Frame Surgical Guide (SDF Union)")

    plotter.add_legend()
    log("=== Open Frame 一體成型 SDF 導板生成完畢 ===")
    plotter.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Open Frame Guide Connected SDF Engine")
    parser.add_argument("--pts", type=str, default=r"F:\AI\OpenedFrameSurgicalGuide\data\upper_mod.pts")
    parser.add_argument("--json", type=str, default=r"F:\AI\OpenedFrameSurgicalGuide\data\upper_mod_sleeve_params.json")
    parser.add_argument("--stl", type=str, default=r"F:\AI\OpenedFrameSurgicalGuide\data\upper_mod.stl")
    args = parser.parse_args()
    
    main(args.pts, args.json, args.stl)