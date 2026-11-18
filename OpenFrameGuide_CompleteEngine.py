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

    def compute_backbone_sdf(self, sites, global_spec):
        log("正在提取 AI 分牙點雲的真實骨架路徑與防穿透套筒表面連接點...")
        b_pts, l_pts, occ_loops, term_loops = self.extract_skeletons()
        
        # 1. 主幹保留頰側與舌側核心大動脈 (高密度採樣)
        buccal_spline = pv.Spline(b_pts, n_points=1500)
        lingual_spline = pv.Spline(l_pts, n_points=1200)
        backbone_segments = [buccal_spline.points, lingual_spline.points]
        
        # 2. 跨咬合面橫樑與末端迴路歸入分支桁架 (Struts)，享有 smin 平滑導圓角
        strut_segments = []
        for loop in occ_loops:
            strut_segments.append(pv.Spline(loop, n_points=250).points)
        for t_loop in term_loops:
            strut_segments.append(pv.Spline(t_loop, n_points=250).points)
            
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
            outer_d = spec.get("outer_diameter", 4.0)
            radius_outer = (outer_d / 2.0) - 0.2
            
            sleeve_actual_center = pt + vec * (offset + height / 2.0)
            all_sleeve_centers.append(sleeve_actual_center)
            
            b_idx = buccal_spline.find_closest_point(sleeve_actual_center)
            l_idx = lingual_spline.find_closest_point(sleeve_actual_center)
            
            # 頰側空間大：配置 V 型雙分支（近心與遠心展開 ±120 點距）以抵抗側向扭力
            b_indices = [
                max(0, b_idx - spread_offset),
                min(len(buccal_spline.points) - 1, b_idx + spread_offset)
            ]
            # 舌側空間窄：配置單分支以避免口底干涉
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
            
        combined_backbone_pts = np.vstack(backbone_segments).astype(np.float32)
        combined_strut_pts = np.vstack(strut_segments).astype(np.float32) if len(strut_segments) > 0 else None
        
        # 3. 建立邊界與 Voxel Grid (保持 4.5mm 窄帶優化)
        all_bounds_pts = np.vstack([combined_backbone_pts, np.array(all_sleeve_centers, dtype=np.float32)]) if len(all_sleeve_centers) > 0 else combined_backbone_pts
        pad = 4.5
        min_b = np.min(all_bounds_pts, axis=0) - pad
        max_b = np.max(all_bounds_pts, axis=0) + pad
        
        nx = int(np.ceil((max_b[0] - min_b[0]) / self.voxel_size))
        ny = int(np.ceil((max_b[1] - min_b[1]) / self.voxel_size))
        nz = int(np.ceil((max_b[2] - min_b[2]) / self.voxel_size))
        
        log(f"正在建構全局一體成型純數學 SDF 空間格子 (Voxel Grid: {nx} x {ny} x {nz})...")
        
        x = np.linspace(min_b[0], max_b[0], nx, dtype=np.float32)
        y = np.linspace(min_b[1], max_b[1], ny, dtype=np.float32)
        z = np.linspace(min_b[2], max_b[2], nz, dtype=np.float32)
        xv, yv, zv = np.meshgrid(x, y, z, indexing='ij')
        grid_pts = np.column_stack([xv.ravel(), yv.ravel(), zv.ravel()])
        
        # 4. 骨架基礎 SDF 與連接臂 smin 平滑聯集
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
            
        log("正在透過 Marching Cubes 萃取一體成型 SDF 等值面網格...")
        grid = pv.ImageData()
        grid.dimensions = np.array([nx, ny, nz])
        grid.origin = min_b
        grid.spacing = [
            float((max_b[0] - min_b[0]) / max(nx - 1, 1)),
            float((max_b[1] - min_b[1]) / max(ny - 1, 1)),
            float((max_b[2] - min_b[2]) / max(nz - 1, 1))
        ]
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
    require_input_file(pts_path, "點雲檔 (--pts)", "請在專案根目錄執行，或改傳存在的 --pts。")
    require_input_file(
        json_path,
        "套筒參數檔 (--json)",
        "缺少此檔時不會再略過套筒、以無植牙套筒的方式繼續。",
    )
    require_input_file(
        stl_path,
        "口掃網格 (--stl)",
        "請改傳存在的 --stl。此檔只供視窗顯示，不會從導板減去。",
    )

    log("=== 開始執行 Open Frame 一體成型 SDF 導板生成引擎 ===")
    
    log(f"載入套筒參數設定檔: {json_path}")
    with open(json_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    global_spec = config["sleeve_standard_spec"]
    sites = config["implant_sites"]
    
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
    parser.add_argument("--pts", type=str, default="data/upper_mod.pts")
    parser.add_argument("--json", type=str, default="data/upper_mod_sleeve_params.json")
    parser.add_argument("--stl", type=str, default="data/upper_mod.stl")
    args = parser.parse_args()
    
    main(args.pts, args.json, args.stl)
