import numpy as np
import pyvista as pv
import os
import argparse
import json
import time
from scipy.spatial import KDTree

def log(msg):
    t = time.strftime("%H:%M:%S", time.localtime())
    print(f"[{t}] {msg}", flush=True)

class MacroBackboneSolidSweeper:
    """
    階段三實體斷面掃掠器：將高精度貼面骨架路徑轉化為 3D 立體網格實體
    """
    def __init__(self, point_cloud_path):
        log(f"載入 AI 分牙點雲資料源: {point_cloud_path}")
        try:
            data = np.loadtxt(point_cloud_path, delimiter=None)
        except ValueError:
            data = np.loadtxt(point_cloud_path, delimiter=',')
            
        self.points = data[:, :3]
        self.labels = data[:, 3]
        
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

    def generate_solid_mesh_elements(self):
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


class SleeveIntegrationHandler:
    """
    植牙導引套筒整合處理器：支援獨立參數覆蓋與內部物理止檔設計
    """
    def __init__(self, json_path):
        log(f"載入套筒參數設定檔: {json_path}")
        if os.path.exists(json_path):
            with open(json_path, 'r', encoding='utf-8') as f:
                self.config = json.load(f)
            self.spec = self.config["sleeve_standard_spec"]
            self.sites = self.config["implant_sites"]
        else:
            log(f"警告：找不到套筒參數檔 {json_path}，將使用預設參數。")
            self.spec = {"inner_diameter": 2.3, "outer_diameter": 4.0, "height": 5.0, "platform_offset": 3.0, "has_stopper": False}
            self.sites = []

    def generate_sleeves_meshes(self):
        all_housings = []
        all_lumens = []
        centers = []
        active_specs = []

        for site in self.sites:
            pt = np.array(site["platform_center"])
            vec = np.array(site["insertion_vector"])
            vec = vec / (np.linalg.norm(vec) + 1e-6)
            
            centers.append(pt)
            
            site_spec = self.spec.copy()
            site_spec.update(site)
            active_specs.append(site_spec)
            
            offset = site_spec.get("platform_offset", 3.0)
            height = site_spec.get("height", 5.0)
            inner_d = site_spec.get("inner_diameter", 2.3)
            outer_d = site_spec.get("outer_diameter", 4.0)
            
            has_stopper = site_spec.get("has_stopper", False)
            stopper_id = site_spec.get("stopper_inner_diameter", 2.0)
            stopper_h = site_spec.get("stopper_height", 2.0)
            
            sleeve_bottom = pt + vec * offset
            sleeve_top = sleeve_bottom + vec * height
            mid_center = (sleeve_bottom + sleeve_top) / 2.0
            
            outer_cyl = pv.Cylinder(
                center=mid_center,
                direction=vec,
                radius=outer_d / 2.0,
                height=height,
                resolution=32
            )
            all_housings.append(outer_cyl)
            
            site_lumens = []
            if has_stopper and stopper_h < height:
                h_lower = stopper_h
                center_lower = sleeve_bottom + vec * (h_lower / 2.0)
                lumen_lower = pv.Cylinder(
                    center=center_lower,
                    direction=vec,
                    radius=stopper_id / 2.0,
                    height=h_lower * 1.05,
                    resolution=32
                )
                
                h_upper = height - stopper_h
                center_upper = sleeve_bottom + vec * stopper_h + vec * (h_upper / 2.0)
                lumen_upper = pv.Cylinder(
                    center=center_upper,
                    direction=vec,
                    radius=inner_d / 2.0,
                    height=h_upper * 1.05,
                    resolution=32
                )
                site_lumens.extend([lumen_lower, lumen_upper])
            else:
                drill_lumen = pv.Cylinder(
                    center=mid_center,
                    direction=vec,
                    radius=inner_d / 2.0,
                    height=height * 1.2,
                    resolution=32
                )
                site_lumens.append(drill_lumen)
                
            all_lumens.append(site_lumens)
            
        return all_housings, all_lumens, np.array(centers), active_specs


def generate_sleeve_connection_struts(sleeve_centers, sleeve_specs, buccal_spline, lingual_spline, sleeve_vectors):
    """
    修正版：直接從套筒實際中心出發連接至龍骨，並適度放大管徑以確保與套筒外壁完美融合無間隙
    """
    strut_tubes = []
    
    for i, center in enumerate(sleeve_centers):
        spec = sleeve_specs[i]
        vec = np.array(sleeve_vectors[i])
        vec = vec / (np.linalg.norm(vec) + 1e-6)
        
        offset = spec.get("platform_offset", 3.0)
        height = spec.get("height", 5.0)
        
        # 精準計算該套筒在空間中的三維幾何中心點 (Platform Center 沿著插植向量抬升 offset + half height)
        sleeve_actual_center = center + vec * (offset + height / 2.0)
        
        # 尋找頰側與舌側龍骨上的最近點
        b_idx = buccal_spline.find_closest_point(sleeve_actual_center)
        b_pt = buccal_spline.points[b_idx]
        
        l_idx = lingual_spline.find_closest_point(sleeve_actual_center)
        l_pt = lingual_spline.points[l_idx]
        
        # 直接以套筒實際中心為起點連至龍骨最近點
        # 半徑設為 1.0，讓連接臂直接「嵌入」套筒外壁內部，徹底消除間隙
        strut_b = pv.Spline(np.array([sleeve_actual_center, b_pt]), n_points=10).tube(radius=1.0)
        strut_l = pv.Spline(np.array([sleeve_actual_center, l_pt]), n_points=10).tube(radius=1.0)
        
        strut_tubes.extend([strut_b, strut_l])
        
    return strut_tubes

def verify_solid_sweeping_with_sleeves(pts_path, json_path, stl_path):
    sweeper = MacroBackboneSolidSweeper(pts_path)
    b_pts, l_pts, occ_loops, term_loops = sweeper.generate_solid_mesh_elements()
    
    sleeve_handler = SleeveIntegrationHandler(json_path)
    sleeve_housings, sleeve_lumens_list, sleeve_centers, active_specs = sleeve_handler.generate_sleeves_meshes()
    
    plotter = pv.Plotter()
    plotter.set_background('slate_gray')
    
    # 1. 載入原始 AI 點雲 (半透明背景)
    with open(pts_path, 'r', encoding='utf-8', errors='ignore') as f:
        first_line = f.readline()
    data = np.loadtxt(pts_path, delimiter=',' if ',' in first_line else None)
    plotter.add_mesh(pv.PolyData(data[:, :3]), color='lightgray', point_size=3, render_points_as_spheres=True, opacity=0.15)
    
    # 2. 載入水密口掃模型 (若存在)
    if os.path.exists(stl_path):
        dental_mesh = pv.read(stl_path)
        plotter.add_mesh(dental_mesh, color='white', opacity=0.3, label="Water-tight Dental Model")
    
    # 3. 建立骨架 spline 與實體化管狀網格
    buccal_spline = pv.Spline(b_pts, n_points=100)
    lingual_spline = pv.Spline(l_pts, n_points=100)
    
    buccal_tube = buccal_spline.tube(radius=0.8)
    lingual_tube = lingual_spline.tube(radius=0.8)
    
    plotter.add_mesh(buccal_tube, color='red', label="Buccal Solid Tube")
    plotter.add_mesh(lingual_tube, color='blue', label="Lingual Solid Tube")

    for loop in occ_loops:
        loop_spline = pv.Spline(loop, n_points=20)
        loop_tube = loop_spline.tube(radius=0.6)
        plotter.add_mesh(loop_tube, color='yellow')
        
    for t_loop in term_loops:
        t_spline = pv.Spline(t_loop, n_points=20)
        t_tube = t_spline.tube(radius=0.9)
        plotter.add_mesh(t_tube, color='lime', label="Terminal Solid Loops")

   # 4. 自動生成套筒與主幹龍骨之間的連接實體 (Connector Struts - 修正抬升高度版)
    if len(sleeve_centers) > 0:
        sleeve_vectors = [np.array(site["insertion_vector"]) for site in sleeve_handler.sites]
        strut_tubes = generate_sleeve_connection_struts(sleeve_centers, active_specs, buccal_spline, lingual_spline, sleeve_vectors)
        for idx, strut in enumerate(strut_tubes):
            plotter.add_mesh(strut, color='orange', label="Sleeve Connection Struts" if idx == 0 else "")

    # 5. 渲染整合後的植牙套筒外環與物理止檔內部通道
    if len(sleeve_centers) > 0:
        plotter.add_mesh(pv.PolyData(sleeve_centers), color='magenta', point_size=12, render_points_as_spheres=True, label="Implant Platform Centers")
        for idx, (sh, lumens) in enumerate(zip(sleeve_housings, sleeve_lumens_list)):
            plotter.add_mesh(sh, color='cyan', opacity=0.75, label="Sleeve Housing" if idx == 0 else "")
            for lumen_mesh in lumens:
                plotter.add_mesh(lumen_mesh, color='yellow', opacity=0.5)

    plotter.add_legend()
    log("=== 階段三實體掃掠、套筒整合與自動連接實體生成驗證就緒 ===")
    plotter.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 3: Solid Sweeping, Sleeve Integration & Connection Struts")
    parser.add_argument("--pts", type=str, default=r"F:\AI\OpenedFrameSurgicalGuide\data\upper_mod.pts")
    parser.add_argument("--json", type=str, default=r"F:\AI\OpenedFrameSurgicalGuide\data\upper_mod_sleeve_params.json")
    parser.add_argument("--stl", type=str, default=r"F:\AI\OpenedFrameSurgicalGuide\data\upper_mod.stl")
    args = parser.parse_args()
    
    verify_solid_sweeping_with_sleeves(args.pts, args.json, args.stl)