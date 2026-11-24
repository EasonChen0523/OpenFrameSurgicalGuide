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

class MacroBackbonePathProjector:
    """
    階段二骨架路徑預處理器：導入「法線剖面投影法」，保證頰舌與切端特徵點嚴格構成垂直斷面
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

    def generate_surface_clinging_paths(self):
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
        
        buccal_points, lingual_points, occlusal_points, surface_occ_loops = [], [], [], []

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
            occlusal_points.append(pt_o)
            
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

        return np.array(buccal_points), np.array(lingual_points), np.array(occlusal_points), surface_occ_loops, surface_terminal_loops, sorted_teeth


class SleeveIntegrationHandler:
    """
    植牙導引套筒整合處理器：支援全域預設、獨立參數覆蓋（Per-site Override）與內部物理止檔設計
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

        for site in self.sites:
            pt = np.array(site["platform_center"])
            vec = np.array(site["insertion_vector"])
            vec = vec / (np.linalg.norm(vec) + 1e-6)
            
            centers.append(pt)
            
            # 結合全域規格與該站點的獨立參數覆蓋
            site_spec = self.spec.copy()
            site_spec.update(site)
            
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
            
            # 1. 建立外環幾何 (Housing)
            outer_cyl = pv.Cylinder(
                center=mid_center,
                direction=vec,
                radius=outer_d / 2.0,
                height=height,
                resolution=32
            )
            all_housings.append(outer_cyl)
            
            # 2. 建立內部鑽孔通道與物理止階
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
            
        return all_housings, all_lumens, np.array(centers)


def verify_paths_with_sleeves(pts_path, json_path, stl_path, export_path=None):
    projector = MacroBackbonePathProjector(pts_path)
    b_pts, l_pts, o_pts, occ_loops, term_loops, sorted_teeth = projector.generate_surface_clinging_paths()

    # 建立稠密 Spline
    buccal_spline = pv.Spline(b_pts, n_points=500)
    lingual_spline = pv.Spline(l_pts, n_points=500)

    # >>> 【新增實作區塊開始】：匯出 POC 骨架 Spline 路徑快取檔 <<<
    if export_path:
        os.makedirs(os.path.dirname(os.path.abspath(export_path)), exist_ok=True)
        export_data = {
            "buccal_spline_points": buccal_spline.points.astype(np.float32),
            "lingual_spline_points": lingual_spline.points.astype(np.float32),
            "occlusal_loops": np.array([pv.Spline(loop, n_points=25).points.astype(np.float32) for loop in occ_loops], dtype=object),
            "terminal_loops": np.array([pv.Spline(t_loop, n_points=25).points.astype(np.float32) for t_loop in term_loops], dtype=object),
            "buccal_feature_pts": b_pts.astype(np.float32),
            "lingual_feature_pts": l_pts.astype(np.float32),
            "occlusal_feature_pts": o_pts.astype(np.float32)
        }
        np.savez_compressed(export_path, **export_data)
        log(f"已成功匯出 POC 骨架 Spline 數據至快取檔案: {export_path}")
    # >>> 【新增實作區塊結束】 <<<

    sleeve_handler = SleeveIntegrationHandler(json_path)
    sleeve_housings, sleeve_lumens_list, sleeve_centers = sleeve_handler.generate_sleeves_meshes()
    
    plotter = pv.Plotter()
    plotter.set_background('slate_gray')
    
    # 載入 AI 點雲
    with open(pts_path, 'r', encoding='utf-8', errors='ignore') as f:
        first_line = f.readline()
    data = np.loadtxt(pts_path, delimiter=',' if ',' in first_line else None)
    plotter.add_mesh(pv.PolyData(data[:, :3]), color='lightgray', point_size=3, render_points_as_spheres=True, opacity=0.2, label="AI Crown Point Cloud")
    
    # 載入水密口掃模型 (若存在)
    if os.path.exists(stl_path):
        dental_mesh = pv.read(stl_path)
        plotter.add_mesh(dental_mesh, color='white', opacity=0.35, label="Water-tight Dental Model")
    
    # 繪製主幹龍骨
    buccal_spline = pv.Spline(b_pts, n_points=100)
    lingual_spline = pv.Spline(l_pts, n_points=100)
    plotter.add_mesh(buccal_spline, color='red', line_width=5, label="Buccal Backbone")
    plotter.add_mesh(lingual_spline, color='blue', line_width=5, label="Lingual Backbone")

    # 特徵點視覺化
    plotter.add_mesh(pv.PolyData(b_pts), color='magenta', point_size=8, render_points_as_spheres=True)
    plotter.add_mesh(pv.PolyData(l_pts), color='cyan', point_size=8, render_points_as_spheres=True)
    plotter.add_mesh(pv.PolyData(o_pts), color='orange', point_size=8, render_points_as_spheres=True)

    for loop in occ_loops:
        plotter.add_mesh(pv.Spline(loop, n_points=20), color='yellow', line_width=2, opacity=0.8)
        
    for t_loop in term_loops:
        plotter.add_mesh(pv.Spline(t_loop, n_points=20), color='lime', line_width=4, label="Terminal Loops")

    # 渲染整合後的植牙套筒外環與具備物理止檔的內部通道
    if len(sleeve_centers) > 0:
        plotter.add_mesh(pv.PolyData(sleeve_centers), color='red', point_size=12, render_points_as_spheres=True, label="Implant Platform Centers")
        for idx, (sh, lumens) in enumerate(zip(sleeve_housings, sleeve_lumens_list)):
            plotter.add_mesh(sh, color='cyan', opacity=0.75, label="Sleeve Housing" if idx == 0 else "")
            for lumen_mesh in lumens:
                plotter.add_mesh(lumen_mesh, color='yellow', opacity=0.5)

    plotter.add_legend()
    log("=== 完整 Open Frame Surgical Guide 結合物理止檔套筒驗證完成 ===")
    plotter.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 3: Sleeve Integrated Open Frame Surgical Guide with Stopper Verification")
    parser.add_argument("--pts", type=str, default=r"F:\AI\OpenedFrameSurgicalGuide\data\upper_mod.pts")
    parser.add_argument("--json", type=str, default=r"F:\AI\OpenedFrameSurgicalGuide\data\upper_mod_sleeve_params.json")
    parser.add_argument("--stl", type=str, default=r"F:\AI\OpenedFrameSurgicalGuide\data\upper_mod.stl")
    parser.add_argument("--export", type=str, default=r"F:\AI\OpenedFrameSurgicalGuide\data\arch_backbone_splines.npz", help="匯出骨架 Spline 路徑檔 (.npz)")
    args = parser.parse_args()
    
    verify_paths_with_sleeves(args.pts, args.json, args.stl, args.export)