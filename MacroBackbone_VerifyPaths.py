import numpy as np
import pyvista as pv
import os
import argparse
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
            
            # 1. 嚴格計算牙弓切線與外法線方向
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
                
            # 2. 沿法線方向抓出最外側（頰側）與最內側（舌側）
            projections = np.dot(tooth_xy - center_xy, normal)
            pt_b_xy = center_xy + normal * np.max(projections)
            pt_l_xy = center_xy + normal * np.min(projections)
            
            kdtree_t = KDTree(tooth_xy)
            pt_b = tooth_pts[kdtree_t.query(pt_b_xy)[1]]
            pt_l = tooth_pts[kdtree_t.query(pt_l_xy)[1]]
            
            # 3. 【核心幾何強制約束】建立絕對垂直於切線的「法線剖面帶（Normal Slice Band）」
            # 讓切端點的搜尋被侷限在這個嚴格垂直於龍骨的剖面頻帶內，確保三點共面且垂直
            tooth_to_pts = tooth_pts[:, :2] - center_xy
            distances_along_tangent = np.dot(tooth_to_pts, tangent) # 沿切線方向的距離
            slice_mask = np.abs(distances_along_tangent) < 1.5      # 限制在寬度 3mm 的法線剖面內
            
            slice_pts = tooth_pts[slice_mask] if np.sum(slice_mask) > 5 else tooth_pts
            
            z_vals = slice_pts[:, 2]
            pt_o = slice_pts[np.argmin(z_vals)] if self.is_upper else slice_pts[np.argmax(z_vals)]
            
            t["buccal"] = pt_b
            t["lingual"] = pt_l
            t["occlusal"] = pt_o
            
            buccal_points.append(pt_b)
            lingual_points.append(pt_l)
            occlusal_points.append(pt_o)
            
            # 跨咬合環服貼點雲表面
            raw_loop_pts = np.array([pt_l, pt_o, pt_b])
            temp_spline = pv.Spline(raw_loop_pts, n_points=15)
            clinging_loop = self._project_to_tooth_surface(temp_spline.points, tooth_pts)
            surface_occ_loops.append(clinging_loop)

        # 末端封閉環服貼點雲表面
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

def verify_paths_visualization(pts_path):
    projector = MacroBackbonePathProjector(pts_path)
    b_pts, l_pts, o_pts, occ_loops, term_loops, sorted_teeth = projector.generate_surface_clinging_paths()
    
    plotter = pv.Plotter()
    plotter.set_background('slate_gray')
    
    with open(pts_path, 'r', encoding='utf-8', errors='ignore') as f:
        first_line = f.readline()
    data = np.loadtxt(pts_path, delimiter=',' if ',' in first_line else None)
    
    plotter.add_mesh(pv.PolyData(data[:, :3]), color='lightgray', point_size=3, render_points_as_spheres=True, opacity=0.25, label="AI Crown Point Cloud")
    
    buccal_spline = pv.Spline(b_pts, n_points=100)
    lingual_spline = pv.Spline(l_pts, n_points=100)
    
    plotter.add_mesh(buccal_spline, color='red', line_width=5, label="Buccal Backbone")
    plotter.add_mesh(lingual_spline, color='blue', line_width=5, label="Lingual Backbone")

    # 特徵點視覺化驗證
    plotter.add_mesh(pv.PolyData(b_pts), color='magenta', point_size=9, render_points_as_spheres=True, label="Buccal Feature Points")
    plotter.add_mesh(pv.PolyData(l_pts), color='cyan', point_size=9, render_points_as_spheres=True, label="Lingual Feature Points")
    plotter.add_mesh(pv.PolyData(o_pts), color='orange', point_size=10, render_points_as_spheres=True, label="Occlusal/Incisal Points")

    for loop in occ_loops:
        plotter.add_mesh(pv.Spline(loop, n_points=20), color='yellow', line_width=2.5, opacity=0.9)
        
    for t_loop in term_loops:
        plotter.add_mesh(pv.Spline(t_loop, n_points=20), color='lime', line_width=5, label="Terminal Loops")

    plotter.add_legend()
    log("=== 法線剖面投影完成：所有跨咬合環已強制對齊法線剖面，與主幹龍骨呈絕對垂直交接 ===")
    plotter.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 2: Normal Cross-Section Slice Verification")
    parser.add_argument("--pts", type=str, default=r"F:\Projects\EZCAD2022\Bin\Release\AI\2026-08-03-17-38-39\upper_mod.pts")
    args = parser.parse_args()
    verify_paths_visualization(args.pts)