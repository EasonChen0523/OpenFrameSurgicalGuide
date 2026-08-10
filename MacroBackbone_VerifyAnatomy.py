import numpy as np
import pyvista as pv
import os
import argparse
import time

def log(msg):
    t = time.strftime("%H:%M:%S", time.localtime())
    print(f"[{t}] {msg}", flush=True)

class MacroBackboneAnatomyExtractor:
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

    def extract_macro_features(self):
        valid_labels = sorted([int(l) for l in np.unique(self.labels) if l != -1.0])
        raw_tooth_list = []

        for label in valid_labels:
            mask = self.labels == float(label)
            tooth_pts = self.points[mask]
            if len(tooth_pts) < 10:
                continue
                
            tooth_center_3d = np.mean(tooth_pts, axis=0)
            ray_dir = tooth_center_3d[:2] - self.arch_center
            ray_len = np.linalg.norm(ray_dir)
            ray_dir = ray_dir / ray_len if ray_len > 1e-5 else np.array([1.0, 0.0])
                
            projections = np.dot(tooth_pts[:, :2] - self.arch_center, ray_dir)
            pt_b = tooth_pts[np.argmax(projections)]
            pt_l = tooth_pts[np.argmin(projections)]
            
            z_vals = tooth_pts[:, 2]
            pt_o = tooth_pts[np.argmin(z_vals)] if self.is_upper else tooth_pts[np.argmax(z_vals)]
            
            raw_angle = np.arctan2(ray_dir[1], ray_dir[0])
            
            raw_tooth_list.append({
                "label": label,
                "mask": mask,
                "points": tooth_pts,
                "center": tooth_center_3d,
                "buccal": pt_b,
                "lingual": pt_l,
                "occlusal": pt_o,
                "raw_angle": raw_angle
            })

        # 拓樸極角排序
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
        
        buccal_points, lingual_points, occlusal_points, occlusal_loops = [], [], [], []
        for t in sorted_teeth:
            buccal_points.append(t["buccal"])
            lingual_points.append(t["lingual"])
            occlusal_points.append(t["occlusal"])
            occlusal_loops.append([t["buccal"], t["occlusal"], t["lingual"]])

        terminal_loops = []
        distal_feature_points = []
        
        if len(sorted_teeth) >= 2:
            term_left = sorted_teeth[0]
            term_right = sorted_teeth[-1]
            
            log(f"✅ 鎖定雙側末端: 起點 Label {term_left['label']} | 終點 Label {term_right['label']}")

            for term, neighbor_t in [(term_left, sorted_teeth[1]), (term_right, sorted_teeth[-2])]:
                distal_dir = term["center"][:2] - neighbor_t["center"][:2]
                distal_dir /= (np.linalg.norm(distal_dir) + 1e-6)
                
                tooth_xy = term["points"][:, :2]
                distal_projs = np.dot(tooth_xy - term["center"][:2], distal_dir)
                distal_pt_idx = np.argmax(distal_projs)
                pt_distal = term["points"][distal_pt_idx]
                
                distal_feature_points.append(pt_distal)
                terminal_loops.append([term["lingual"], pt_distal, term["buccal"]])

        return (np.array(buccal_points), np.array(lingual_points), np.array(occlusal_points), 
                occlusal_loops, terminal_loops, np.array(distal_feature_points), sorted_teeth)

def verify_anatomy_visualization(pts_path):
    extractor = MacroBackboneAnatomyExtractor(pts_path)
    b_pts, l_pts, o_pts, occ_loops, term_loops, distal_pts, sorted_teeth = extractor.extract_macro_features()
    
    plotter = pv.Plotter()
    plotter.set_background('slate_gray')
    
    with open(pts_path, 'r', encoding='utf-8', errors='ignore') as f:
        first_line = f.readline()
    data = np.loadtxt(pts_path, delimiter=',' if ',' in first_line else None)
    plotter.add_mesh(pv.PolyData(data[:, :3]), color='lightgray', point_size=3, render_points_as_spheres=True, opacity=0.2, label="Crown Point Cloud")
    
    plotter.add_mesh(pv.Spline(b_pts, n_points=50), color='red', line_width=4, label="Buccal Backbone")
    plotter.add_mesh(pv.Spline(l_pts, n_points=50), color='blue', line_width=4, label="Lingual Backbone")

    plotter.add_mesh(pv.PolyData(b_pts), color='magenta', point_size=6, render_points_as_spheres=True)
    plotter.add_mesh(pv.PolyData(l_pts), color='cyan', point_size=6, render_points_as_spheres=True)
    plotter.add_mesh(pv.PolyData(o_pts), color='orange', point_size=7, render_points_as_spheres=True)
    
    # 移除無效引數後的正確遠心特徵點渲染
    plotter.add_mesh(pv.PolyData(distal_pts), color='magenta', point_size=14, render_points_as_spheres=True, label="Distal Surface Points (Inspect)")

    for loop in occ_loops:
        plotter.add_mesh(pv.Spline(np.array(loop), n_points=20), color='yellow', line_width=1.5, opacity=0.7)
        
    for t_loop in term_loops:
        plotter.add_mesh(pv.Spline(np.array(t_loop), n_points=15), color='lime', line_width=4, label="Terminal Closing Loops")

    plotter.add_legend()
    log("=== 視覺化就緒：請檢查粉紅/紫色球體是否精準落在末端牙齒的遠心表面上 ===")
    plotter.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pts", type=str, default=r"F:\Projects\EZCAD2022\Bin\Release\AI\2026-08-03-17-38-39\upper_mod.pts")
    args = parser.parse_args()
    verify_anatomy_visualization(args.pts)