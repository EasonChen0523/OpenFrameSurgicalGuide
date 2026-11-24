import numpy as np
import pyvista as pv
import json
import argparse
import os
import time

def log(msg):
    t = time.strftime("%H:%M:%S", time.localtime())
    print(f"[{t}] {msg}", flush=True)

class SleeveStrutEngine:
    def __init__(self, npz_path, json_path, stl_path=None):
        self.npz_path = npz_path
        self.json_path = json_path
        self.stl_path = stl_path

        log(f"載入骨架 Spline 數據: {npz_path}")
        if not os.path.exists(npz_path):
            raise FileNotFoundError(f"找不到骨架 Spline 快取檔: {npz_path}，請先執行 MacroBackbone_SleeveIntegrated.py 進行匯出。")
        
        cache = np.load(npz_path, allow_pickle=True)
        self.buccal_pts = cache["buccal_spline_points"]
        self.lingual_pts = cache["lingual_spline_points"]
        self.occ_loops = cache["occlusal_loops"]
        self.term_loops = cache["terminal_loops"]

        self.buccal_spline = pv.PolyData(self.buccal_pts)
        self.lingual_spline = pv.PolyData(self.lingual_pts)

        log(f"載入套筒參數設定檔: {json_path}")
        with open(json_path, 'r', encoding='utf-8') as f:
            self.sleeve_config = json.load(f)

    def compute_strut_paths(self, target_angle_deg=60.0):
        """
        計算非對稱三腳架支撐路徑：
        - 頰側嚴格以 target_angle_deg (60度) 展開 V 型雙支架（左右各 30度）
        - 舌側配置單支架
        - 起點嚴格貼合套筒圓柱外壁，避免侵入鑽孔管腔
        """
        global_spec = self.sleeve_config.get("sleeve_standard_spec", {})
        if not global_spec:
            global_spec = self.sleeve_config.get("global_sleeve_spec", {})
            
        sites = self.sleeve_config.get("implant_sites", [])
        strut_results = []
        half_angle_rad = np.radians(target_angle_deg / 2.0) # 30度

        for site_idx, site in enumerate(sites):
            pt = np.array(site["platform_center"], dtype=np.float32)
            vec = np.array(site["insertion_vector"], dtype=np.float32)
            vec = vec / (np.linalg.norm(vec) + 1e-6)

            spec = global_spec.copy()
            spec.update(site)
            offset = spec.get("platform_offset", 3.0)
            height = spec.get("height", 5.0)
            outer_d = spec.get("outer_diameter", 4.0)
            radius_outer = (outer_d / 2.0) - 0.2

            sleeve_center = pt + vec * (offset + height / 2.0)

            # 1. 取得最接近套筒的頰側骨架點，以此確立基準向量
            b_idx = self.buccal_spline.find_closest_point(sleeve_center)
            closest_b_pt = self.buccal_pts[b_idx]
            
            # 投影到垂直於套筒軸向平面的基準徑向向量
            base_dir = closest_b_pt - sleeve_center
            base_dir_radial = base_dir - np.dot(base_dir, vec) * vec
            base_dir_radial /= (np.linalg.norm(base_dir_radial) + 1e-6)

            # 2. 建立正交於 vec 與 base_dir_radial 的側向向量
            lateral_dir = np.cross(vec, base_dir_radial)
            lateral_dir /= (np.linalg.norm(lateral_dir) + 1e-6)

            # 3. 旋轉計算嚴格 +30度 與 -30度的方向向量（合計 60度）
            dir_pos = np.cos(half_angle_rad) * base_dir_radial + np.sin(half_angle_rad) * lateral_dir
            dir_neg = np.cos(half_angle_rad) * base_dir_radial - np.sin(half_angle_rad) * lateral_dir

            # 4. 在頰側 Spline 上尋找沿著這兩條射線方向最匹配的骨架點
            # 以射線方向投影比率最大化進行配對
            vec_to_all_b = self.buccal_pts - sleeve_center
            proj_along_axis = np.dot(vec_to_all_b, vec)[:, None] * vec[None, :]
            radial_to_all_b = vec_to_all_b - proj_along_axis
            dist_radial = np.linalg.norm(radial_to_all_b, axis=1, keepdims=True) + 1e-6
            radial_dirs = radial_to_all_b / dist_radial

            idx_pos = np.argmax(np.dot(radial_dirs, dir_pos))
            idx_neg = np.argmax(np.dot(radial_dirs, dir_neg))

            # 確保不會抓到完全相同的點
            if idx_pos == idx_neg:
                idx_pos = max(0, idx_pos - 10)
                idx_neg = min(len(self.buccal_pts) - 1, idx_neg + 10)

            b_indices = [idx_pos, idx_neg]

            # 5. 舌側單支架：取最近點
            l_idx = self.lingual_spline.find_closest_point(sleeve_center)
            l_indices = [l_idx]

            site_struts = {
                "site_index": site_idx,
                "center": sleeve_center,
                "vector": vec,
                "outer_d": outer_d,
                "height": height,
                "buccal_struts": [],
                "lingual_struts": [],
                "contact_points": []
            }

            # 產生頰側嚴格 60 度雙支架
            for idx in b_indices:
                b_pt = self.buccal_pts[idx]
                dir_to_b = b_pt - sleeve_center
                dir_radial = dir_to_b - np.dot(dir_to_b, vec) * vec
                norm_b = np.linalg.norm(dir_radial)
                if norm_b > 1e-6:
                    dir_radial /= norm_b
                contact_pt = sleeve_center + dir_radial * radius_outer
                
                spline_pts = pv.Spline(np.array([contact_pt, b_pt]), n_points=40).points
                site_struts["buccal_struts"].append(spline_pts)
                site_struts["contact_points"].append(contact_pt)

            # 產生舌側單支架
            for idx in l_indices:
                l_pt = self.lingual_pts[idx]
                dir_to_l = l_pt - sleeve_center
                dir_radial = dir_to_l - np.dot(dir_to_l, vec) * vec
                norm_l = np.linalg.norm(dir_radial)
                if norm_l > 1e-6:
                    dir_radial /= norm_l
                contact_pt = sleeve_center + dir_radial * radius_outer
                
                spline_pts = pv.Spline(np.array([contact_pt, l_pt]), n_points=40).points
                site_struts["lingual_struts"].append(spline_pts)
                site_struts["contact_points"].append(contact_pt)

            strut_results.append(site_struts)

        return strut_results

    def run_visualization(self):
        strut_results = self.compute_strut_paths(target_angle_deg=60.0)

        plotter = pv.Plotter()
        plotter.set_background('slate_gray')

        # 1. 載入水密口掃牙模
        if self.stl_path and os.path.exists(self.stl_path):
            dental_mesh = pv.read(self.stl_path)
            plotter.add_mesh(dental_mesh, color='white', opacity=0.35, label="Water-tight Dental Model")

        # 2. 渲染龍骨 Spline 與咬合環 (嚴格保持 8 空格縮排)
        plotter.add_mesh(pv.Spline(self.buccal_pts, n_points=500), color='red', line_width=4, label="Buccal Backbone")
        plotter.add_mesh(pv.Spline(self.lingual_pts, n_points=500), color='blue', line_width=4, label="Lingual Backbone")
        
        for loop in self.occ_loops:
            loop_pts = np.asarray(loop, dtype=np.float32)
            plotter.add_mesh(pv.Spline(loop_pts, n_points=25), color='yellow', line_width=2, opacity=0.8)
            
        for t_loop in self.term_loops:
            t_loop_pts = np.asarray(t_loop, dtype=np.float32)
            plotter.add_mesh(pv.Spline(t_loop_pts, n_points=25), color='lime', line_width=4)

        # 3. 渲染套筒與非對稱支架
        for res in strut_results:
            cyl = pv.Cylinder(
                center=res["center"],
                direction=res["vector"],
                radius=res["outer_d"] / 2.0,
                height=res["height"],
                resolution=36
            )
            plotter.add_mesh(cyl, color='cyan', opacity=0.6, label="Sleeve Housing" if res["site_index"] == 0 else "")

            for b_strut in res["buccal_struts"]:
                plotter.add_mesh(pv.Spline(b_strut, n_points=40), color='darkorange', line_width=6, label="Buccal 60° Struts" if res["site_index"] == 0 else "")

            for l_strut in res["lingual_struts"]:
                plotter.add_mesh(pv.Spline(l_strut, n_points=40), color='deepskyblue', line_width=6, label="Lingual Single Strut" if res["site_index"] == 0 else "")

            plotter.add_mesh(pv.PolyData(np.array(res["contact_points"])), color='crimson', point_size=10, render_points_as_spheres=True)

        plotter.add_legend()
        log("=== 獨立套筒支架路徑運算與 3D 視覺化完成 ===")
        plotter.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute Sleeve Strut Paths from Cached Backbone Splines")
    parser.add_argument("--npz", type=str, default=r"F:\AI\OpenedFrameSurgicalGuide\data\arch_backbone_splines.npz")
    parser.add_argument("--json", type=str, default=r"F:\AI\OpenedFrameSurgicalGuide\data\upper_mod_sleeve_params.json")
    parser.add_argument("--stl", type=str, default=r"F:\AI\OpenedFrameSurgicalGuide\data\upper_mod.stl")
    args = parser.parse_args()

    engine = SleeveStrutEngine(args.npz, args.json, args.stl)
    engine.run_visualization()