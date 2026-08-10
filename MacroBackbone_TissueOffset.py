import numpy as np
import pyvista as pv
import os
import argparse
import time
from scipy.spatial import KDTree
import vtk

def log(msg):
    t = time.strftime("%H:%M:%S", time.localtime())
    print(f"[{t}] {msg}", flush=True)

class GuideTissueOffsetEngine:
    """
    基於 VTK 隱式距離場與真實口掃水密模型 (.stl) 的階段四組織面偏置與防撞引擎（支援 data 子目錄）
    """
    def __init__(self, point_cloud_path, offset_distance=0.2, voxel_size=0.25):
        log(f"載入 AI 分牙點雲資料源: {point_cloud_path}")
        try:
            data = np.loadtxt(point_cloud_path, delimiter=None)
        except ValueError:
            data = np.loadtxt(point_cloud_path, delimiter=',')
            
        self.points = data[:, :3]
        self.labels = data[:, 3]
        self.offset_distance = offset_distance # 臨床就位道間隙 (mm)
        self.voxel_size = voxel_size
        self.pts_path = point_cloud_path
        
        crown_mask = self.labels != -1.0
        self.crown_points = self.points[crown_mask]
        
        min_bound = np.min(self.crown_points[:, :2], axis=0)
        max_bound = np.max(self.crown_points[:, :2], axis=0)
        self.arch_center = (min_bound + max_bound) / 2.0
        
        filename = os.path.basename(point_cloud_path).lower()
        self.is_upper = False if ('lower' in filename or 'mandible' in filename) else True

        dir_name = os.path.dirname(point_cloud_path)
        if self.is_upper:
            self.stl_path = os.path.join(dir_name, "upper_mod.stl")
            self.output_stl_path = os.path.join(dir_name, "upper_mod_surgical_guide.stl")
        else:
            self.stl_path = os.path.join(dir_name, "lower_mod.stl")
            self.output_stl_path = os.path.join(dir_name, "lower_mod_surgical_guide.stl")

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

    def compute_offset_boolean_guide(self):
        start_time = time.time()
        log("正在提取骨架路徑並建立 SDF 導引板本體...")
        b_pts, l_pts, occ_loops, term_loops = self.extract_skeletons()
        
        all_segments = [
            pv.Spline(b_pts, n_points=150).points,
            pv.Spline(l_pts, n_points=150).points
        ]
        for loop in occ_loops:
            all_segments.append(pv.Spline(loop, n_points=30).points)
        for t_loop in term_loops:
            all_segments.append(pv.Spline(t_loop, n_points=30).points)
            
        combined_pts = np.vstack(all_segments)
        
        min_b = np.min(combined_pts, axis=0) - 3.0
        max_b = np.max(combined_pts, axis=0) + 3.0
        
        nx = int(np.ceil((max_b[0] - min_b[0]) / self.voxel_size))
        ny = int(np.ceil((max_b[1] - min_b[1]) / self.voxel_size))
        nz = int(np.ceil((max_b[2] - min_b[2]) / self.voxel_size))
        
        x = np.linspace(min_b[0], max_b[0], nx)
        y = np.linspace(min_b[1], max_b[1], ny)
        z = np.linspace(min_b[2], max_b[2], nz)
        xv, yv, zv = np.meshgrid(x, y, z, indexing='ij')
        grid_pts = np.column_stack([xv.ravel(), yv.ravel(), zv.ravel()])
        
        skeleton_kdtree = KDTree(combined_pts)
        dist_skeleton, _ = skeleton_kdtree.query(grid_pts)
        radius = 1.2
        sdf_guide = dist_skeleton - radius
        
        if os.path.exists(self.stl_path):
            log(f"成功載入真實口掃水密模型: {self.stl_path}")
            stl_mesh = pv.read(self.stl_path)
            
            implicit_distance = vtk.vtkImplicitPolyDataDistance()
            implicit_distance.SetInput(stl_mesh)
            
            sdf_stl = np.array([implicit_distance.EvaluateFunction(pt) for pt in grid_pts])
            sdf_crown_carve = sdf_stl - self.offset_distance
        else:
            log(f"警告：找不到對應的 STL 檔案 ({self.stl_path})，自動回退使用點雲 KDTree 距離場。")
            crown_kdtree = KDTree(self.crown_points)
            dist_crown, _ = crown_kdtree.query(grid_pts)
            sdf_crown_carve = dist_crown - self.offset_distance

        sdf_final = np.maximum(sdf_guide, -sdf_crown_carve).reshape((nx, ny, nz))
        
        log("正在透過 Marching Cubes 萃取最終具備組織面間隙的 Watertight 實體網格...")
        grid = pv.ImageData()
        grid.dimensions = np.array([nx, ny, nz])
        grid.origin = min_b
        grid.spacing = [self.voxel_size, self.voxel_size, self.voxel_size]
        grid.point_data["values"] = sdf_final.ravel(order='F')
        
        contour = grid.contour([0.0], scalars="values", method='marching_cubes')
        
        log(f"正在匯出 3D 列印用實體 STL 檔案至: {self.output_stl_path}")
        contour.save(self.output_stl_path)
        
        elapsed = time.time() - start_time
        log(f"=== 階段四全部完成！總耗時: {elapsed:.2f} 秒，STL 檔案已成功寫入 ===")
        return contour, self.stl_path, self.output_stl_path

def verify_tissue_offset(pts_path):
    engine = GuideTissueOffsetEngine(pts_path, offset_distance=0.2, voxel_size=0.25)
    final_guide_mesh, stl_path, output_stl = engine.compute_offset_boolean_guide()
    
    plotter = pv.Plotter()
    plotter.set_background('slate_gray')
    
    if os.path.exists(stl_path):
        stl_mesh = pv.read(stl_path)
        plotter.add_mesh(stl_mesh, color='white', opacity=0.4, label="Water-tight Dental Model (.stl)")
    else:
        with open(pts_path, 'r', encoding='utf-8', errors='ignore') as f:
            first_line = f.readline()
        data = np.loadtxt(pts_path, delimiter=',' if ',' in first_line else None)
        plotter.add_mesh(pv.PolyData(data[:, :3]), color='lightgray', point_size=3, render_points_as_spheres=True, opacity=0.2, label="AI Crown Point Cloud")
    
    plotter.add_mesh(final_guide_mesh, color='cyan', opacity=0.9, label="Final Surgical Guide (STL Boolean Carved)")
    
    plotter.add_legend()
    log(f"渲染預覽就緒，對應輸出檔: {output_stl}")
    plotter.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 4: Water-tight STL Tissue Offset & Boolean Carving with Auto-Export")
    parser.add_argument("--pts", type=str, default=r"F:\AI\OpenedFrameSurgicalGuide\data\upper_mod.pts")
    args = parser.parse_args()
    verify_tissue_offset(args.pts)