import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree
from scipy.interpolate import splprep, splev
import skimage.measure
import time
import os

class FullArchSDFBuilder:
    def __init__(self, pts_path, voxel_size=0.5):
        print(f"1. 讀取並初始化點雲: {pts_path}")
        try:
            data = np.loadtxt(pts_path, delimiter=None)
        except ValueError:
            data = np.loadtxt(pts_path, delimiter=',')
            
        self.points = data[:, :3]
        self.labels = data[:, 3]
        
        crown_mask = self.labels != -1.0
        self.crown_points = self.points[crown_mask]
        self.arch_center = np.mean(self.crown_points[:, :2], axis=0)
        
        self.voxel_size = voxel_size
        self.min_bound = np.min(self.crown_points, axis=0) - 8.0
        self.max_bound = np.max(self.crown_points, axis=0) + 8.0
        self.shape = np.ceil((self.max_bound - self.min_bound) / self.voxel_size).astype(int)
        
        print(f"-> SDF 空間網格維度: {self.shape[0]} x {self.shape[1]} x {self.shape[2]}")
        x = np.linspace(self.min_bound[0], self.max_bound[0], self.shape[0])
        y = np.linspace(self.min_bound[1], self.max_bound[1], self.shape[1])
        z = np.linspace(self.min_bound[2], self.max_bound[2], self.shape[2])
        xv, yv, zv = np.meshgrid(x, y, z, indexing='ij')
        self.sdf_points = np.vstack([xv.ravel(), yv.ravel(), zv.ravel()]).T

    def _robust_spline(self, pts, is_closed=False, num_samples=80):
        valid_pts = [pts[0]]
        for p in pts[1:]:
            if np.linalg.norm(p - valid_pts[-1]) > 1e-3:
                valid_pts.append(p)
        valid_pts = np.array(valid_pts)
        
        if is_closed:
            if np.linalg.norm(valid_pts[0] - valid_pts[-1]) > 1e-3:
                valid_pts = np.vstack([valid_pts, valid_pts[0]])
            else:
                valid_pts[-1] = valid_pts[0]
                
        if len(valid_pts) <= 2: return valid_pts
            
        try:
            k = 3 if len(valid_pts) >= 4 else 2
            tck, _ = splprep(valid_pts.T, s=0, per=is_closed, k=k)
            return np.vstack(splev(np.linspace(0, 1, num_samples), tck)).T
        except ValueError:
            try:
                tck, _ = splprep(valid_pts.T, s=1.0, per=False, k=2)
                return np.vstack(splev(np.linspace(0, 1, num_samples), tck)).T
            except:
                return valid_pts

    def _wrap_and_offset_path(self, rough_path, tooth_pts, tooth_center, offset_dist):
        tree = cKDTree(tooth_pts)
        wrapped_pts = []
        for pt in rough_path:
            _, idx = tree.query(pt)
            surface_pt = tooth_pts[idx]
            normal = surface_pt - tooth_center
            normal /= (np.linalg.norm(normal) + 1e-6)
            offset_pt = surface_pt + normal * offset_dist
            if len(wrapped_pts) == 0 or np.linalg.norm(offset_pt - wrapped_pts[-1]) > 1e-3:
                wrapped_pts.append(offset_pt)
        return np.array(wrapped_pts)

    def generate_paths_for_tooth(self, tooth_label, tube_radius=1.75, clearance=0.1):
        mask = self.labels == float(tooth_label)
        tooth_pts = self.points[mask]
        
        if len(tooth_pts) < 20: return []
            
        tooth_center = np.mean(tooth_pts, axis=0)
        idx_O = np.argmin(tooth_pts[:, 2]) if (0 <= float(tooth_label) <= 15) else np.argmax(tooth_pts[:, 2])
        pt_O = tooth_pts[idx_O]
        
        xy_pts = tooth_pts[:, :2]
        centered = xy_pts - np.mean(xy_pts, axis=0)
        evals, evecs = np.linalg.eig(np.cov(centered.T))
        
        outward = np.mean(xy_pts, axis=0) - self.arch_center
        outward /= (np.linalg.norm(outward) + 1e-6)
        
        dot0, dot1 = abs(np.dot(evecs[:, 0], outward)), abs(np.dot(evecs[:, 1], outward))
        bl_axis, md_axis = (evecs[:, 0], evecs[:, 1]) if dot0 > dot1 else (evecs[:, 1], evecs[:, 0])
        if np.dot(bl_axis, outward) < 0: bl_axis = -bl_axis
        
        proj_bl, proj_md = np.dot(centered, bl_axis), np.dot(centered, md_axis)
        
        md_min, md_max = np.min(proj_md), np.max(proj_md)
        bl_min, bl_max = np.min(proj_bl), np.max(proj_bl)
        md_center, bl_center = (md_min + md_max) / 2.0, (bl_min + bl_max) / 2.0
        md_band_half, bl_band_half = (md_max - md_min) * 0.20, (bl_max - bl_min) * 0.20
        
        mask_md = np.abs(proj_md - md_center) <= md_band_half
        if np.any(mask_md):
            valid = np.where(mask_md)[0]
            pt_B = tooth_pts[valid[np.argmax(proj_bl[valid])]]
            pt_L = tooth_pts[valid[np.argmin(proj_bl[valid])]]
        else:
            pt_B, pt_L = tooth_pts[np.argmax(proj_bl)], tooth_pts[np.argmin(proj_bl)]
            
        mask_bl = np.abs(proj_bl - bl_center) <= bl_band_half
        if np.any(mask_bl):
            valid = np.where(mask_bl)[0]
            pt_M1 = tooth_pts[valid[np.argmax(proj_md[valid])]]
            pt_M2 = tooth_pts[valid[np.argmin(proj_md[valid])]]
        else:
            pt_M1, pt_M2 = tooth_pts[np.argmax(proj_md)], tooth_pts[np.argmin(proj_md)]
        
        offset_dist = tube_radius + clearance
        
        ctrl_eq = np.array([pt_B, pt_M1, pt_L, pt_M2, pt_B])
        rough_eq = self._robust_spline(ctrl_eq, is_closed=True, num_samples=120)
        wrapped_eq = self._wrap_and_offset_path(rough_eq, tooth_pts, tooth_center, offset_dist)
        if np.linalg.norm(wrapped_eq[0] - wrapped_eq[-1]) > 1e-3:
            wrapped_eq = np.vstack([wrapped_eq, wrapped_eq[0]])
        else:
            wrapped_eq[-1] = wrapped_eq[0]
        path_eq = self._robust_spline(wrapped_eq, is_closed=True, num_samples=100)
        
        ctrl_occ = np.array([pt_B, pt_O, pt_L])
        rough_occ = self._robust_spline(ctrl_occ, is_closed=False, num_samples=80)
        wrapped_occ = self._wrap_and_offset_path(rough_occ, tooth_pts, tooth_center, offset_dist)
        path_occ = self._robust_spline(wrapped_occ, is_closed=False, num_samples=60)
        
        return [path_eq, path_occ]

    def build_all(self, tube_radius=1.75, blend_k=1.5):
        valid_labels = sorted([l for l in np.unique(self.labels) if l != -1.0])
        
        all_paths = []
        print("\n2. 開始批次生成全口貼合路徑...")
        for label in valid_labels:
            paths = self.generate_paths_for_tooth(label, tube_radius=tube_radius)
            if paths:
                all_paths.extend(paths)
                print(f"   -> 牙位 {int(label):02d} : 產出路徑")
                
        print(f"\n3. 執行全域 SDF 平滑聯集 (共 {len(all_paths)} 條路徑，預計耗時約 30~60 秒)...")
        
        def smin(a, b, k):
            h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
            return np.minimum(a, b) - k * h * (1.0 - h)

        global_sdf = None
        for i, path in enumerate(all_paths):
            tree = cKDTree(path)
            d, _ = tree.query(self.sdf_points, workers=-1)
            path_sdf = d - tube_radius
            
            if i == 0:
                global_sdf = path_sdf
            else:
                global_sdf = smin(global_sdf, path_sdf, k=blend_k)
                
        global_sdf = global_sdf.reshape(self.shape)
        
        print("\n4. 執行 Marching Cubes 提取全口水密實體網格...")
        verts, faces, normals, values = skimage.measure.marching_cubes(
            global_sdf, level=0.0, spacing=(self.voxel_size, self.voxel_size, self.voxel_size)
        )
        verts += self.min_bound
        return verts, faces

# ================= 測試與 3D 視覺化 =================
if __name__ == "__main__":
    test_pts_path = r"F:\Projects\EZCAD2022\Bin\Release\AI\2026-07-30-17-45-26\upper_mod.pts"
    
    if os.path.exists(test_pts_path):
        start_t = time.time()
        
        # 1. 降低體素大小 (提升網格解析度，以免細管斷裂)
        # 2. 將管徑縮小為 0.6mm (直徑 1.2mm，適合觀察走線)
        builder = FullArchSDFBuilder(test_pts_path, voxel_size=0.3)
        
        # 3. 降低平滑融合強度 (blend_k=0.5)，避免交界處糊成一團
        verts, faces = builder.build_all(tube_radius=0.6, blend_k=0.5)
        
        print(f"\n--- 演算法計算完成！總耗時: {time.time() - start_t:.2f} 秒 ---")
        
        # 匯出 STL
        faces_pv = np.hstack([np.full((len(faces), 1), 3), faces]).flatten()
        guide_mesh = pv.PolyData(verts, faces_pv)
        output_name = "full_arch_sdf_guide_thin.stl"
        guide_mesh.save(output_name)
        print(f"✅ 成功匯出輕量化骨架 STL: {output_name}")
        
        # 單純不透明實體渲染
        plotter = pv.Plotter()
        plotter.set_background('slate_gray')
        
        pc = pv.PolyData(builder.crown_points)
        plotter.add_mesh(pc, color='white', point_size=2.0, render_points_as_spheres=True, opacity=1.0)
        
        # 用顯眼的紅色渲染細骨架，對比更強烈
        plotter.add_mesh(guide_mesh, color='red', smooth_shading=True, opacity=1.0)
        
        print("\n啟動視窗：請檢視輕量化骨架的拓樸結構！")
        plotter.show()
    else:
        print(f"找不到檔案: {test_pts_path}")