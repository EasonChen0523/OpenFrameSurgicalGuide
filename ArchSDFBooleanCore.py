import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree
from scipy.interpolate import splprep, splev
import skimage.measure
import os
import argparse
import time

def log(msg):
    t = time.strftime("%H:%M:%S", time.localtime())
    print(f"[{t}] {msg}", flush=True)

class DentalArchSDFEngine:
    """
    高精度全口牙弓特徵路徑生成與 SDF 實體聯集引擎
    專為臨床級手術導板自動化設計
    """
    def __init__(self, point_cloud_path, voxel_size=0.5):
        log(f"載入 AI 分牙點雲資料源: {point_cloud_path}")
        try:
            data = np.loadtxt(point_cloud_path, delimiter=None)
        except ValueError:
            data = np.loadtxt(point_cloud_path, delimiter=',')
            
        self.points = data[:, :3]
        self.labels = data[:, 3]
        
        crown_mask = self.labels != -1.0
        self.crown_points = self.points[crown_mask]
        self.arch_center = np.mean(self.crown_points[:, :2], axis=0)
        
        self.voxel_size = voxel_size
        self.min_bound = np.min(self.crown_points, axis=0) - 8.0
        self.max_bound = np.max(self.crown_points, axis=0) + 8.0
        self.shape = np.ceil((self.max_bound - self.min_bound) / self.voxel_size).astype(int)
        
        log(f"-> 建立 SDF 體素空間維度: {self.shape[0]} x {self.shape[1]} x {self.shape[2]}")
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

    def synthesize_unified_skeleton(self, tube_radius=1.75, blend_k=1.5):
        valid_labels = sorted([l for l in np.unique(self.labels) if l != -1.0])
        all_paths = []
        
        log(f"開始批次計算各牙位特徵幾何路徑 (有效牙位數: {len(valid_labels)})...")
        for label in valid_labels:
            paths = self.generate_paths_for_tooth(label, tube_radius=tube_radius)
            if paths:
                all_paths.extend(paths)
                
        log(f"執行多通道 SDF 平滑極小值聯集 (總路徑數: {len(all_paths)})...")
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
        
        log("執行 Marching Cubes 提取等值面水密網格...")
        verts, faces, normals, values = skimage.measure.marching_cubes(
            global_sdf, level=0.0, spacing=(self.voxel_size, self.voxel_size, self.voxel_size)
        )
        verts += self.min_bound
        return verts, faces

def execute_surgical_guide_pipeline(pts_path, scan_path):
    log("=== [核心流水線] 臨床級全口手術導板自動化建構程序啟動 ===")
    
    if not os.path.exists(pts_path):
        log(f"❌ 錯誤：找不到分牙點雲檔案 -> {pts_path}")
        return
    if not os.path.exists(scan_path):
        log(f"❌ 錯誤：找不到口掃網格檔案 -> {scan_path}")
        return
        
    log(f"載入標準 STL 水密網格模型: {scan_path}")
    t0 = time.time()
    scan_mesh = pv.read(scan_path)
    log(f"✅ 模型載入完畢 | 耗時: {time.time() - t0:.2f} 秒 | 面數: {scan_mesh.n_faces:,} | 頂點數: {scan_mesh.n_points:,}")
    
    log("初始化牙弓 SDF 引擎...")
    engine = DentalArchSDFEngine(pts_path, voxel_size=0.5)
    
    t1 = time.time()
    # 將 tube_radius 從 1.75 縮小至 0.5，讓導板骨架更輕量、更容易辨識與透視內側牙面
    verts, faces = engine.synthesize_unified_skeleton(tube_radius=0.5, blend_k=1.5)
    log(f"✅ 統一骨架實體合成完畢 | 耗時: {time.time() - t1:.2f} 秒")
    
    faces_pv = np.hstack([np.full((len(faces), 1), 3), faces]).flatten()
    skeleton_mesh = pv.PolyData(verts, faces_pv)
    
    log("執行 CSG 布林差集運算 (Skeleton - Scan)...")
    t2 = time.time()
    try:
        skeleton_clean = skeleton_mesh.triangulate().clean()
        scan_clean = scan_mesh.triangulate().clean(tolerance=1e-6)
        if not scan_clean.is_all_triangles:
            scan_clean = scan_clean.triangulate()

        log(f"-> 網格就緒 | 骨架面數: {skeleton_clean.n_faces:,} | 口掃面數: {scan_clean.n_faces:,}")
        log("正在進行布林差集陰模切割（請稍候）...")
        
        wearable_guide = skeleton_clean.boolean_difference(scan_clean)
        log(f"✅ 布林差集計算成功！耗時: {time.time() - t2:.2f} 秒")
        
        output_filename = "ClinicalSurgicalGuide_Output.stl"
        wearable_guide.save(output_filename)
        log(f"✅ 最終可穿戴手術導板已封存至: {output_filename}")
        
        log("啟動 3D 互動檢視視窗 (支援動態剖面與透明度切換)...")
        plotter = pv.Plotter()
        plotter.set_background('slate_gray')
        
        # 1. 顯示原始口掃模型 (以半透明牙色呈現)
        plotter.add_mesh(scan_clean, color='bisque', opacity=0.6, smooth_shading=True, label="Dental Scan")
        
        # 2. 顯示挖好陰模的最終導板 (以半透明青色呈現)
        plotter.add_mesh(wearable_guide, color='cyan', opacity=0.5, smooth_shading=True, label="Surgical Guide (Booleaned)")
        
        # 3. 加入互動式剖面 widget
        try:
            plotter.add_mesh_clip_plane(wearable_guide, color='cyan')
        except Exception as clip_err:
            log(f"-> 提示: 動態剖面工具載入略過 ({clip_err})")
            
        plotter.add_legend()
        log("=== 流水線圓滿達成！請直接檢視 3D 互動視窗 ===")
        plotter.show()
        
    except Exception as e:
        log(f"❌ 致命錯誤：布林差集運算失敗 -> {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clinical Dental Arch SDF & Boolean CSG Pipeline Engine")
    parser.add_argument("--pts", type=str, default=r"F:\Projects\EZCAD2022\Bin\Release\AI\2026-08-03-17-38-39\lower_mod.pts", help="Path to AI segmented point cloud (.pts)")
    parser.add_argument("--stl", type=str, default=r"F:\Projects\EZCAD2022\Bin\Release\AI\2026-08-03-17-38-39\lower_mod.stl", help="Path to scanned watertight mesh (.stl)")
    
    args = parser.parse_args()
    execute_surgical_guide_pipeline(args.pts, args.stl)