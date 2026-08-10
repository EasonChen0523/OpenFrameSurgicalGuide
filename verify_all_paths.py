import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree
from scipy.interpolate import splprep, splev
import os

class DentalPathVerifier:
    def __init__(self, pts_path):
        print(f"-> 讀取點雲: {pts_path}")
        try:
            data = np.loadtxt(pts_path, delimiter=None)
        except ValueError:
            data = np.loadtxt(pts_path, delimiter=',')
            
        self.points = data[:, :3]
        self.labels = data[:, 3]
        
        crown_mask = self.labels != -1.0
        self.crown_points = self.points[crown_mask]
        self.arch_center = np.mean(self.crown_points[:, :2], axis=0)

    def _robust_spline(self, pts, is_closed=False, num_samples=80):
        """強健的防呆 B-Spline 生成器"""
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
                
        if len(valid_pts) <= 2: 
            return valid_pts
            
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
        """[核心功能] 將曲線吸附至表面，並向外法向推移"""
        tree = cKDTree(tooth_pts)
        wrapped_pts = []
        
        for pt in rough_path:
            _, idx = tree.query(pt)
            surface_pt = tooth_pts[idx]
            
            # 從牙齒中心往表面點的虛擬法向量
            normal = surface_pt - tooth_center
            normal /= (np.linalg.norm(normal) + 1e-6)
            
            # 推移安全距離 (半徑 + 間隙)
            offset_pt = surface_pt + normal * offset_dist
            
            # 去除距離過近的重複點，防止 spline 崩潰
            if len(wrapped_pts) == 0 or np.linalg.norm(offset_pt - wrapped_pts[-1]) > 1e-3:
                wrapped_pts.append(offset_pt)
                
        return np.array(wrapped_pts)

    def generate_paths_for_tooth(self, tooth_label, tube_radius=1.75, clearance=0.1):
        mask = self.labels == float(tooth_label)
        tooth_pts = self.points[mask]
        
        if len(tooth_pts) < 20: return None
            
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
        
        proj_bl = np.dot(centered, bl_axis)
        proj_md = np.dot(centered, md_axis)
        
        # 中段遮罩邏輯 (Mid-Band Mask)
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
        
        # =========================================================
        # 產生曲線 -> 表面投影貼合 -> 再次平滑
        offset_dist = tube_radius + clearance
        
        # [赤道環]
        ctrl_eq = np.array([pt_B, pt_M1, pt_L, pt_M2, pt_B])
        rough_eq = self._robust_spline(ctrl_eq, is_closed=True, num_samples=120)
        wrapped_eq = self._wrap_and_offset_path(rough_eq, tooth_pts, tooth_center, offset_dist)
        
        # 確保閉合
        if np.linalg.norm(wrapped_eq[0] - wrapped_eq[-1]) > 1e-3:
            wrapped_eq = np.vstack([wrapped_eq, wrapped_eq[0]])
        else:
            wrapped_eq[-1] = wrapped_eq[0]
            
        path_eq = self._robust_spline(wrapped_eq, is_closed=True, num_samples=100)
        
        # [越咬合環]
        ctrl_occ = np.array([pt_B, pt_O, pt_L])
        rough_occ = self._robust_spline(ctrl_occ, is_closed=False, num_samples=80)
        wrapped_occ = self._wrap_and_offset_path(rough_occ, tooth_pts, tooth_center, offset_dist)
        path_occ = self._robust_spline(wrapped_occ, is_closed=False, num_samples=60)
        # =========================================================
        
        return path_eq, path_occ

    def verify_all_paths(self):
        valid_labels = sorted([l for l in np.unique(self.labels) if l != -1.0])
        all_tooth_paths = {}
        print("\n--- 開始批次生成全口貼合路徑 ---")
        for label in valid_labels:
            try:
                paths = self.generate_paths_for_tooth(label)
                if paths:
                    all_tooth_paths[label] = paths
                    print(f"[成功] 牙位 {int(label):02d} : 產出貼合赤道環與越咬合環")
            except Exception as e:
                print(f"[失敗] 牙位 {int(label):02d} : {e}")
        return all_tooth_paths

# ================= 測試與 3D 視覺化 =================
if __name__ == "__main__":
    test_pts_path = r"F:\Projects\EZCAD2022\Bin\Release\AI\2026-07-30-17-45-26\upper_mod.pts"
    
    if os.path.exists(test_pts_path):
        verifier = DentalPathVerifier(test_pts_path)
        all_paths_data = verifier.verify_all_paths()
        
        plotter = pv.Plotter()
        plotter.set_background('slate_gray')
        
        # 1. 牙冠點雲
        pc = pv.PolyData(verifier.crown_points)
        plotter.add_mesh(pc, color='white', point_size=2.5, render_points_as_spheres=True, opacity=1.0)
        
        # 2. 收集網格
        blocks = pv.MultiBlock()
        for label, (path_eq, path_occ) in all_paths_data.items():
            try:
                tube_eq = pv.Spline(path_eq, len(path_eq)).tube(radius=1.75)
                tube_occ = pv.Spline(path_occ, len(path_occ)).tube(radius=1.75)
                blocks.append(tube_eq)
                blocks.append(tube_occ)
            except Exception as e:
                print(f"網格生成失敗 牙位 {int(label)}: {e}")
                
        if len(blocks) > 0:
            print("\n正在合併網格並執行幾何清洗 (Geometry Clean)...")
            # 加入 .extract_surface()
            merged_tubes = blocks.combine().extract_surface().triangulate().clean().compute_normals()
            
            # 3. 互動式剖切平面
            plotter.add_mesh_clip_plane(
                merged_tubes, 
                color='goldenrod', 
                smooth_shading=True,
                opacity=1.0
            )
            
        print("\n啟動 3D 視窗...")
        print("🛠️ 檢視重點：請使用畫面上的「剖切平面框」與「法向箭頭」，按住滑鼠左鍵拖曳，直接切開管子！")
        print("觀察被切開的管壁內側，是否與白色的牙齒點雲維持著完美的等距貼合。")
        plotter.show()
    else:
        print(f"找不到檔案: {test_pts_path}")