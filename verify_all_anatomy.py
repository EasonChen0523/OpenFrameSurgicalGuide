import numpy as np
import pyvista as pv
import os

class DentalAnatomyVerifier:
    def __init__(self, pts_path):
        print(f"-> 讀取點雲: {pts_path}")
        try:
            data = np.loadtxt(pts_path, delimiter=None)
        except ValueError:
            data = np.loadtxt(pts_path, delimiter=',')
            
        self.points = data[:, :3]
        self.labels = data[:, 3]
        
        # 剃除背景，保留純牙冠點雲
        crown_mask = self.labels != -1.0
        self.crown_points = self.points[crown_mask]
        
        # 計算全域牙弓中心
        self.arch_center = np.mean(self.crown_points[:, :2], axis=0)
        print(f"-> 牙弓 2D 中心估算: {self.arch_center}")
        
    def get_5_anatomical_points(self, tooth_label):
        mask = self.labels == tooth_label
        tooth_pts = self.points[mask]
        
        # 防呆：點雲數量過少則判定為無效殘影
        if len(tooth_pts) < 20:
            raise ValueError(f"點雲數量過少 ({len(tooth_pts)} 點)，無法分析")
            
        # 1. 咬合點 (O)
        idx_O = np.argmin(tooth_pts[:, 2]) if (0 <= tooth_label <= 15) else np.argmax(tooth_pts[:, 2])
        pt_O = tooth_pts[idx_O]
        
        # 2. PCA 主成分分析
        xy_pts = tooth_pts[:, :2]
        tooth_center = np.mean(tooth_pts, axis=0)
        centered_pts = xy_pts - np.mean(xy_pts, axis=0)
        
        cov = np.cov(centered_pts.T)
        evals, evecs = np.linalg.eig(cov)
        v1, v2 = evecs[:, 0], evecs[:, 1]
        
        # 3. 判斷頰舌向與近遠心向
        outward_vec = np.mean(xy_pts, axis=0) - self.arch_center
        norm_val = np.linalg.norm(outward_vec)
        if norm_val > 1e-6:
            outward_vec = outward_vec / norm_val
        
        if abs(np.dot(v1, outward_vec)) > abs(np.dot(v2, outward_vec)):
            bl_axis, md_axis = v1, v2
        else:
            bl_axis, md_axis = v2, v1
            
        # 確保 bl_axis 正方向朝外 (Buccal)
        if np.dot(bl_axis, outward_vec) < 0:
            bl_axis = -bl_axis
            
        projections_bl = np.dot(centered_pts, bl_axis)
        projections_md = np.dot(centered_pts, md_axis)
        
        idx_B = np.argmax(projections_bl)
        idx_L = np.argmin(projections_bl)
        idx_M1 = np.argmax(projections_md)
        idx_M2 = np.argmin(projections_md)
        
        anatomy_points = {
            "O": pt_O,
            "B": tooth_pts[idx_B],
            "L": tooth_pts[idx_L],
            "M1": tooth_pts[idx_M1],
            "M2": tooth_pts[idx_M2]
        }
        return anatomy_points, tooth_center

    def verify_all_teeth(self):
        unique_labels = np.unique(self.labels)
        valid_labels = [l for l in unique_labels if l != -1.0]
        
        all_tooth_data = {}
        print("\n--- 開始批次驗證全口牙位特徵點 ---")
        for label in sorted(valid_labels):
            try:
                pts_dict, center = self.get_5_anatomical_points(label)
                all_tooth_data[label] = {"points": pts_dict, "center": center}
                print(f"[成功] 牙位 {int(label):02d} : 擷取 5 個特徵點")
            except Exception as e:
                print(f"[跳過] 牙位 {int(label):02d} : {e}")
                
        return all_tooth_data

# ================= 測試與 3D 視覺化 =================
if __name__ == "__main__":
    test_pts_path = r"F:\Projects\EZCAD2022\Bin\Release\AI\2026-07-30-17-45-26\upper_mod.pts"
    
    if os.path.exists(test_pts_path):
        verifier = DentalAnatomyVerifier(test_pts_path)
        all_data = verifier.verify_all_teeth()
        
        plotter = pv.Plotter()
        plotter.set_background('slate_gray')
        
        # 繪製半透明的底層牙弓點雲
        plotter.add_mesh(pv.PolyData(verifier.crown_points), color='lightgray', opacity=0.3, point_size=2)
        
        colors = {"O": "yellow", "B": "red", "L": "blue", "M1": "green", "M2": "green"}
        
        # 將每顆牙齒的特徵點標上去
        for label, data in all_data.items():
            pts_dict = data["points"]
            center = data["center"]
            
            # 在該牙齒中心懸浮顯示「牙位號碼」
            plotter.add_point_labels([center + np.array([0,0,3.0])], [f"Tooth {int(label)}"], 
                                     point_size=0, text_color='white', font_size=18, shape_opacity=0.4)
            
            # 畫出 5 個球體止擋點
            for name, pt in pts_dict.items():
                plotter.add_mesh(pv.Sphere(radius=0.4, center=pt), color=colors[name])
                
        print("\n啟動 3D 全局驗證視窗...")
        print("顏色圖例: 黃色(咬合), 紅色(頰側朝外), 藍色(舌側朝內), 綠色(近遠心)")
        plotter.show()
    else:
        print(f"找不到檔案: {test_pts_path}")