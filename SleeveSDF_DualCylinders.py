import numpy as np
import pyvista as pv
import time

def log(msg):
    t = time.strftime("%H:%M:%S", time.localtime())
    print(f"[{t}] {msg}", flush=True)

def verify_concentric_sleeve_csg():
    log("=== 開始建構同中心雙圓柱之 CSG 布林差集與雙平面切面套筒模型 ===")
    
    common_center = np.array([0.0, 0.0, 0.0])
    
    # 1. 參數定義
    # 大直徑圓柱 (外殼主體)
    radius_large = 5.0
    height_large = 14.0
    
    # 小直徑圓柱 (內部貫通孔洞)
    radius_small = 2.5
    height_small = 16.0  # 讓孔洞稍微高於外殼以確保順利貫通
    
    voxel_size = 0.4
    grid_range = 15.0
    
    x = np.linspace(-grid_range, grid_range, int(2 * grid_range / voxel_size) + 1)
    y = np.linspace(-grid_range, grid_range, int(2 * grid_range / voxel_size) + 1)
    z = np.linspace(-grid_range, grid_range, int(2 * grid_range / voxel_size) + 1)
    nx, ny, nz = len(x), len(y), len(z)
    
    log(f"建構 3D 空間格子 (Voxel Grid: {nx} x {ny} x {nz}, 解析度: {voxel_size}mm)...")
    
    xv, yv, zv = np.meshgrid(x, y, z, indexing='ij')
    pts_coords = np.column_stack([xv.ravel(), yv.ravel(), zv.ravel()])
    
    v_rel = pts_coords - common_center
    r_dist = np.sqrt(v_rel[:, 0]**2 + v_rel[:, 1]**2)
    z_dist = np.abs(v_rel[:, 2])
    
    # --- 2. 大直徑實心圓柱 SDF ---
    sdf_cyl_large = np.maximum(r_dist - radius_large, z_dist - (height_large / 2.0))
    
    # 大直徑圓柱的對應切面（靠近中心，例如 Z = ±3.0）
    p_l1 = common_center + np.array([0.0, 0.0, 3.0])
    p_l2 = common_center + np.array([0.0, 0.0, -3.0])
    sdf_pl1 = np.dot(pts_coords - p_l1, np.array([0.0, 0.0, 1.0]))
    sdf_pl2 = np.dot(pts_coords - p_l2, np.array([0.0, 0.0, -1.0]))
    
    # 套用大直徑圓柱的雙平面差集
    sdf_body = np.maximum(sdf_cyl_large, sdf_pl1)
    sdf_body = np.maximum(sdf_body, sdf_pl2)
    
    # --- 3. 小直徑貫通孔洞 SDF ---
    sdf_cyl_small = np.maximum(r_dist - radius_small, z_dist - (height_small / 2.0))
    
    # 小直徑圓柱的對應切面（遠離中心，例如 Z = ±5.0）
    p_s1 = common_center + np.array([0.0, 0.0, 5.0])
    p_s2 = common_center + np.array([0.0, 0.0, -5.0])
    sdf_ps1 = np.dot(pts_coords - p_s1, np.array([0.0, 0.0, 1.0]))
    sdf_ps2 = np.dot(pts_coords - p_s2, np.array([0.0, 0.0, -1.0]))
    
    # 套用小直徑圓柱的雙平面差集
    sdf_hole = np.maximum(sdf_cyl_small, sdf_ps1)
    sdf_hole = np.maximum(sdf_hole, sdf_ps2)
    
    # --- 4. 執行最終 CSG 布林差集：本體 差集 孔洞 -> max(sdf_body, -sdf_hole) ---
    sdf_final = np.maximum(sdf_body, -sdf_hole)
    
    # 5. 建立 PyVista ImageData 並萃取 0.0 等值面
    grid = pv.ImageData()
    grid.dimensions = np.array([nx, ny, nz])
    grid.origin = [-grid_range, -grid_range, -grid_range]
    grid.spacing = [voxel_size, voxel_size, voxel_size]
    grid.point_data["SDF_Value"] = sdf_final.astype(np.float32)
    
    contour_mesh = grid.contour([0.0], scalars="SDF_Value")
    
    log("=== 同中心雙圓柱布林差集計算完成，正在啟動 3D 渲染視覺化 ===")
    
    plotter = pv.Plotter()
    plotter.set_background('slate_gray')
    
    plotter.add_mesh(contour_mesh, color='cyan', opacity=0.95, label="Concentric CSG Sleeve Housing")
    
    plotter.add_bounding_box()
    plotter.add_axes()
    plotter.add_legend()
    plotter.show()

if __name__ == "__main__":
    verify_concentric_sleeve_csg()