import numpy as np
import pyvista as pv
import time

def log(msg):
    t = time.strftime("%H:%M:%S", time.localtime())
    print(f"[{t}] {msg}", flush=True)

def verify_triple_cylinder_step_sleeve():
    log("=== 開始建構具備『止檔階』的三圓柱 CSG 複合套筒模型 ===")
    
    common_center = np.array([0.0, 0.0, 0.0])
    
    # 1. 參數定義
    # 第一圓柱：大直徑外殼 (半徑 5.0, 高度 14.0)
    radius_1 = 5.0
    height_1 = 14.0
    
    # 第二圓柱：小直徑貫通孔 (半徑 2.5, 高度 16.0)
    radius_2 = 2.5
    height_2 = 16.0
    
    # 第三圓柱：止檔階擴大段 (半徑 3.0, 高度 16.0)
    radius_3 = 3.0
    height_3 = 16.0
    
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
    
    # --- 2. 第一圓柱：大直徑外殼主體與其雙對稱切面 (Z = ±3.0) ---
    sdf_c1 = np.maximum(r_dist - radius_1, z_dist - (height_1 / 2.0))
    p_l1 = common_center + np.array([0.0, 0.0, 3.0])
    p_l2 = common_center + np.array([0.0, 0.0, -3.0])
    sdf_pl1 = np.dot(pts_coords - p_l1, np.array([0.0, 0.0, 1.0]))
    sdf_pl2 = np.dot(pts_coords - p_l2, np.array([0.0, 0.0, -1.0]))
    sdf_body = np.maximum(sdf_c1, sdf_pl1)
    sdf_body = np.maximum(sdf_body, sdf_pl2)
    
    # --- 3. 第二圓柱：小直徑貫通孔與其雙對稱切面 (Z = ±5.0) ---
    sdf_c2 = np.maximum(r_dist - radius_2, z_dist - (height_2 / 2.0))
    p_s1 = common_center + np.array([0.0, 0.0, 5.0])
    p_s2 = common_center + np.array([0.0, 0.0, -5.0])
    sdf_ps1 = np.dot(pts_coords - p_s1, np.array([0.0, 0.0, 1.0]))
    sdf_ps2 = np.dot(pts_coords - p_s2, np.array([0.0, 0.0, -1.0]))
    sdf_hole_small = np.maximum(sdf_c2, sdf_ps1)
    sdf_hole_small = np.maximum(sdf_hole_small, sdf_ps2)
    
    # --- 4. 第三圓柱：止檔階擴大段 (半徑 3.0) ---
    # 不對稱切面：一個平面比大直徑更靠近中心 (例如 Z = ±1.5)，另一個與小直徑相同 (Z = ±5.0)
    sdf_c3 = np.maximum(r_dist - radius_3, z_dist - (height_3 / 2.0))
    p_step1 = common_center + np.array([0.0, 0.0, 1.5])  # 更靠近中心
    p_step2 = common_center + np.array([0.0, 0.0, -5.0]) # 與小直徑相同
    sdf_pstep1 = np.dot(pts_coords - p_step1, np.array([0.0, 0.0, 1.0]))
    sdf_pstep2 = np.dot(pts_coords - p_step2, np.array([0.0, 0.0, -1.0]))
    sdf_hole_step = np.maximum(sdf_c3, sdf_pstep1)
    sdf_hole_step = np.maximum(sdf_hole_step, sdf_pstep2)
    
    # --- 5. 執行最終複合成形 CSG 布林差集 ---
    # 主體 差集 (小貫通孔 聯集 止檔擴大段)
    sdf_all_holes = np.minimum(sdf_hole_small, sdf_hole_step)
    sdf_final = np.maximum(sdf_body, -sdf_all_holes)
    
    # 6. 建立 PyVista ImageData 並萃取 0.0 等值面
    grid = pv.ImageData()
    grid.dimensions = np.array([nx, ny, nz])
    grid.origin = [-grid_range, -grid_range, -grid_range]
    grid.spacing = [voxel_size, voxel_size, voxel_size]
    grid.point_data["SDF_Value"] = sdf_final.astype(np.float32)
    
    contour_mesh = grid.contour([0.0], scalars="SDF_Value")
    
    log("=== 止檔階三圓柱複合套筒計算完成，正在啟動 3D 渲染視覺化 ===")
    
    plotter = pv.Plotter()
    plotter.set_background('slate_gray')
    
    plotter.add_mesh(contour_mesh, color='cyan', opacity=0.95, label="Sleeve with Stop Step (Triple Cylinders)")
    
    plotter.add_bounding_box()
    plotter.add_axes()
    plotter.add_legend()
    plotter.show()

if __name__ == "__main__":
    verify_triple_cylinder_step_sleeve()