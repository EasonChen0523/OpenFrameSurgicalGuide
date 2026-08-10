import numpy as np
import pyvista as pv
import time

def log(msg):
    t = time.strftime("%H:%M:%S", time.localtime())
    print(f"[{t}] {msg}", flush=True)

def verify_plane_cut_cylinder_sdf():
    log("=== 開始建構圓柱與平行端面之雙對稱平面差集 SDF (單一 0.0 等值面) ===")
    
    radius = 5.0       # 圓柱半徑
    half_height = 10.0 # 半高
    
    voxel_size = 0.4
    grid_range = 15.0
    
    x = np.linspace(-grid_range, grid_range, int(2 * grid_range / voxel_size) + 1)
    y = np.linspace(-grid_range, grid_range, int(2 * grid_range / voxel_size) + 1)
    z = np.linspace(-grid_range, grid_range, int(2 * grid_range / voxel_size) + 1)
    nx, ny, nz = len(x), len(y), len(z)
    
    log(f"建構 3D 空間格子 (Voxel Grid: {nx} x {ny} x {nz}, 解析度: {voxel_size}mm)...")
    
    xv, yv, zv = np.meshgrid(x, y, z, indexing='ij')
    pts_coords = np.column_stack([xv.ravel(), yv.ravel(), zv.ravel()])
    
    # 1. 基礎圓柱 SDF
    r_dist = np.sqrt(pts_coords[:, 0]**2 + pts_coords[:, 1]**2)
    z_dist = np.abs(pts_coords[:, 2])
    sdf_infinite_cyl = r_dist - radius
    sdf_caps = z_dist - half_height
    sdf_cylinder = np.maximum(sdf_infinite_cyl, sdf_caps)
    
    # 2. 定義平行於圓柱端面的雙切割平面 SDF
    p1 = np.array([0.0, 0.0, 3.0])
    n1 = np.array([0.0, 0.0, 1.0])
    sdf_plane1 = np.dot(pts_coords - p1, n1)
    
    p2 = np.array([0.0, 0.0, -3.0])
    n2 = np.array([0.0, 0.0, -1.0])
    sdf_plane2 = np.dot(pts_coords - p2, n2)
    
    # 3. 執行雙重 CSG 差集運算
    sdf_cut = np.maximum(sdf_cylinder, sdf_plane1)
    sdf_cut = np.maximum(sdf_cut, sdf_plane2)
    
    # 4. 建立 PyVista ImageData
    grid = pv.ImageData()
    grid.dimensions = np.array([nx, ny, nz])
    grid.origin = [-grid_range, -grid_range, -grid_range]
    grid.spacing = [voxel_size, voxel_size, voxel_size]
    grid.point_data["SDF_Value"] = sdf_cut.astype(np.float32)
    
    # 萃取單一 0.0 等值面（絕對實體邊界）
    contour_mesh = grid.contour([0.0], scalars="SDF_Value")
    
    log("=== 單一等值面萃取完成，正在啟動 3D 渲染視覺化 ===")
    
    plotter = pv.Plotter()
    plotter.set_background('slate_gray')
    
    plotter.add_mesh(contour_mesh, color='orange', opacity=0.9, label="Cylinder Cut by Z-Planes (Isosurface 0.0)")
    
    plotter.add_bounding_box()
    plotter.add_axes()
    plotter.add_legend()
    plotter.show()

if __name__ == "__main__":
    verify_plane_cut_cylinder_sdf()