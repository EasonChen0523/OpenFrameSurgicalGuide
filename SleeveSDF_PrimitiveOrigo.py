import numpy as np
import pyvista as pv
import time

def log(msg):
    t = time.strftime("%H:%M:%S", time.localtime())
    print(f"[{t}] {msg}", flush=True)

def verify_primitive_cylinder_sdf():
    log("=== 開始建構座標系原點、沿 Z 軸之基礎圓柱 SDF ===")
    
    radius = 5.0       # 半徑
    half_height = 10.0 # 半高 (總高 20，從 z = -10 到 z = 10)
    
    voxel_size = 0.4
    grid_range = 15.0
    
    x = np.linspace(-grid_range, grid_range, int(2 * grid_range / voxel_size) + 1)
    y = np.linspace(-grid_range, grid_range, int(2 * grid_range / voxel_size) + 1)
    z = np.linspace(-grid_range, grid_range, int(2 * grid_range / voxel_size) + 1)
    nx, ny, nz = len(x), len(y), len(z)
    
    log(f"建構 3D 空間格子 (Voxel Grid: {nx} x {ny} x {nz}, 解析度: {voxel_size}mm)...")
    
    xv, yv, zv = np.meshgrid(x, y, z, indexing='ij')
    pts_coords = np.column_stack([xv.ravel(), yv.ravel(), zv.ravel()])
    
    # 計算解析式帶符號距離場 (Analytical SDF)
    r_dist = np.sqrt(pts_coords[:, 0]**2 + pts_coords[:, 1]**2)
    z_dist = np.abs(pts_coords[:, 2])
    
    sdf_infinite_cyl = r_dist - radius
    sdf_caps = z_dist - half_height
    sdf_cylinder = np.maximum(sdf_infinite_cyl, sdf_caps)
    
    grid = pv.ImageData()
    grid.dimensions = np.array([nx, ny, nz])
    grid.origin = [-grid_range, -grid_range, -grid_range]
    grid.spacing = [voxel_size, voxel_size, voxel_size]
    grid.point_data["SDF_Value"] = sdf_cylinder.astype(np.float32)
    
    log("=== 基礎圓柱 SDF 建構完成，正在啟動 3D 等值面與體積渲染視覺化 ===")
    
    plotter = pv.Plotter()
    plotter.set_background('slate_gray')
    
    # 1. 萃取 SDF = 0.0 的精準邊界等值面（這會直接畫出三維實體圓柱外殼）
    contour_mesh = grid.contour([0.0], scalars="SDF_Value")
    plotter.add_mesh(contour_mesh, color='cyan', opacity=0.9, label="SDF Isosurface (SDF=0)")
    
    # 2. 顯示網格邊界框與座標軸供對照
    plotter.add_bounding_box()
    plotter.add_axes()
    plotter.add_legend()
    plotter.show()

if __name__ == "__main__":
    verify_primitive_cylinder_sdf()