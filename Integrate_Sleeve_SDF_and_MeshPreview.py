import numpy as np
import pyvista as pv
import json
import os
import argparse
import time

def log(msg):
    t = time.strftime("%H:%M:%S", time.localtime())
    print(f"[{t}] {msg}", flush=True)

def build_traditional_mesh_sleeve(center, vector, spec):
    """
    建立傳統網格複合套筒（包含外固持環、貫通孔與物理止檔階）
    """
    c = np.array(center, dtype=float)
    v = np.array(vector, dtype=float)
    v = v / (np.linalg.norm(v) + 1e-6)
    
    offset = spec.get("platform_offset", 3.0)
    height = spec.get("height", 5.0)
    outer_d = spec.get("outer_diameter", 4.0)
    inner_d = spec.get("inner_diameter", 2.3)
    
    has_stopper = spec.get("has_stopper", True)
    stopper_id = spec.get("stopper_inner_diameter", 2.0)
    stopper_h = spec.get("stopper_height", 2.0)
    
    sleeve_bottom = c + v * offset
    sleeve_top = sleeve_bottom + v * height
    mid_center = (sleeve_bottom + sleeve_top) / 2.0
    
    # 1. 外殼主體
    cylinder_outer = pv.Cylinder(
        center=mid_center,
        direction=v,
        radius=outer_d / 2.0,
        height=height,
        resolution=32
    )
    
    meshes_to_return = [cylinder_outer]
    
    # 2. 內部通道與止檔階
    if has_stopper and stopper_h < height:
        h_lower = stopper_h
        center_lower = sleeve_bottom + v * (h_lower / 2.0)
        lumen_lower = pv.Cylinder(
            center=center_lower,
            direction=v,
            radius=stopper_id / 2.0,
            height=h_lower * 1.05,
            resolution=32
        )
        
        h_upper = height - stopper_h
        center_upper = sleeve_bottom + v * stopper_h + v * (h_upper / 2.0)
        lumen_upper = pv.Cylinder(
            center=center_upper,
            direction=v,
            radius=inner_d / 2.0,
            height=h_upper * 1.05,
            resolution=32
        )
        meshes_to_return.extend([lumen_lower, lumen_upper])
    else:
        drill_lumen = pv.Cylinder(
            center=mid_center,
            direction=v,
            radius=inner_d / 2.0,
            height=height * 1.2,
            resolution=32
        )
        meshes_to_return.append(drill_lumen)
        
    return meshes_to_return

def build_sdf_sleeve_grid(center, vector, spec, voxel_size=0.1, grid_range=15.0):
    c = np.array(center, dtype=float)
    v = np.array(vector, dtype=float)
    v = v / (np.linalg.norm(v) + 1e-6)
    
    offset = spec.get("platform_offset", 3.0)
    height = spec.get("height", 5.0)
    
    outer_d = spec.get("outer_diameter", 4.0)
    inner_d = spec.get("inner_diameter", 2.3)
    has_stopper = spec.get("has_stopper", True)
    stopper_inner_d = spec.get("stopper_inner_diameter", 2.0) if has_stopper else inner_d
    stopper_h = spec.get("stopper_height", 2.0)
    
    log(f"SDF 參數讀取 -> 外徑: {outer_d}, 內徑(上段): {inner_d}, 止檔階內徑(下段): {stopper_inner_d}, 止檔高: {stopper_h}")
    
    x = np.linspace(-grid_range, grid_range, int(2 * grid_range / voxel_size) + 1)
    y = np.linspace(-grid_range, grid_range, int(2 * grid_range / voxel_size) + 1)
    z = np.linspace(-grid_range, grid_range, int(2 * grid_range / voxel_size) + 1)
    nx, ny, nz = len(x), len(y), len(z)
    
    xv, yv, zv = np.meshgrid(x, y, z, indexing='ij')
    pts_coords = np.column_stack([xv.ravel(), yv.ravel(), zv.ravel()])
        
    radius_1 = outer_d / 2.0
    radius_upper = inner_d / 2.0
    radius_lower = stopper_inner_d / 2.0
    
    r_dist = np.sqrt(pts_coords[:, 0]**2 + pts_coords[:, 2]**2)
    y_coords = pts_coords[:, 1]
    half_h = height / 2.0
    
    # 1. 外殼主體 SDF (外部 > 0, 內部 < 0)
    sdf_body = np.maximum(r_dist - radius_1, np.maximum(y_coords - half_h, -y_coords - half_h))
    
    # 2. 全長貫通的小直徑孔洞 (直接以 stopper_inner_d 作為基準，貫穿整個高度)
    # 這樣能確保底部的 stopper_inner_diameter 圓柱百分之百被挖掉
    sdf_hole_lower = np.maximum(r_dist - radius_lower, np.maximum(y_coords - (half_h + 0.1), -y_coords - (half_h + 0.1)))
    
    # 3. 上段擴大孔洞 (以 inner_d 為直徑，從 stopper_h 處一直延伸到頂部)
    upper_bottom_limit = -half_h + stopper_h
    sdf_hole_upper = np.maximum(r_dist - radius_upper, np.maximum(y_coords - (half_h + 0.1), -(y_coords - upper_bottom_limit)))
    
    # 4. 連續序列布林差集：
    # 先從外殼減去貫通的下段小直徑孔（形成全長的底孔），再減去上段擴大孔（形成上大下小的止檔階）
    sdf_step1 = np.maximum(sdf_body, -sdf_hole_lower)
    sdf_final = np.maximum(sdf_step1, -sdf_hole_upper)

    grid = pv.ImageData()
    grid.dimensions = np.array([nx, ny, nz])
    grid.origin = [-grid_range, -grid_range, -grid_range]
    grid.spacing = [voxel_size, voxel_size, voxel_size]
    grid.point_data["SDF_Value"] = sdf_final.astype(np.float32)
    
    contour = grid.contour([0.0], scalars="SDF_Value")
    
    default_dir = np.array([0.0, 1.0, 0.0])
    axis = np.cross(default_dir, v)
    axis_norm = np.linalg.norm(axis)
    
    if axis_norm > 1e-6:
        axis = axis / axis_norm
        angle = np.degrees(np.arccos(np.clip(np.dot(default_dir, v), -1.0, 1.0)))
        contour.rotate_vector(axis, angle, inplace=True)
    elif np.dot(default_dir, v) < 0:
        contour.rotate_x(180, inplace=True)
        
    sleeve_center = c + v * (offset + height / 2.0)
    contour.translate(sleeve_center, inplace=True)
    
    return contour

def main(json_path, stl_path):
    log(f"載入套筒參數設定檔: {json_path}")
    if not os.path.exists(json_path):
        log(f"錯誤：找不到參數檔 {json_path}")
        return
        
    with open(json_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
        
    global_spec = config["sleeve_standard_spec"]
    sites = config["implant_sites"]
    
    log(f"載入水密口掃模型: {stl_path}")
    if not os.path.exists(stl_path):
        log(f"錯誤：找不到 STL 檔案 {stl_path}")
        return
        
    dental_mesh = pv.read(stl_path)
    
    plotter = pv.Plotter()
    plotter.set_background('slate_gray')
    
    # 渲染口掃模型
    plotter.add_mesh(dental_mesh, color='white', opacity=0.3, label="Water-tight Dental Model")
    
    for site in sites:
        site_id = site["site_id"]
        pt = site["platform_center"]
        vector = site["insertion_vector"]
        
        log(f"正在建構第 {site_id} 號植牙位套筒（雙軌對比驗證），中心: {pt}")
        
        site_spec = global_spec.copy()
        site_spec.update(site)
        
        # 標記平台中心
        point_cloud = pv.PolyData(np.array([pt]))
        plotter.add_mesh(point_cloud, color='red', point_size=10, render_points_as_spheres=True, label=f"Platform Center #{site_id}" if site_id == 1 else "")
        
        ## 軌道 A：傳統網格幾何渲染
        #mesh_parts = build_traditional_mesh_sleeve(pt, vector, site_spec)
        #plotter.add_mesh(mesh_parts[0], color='yellow', opacity=0.3, style='wireframe', label=f"Traditional Mesh Sleeve #{site_id}" if site_id == 1 else "")
        #for lumen in mesh_parts[1:]:
        #    plotter.add_mesh(lumen, color='orange', opacity=0.5)
            
        # 軌道 B：SDF 等值面渲染
        sdf_mesh = build_sdf_sleeve_grid(pt, vector, site_spec)
        plotter.add_mesh(sdf_mesh, color='cyan', opacity=0.85, label=f"SDF Isosurface Sleeve #{site_id}" if site_id == 1 else "")

    plotter.add_legend()
    log("=== 傳統網格與 SDF 等值面雙軌對比視覺化就緒 ===")
    plotter.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dual-track Preview: Traditional Mesh vs SDF Sleeve")
    parser.add_argument("--json", type=str, default=r"F:\AI\OpenedFrameSurgicalGuide\data\upper_mod_sleeve_params.json")
    parser.add_argument("--stl", type=str, default=r"F:\AI\OpenedFrameSurgicalGuide\data\upper_mod.stl")
    args = parser.parse_args()
    main(args.json, args.stl)