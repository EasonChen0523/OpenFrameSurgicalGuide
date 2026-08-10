import pyvista as pv
import json
import os
import argparse
import numpy as np

def log(msg):
    import time
    t = time.strftime("%H:%M:%S", time.localtime())
    print(f"[{t}] {msg}", flush=True)

def create_advanced_sleeve_mesh(center, vector, spec):
    """
    根據全域或獨立覆蓋參數，建構包含外固持環、主鑽孔通道與內部物理止階（Stopper）的幾何物件
    """
    c = np.array(center)
    v = np.array(vector)
    v = v / (np.linalg.norm(v) + 1e-6)
    
    offset = spec.get("platform_offset", 3.0)
    height = spec.get("height", 5.0)
    inner_d = spec.get("inner_diameter", 2.3)
    outer_d = spec.get("outer_diameter", 4.0)
    
    has_stopper = spec.get("has_stopper", False)
    stopper_id = spec.get("stopper_inner_diameter", 2.0)
    stopper_h = spec.get("stopper_height", 2.0)
    
    sleeve_bottom = c + v * offset
    sleeve_top = sleeve_bottom + v * height
    mid_center = (sleeve_bottom + sleeve_top) / 2.0
    
    # 1. 建立外環幾何 (Housing)
    cylinder_outer = pv.Cylinder(
        center=mid_center,
        direction=v,
        radius=outer_d / 2.0,
        height=height,
        resolution=32
    )
    
    meshes_to_return = [cylinder_outer]
    
    # 2. 建立內部鑽孔通道與物理止檔
    if has_stopper and stopper_h < height:
        # 下段通道（從底部到止檔高度：使用較小的縮減內徑）
        h_lower = stopper_h
        center_lower = sleeve_bottom + v * (h_lower / 2.0)
        lumen_lower = pv.Cylinder(
            center=center_lower,
            direction=v,
            radius=stopper_id / 2.0,
            height=h_lower * 1.05,
            resolution=32
        )
        
        # 上段通道（從止檔高度到頂部：使用標準內徑）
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
        # 無止檔時維持標準通孔
        drill_lumen = pv.Cylinder(
            center=mid_center,
            direction=v,
            radius=inner_d / 2.0,
            height=height * 1.2,
            resolution=32
        )
        meshes_to_return.append(drill_lumen)
        
    return meshes_to_return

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
    
    # 1. 渲染口掃模型
    plotter.add_mesh(dental_mesh, color='white', opacity=0.4, label="Water-tight Dental Model")
    
    # 2. 迴圈渲染每一個植牙預定位的套筒與平台中心點
    for site in sites:
        site_id = site["site_id"]
        pt = site["platform_center"]
        
        log(f"正在建立第 {site_id} 號植牙位套筒 (含物理止檔評估)，平台中心: {pt}")
        
        # 合併全域規格與該站點的獨立參數覆蓋
        site_spec = global_spec.copy()
        site_spec.update(site)
        
        # 繪製平台中心點標記
        point_cloud = pv.PolyData(np.array([pt]))
        plotter.add_mesh(point_cloud, color='red', point_size=10, render_points_as_spheres=True, label=f"Platform Center #{site_id}" if site_id == 1 else "")
        
        # 取得套筒網格元件清單 [outer_housing, lumen_lower, lumen_upper (或 single lumen)]
        sleeve_meshes = create_advanced_sleeve_mesh(pt, site["insertion_vector"], site_spec)
        
        # 渲染外環（半透明青色）與內部通道/止檔（黃色穿透）
        plotter.add_mesh(sleeve_meshes[0], color='cyan', opacity=0.75, label=f"Sleeve Housing #{site_id}" if site_id == 1 else "")
        for mesh_lumen in sleeve_meshes[1:]:
            plotter.add_mesh(mesh_lumen, color='yellow', opacity=0.5)

    plotter.add_legend()
    log("=== 具備物理止檔設計的套筒模擬預覽就緒 ===")
    plotter.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preview Implant Sleeves with Physical Stopper")
    parser.add_argument("--json", type=str, default=r"F:\AI\OpenedFrameSurgicalGuide\data\upper_mod_sleeve_params.json")
    parser.add_argument("--stl", type=str, default=r"F:\AI\OpenedFrameSurgicalGuide\data\upper_mod.stl")
    args = parser.parse_args()
    main(args.json, args.stl)