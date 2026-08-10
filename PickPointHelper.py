import pyvista as pv
import argparse
import os
import numpy as np

def main(stl_path):
    if not os.path.exists(stl_path):
        print(f"錯誤：找不到檔案 {stl_path}")
        return
        
    print(f"正在載入模型: {stl_path}")
    mesh = pv.read(stl_path)
    
    plotter = pv.Plotter(window_size=[1024, 768])
    plotter.set_background('slate_gray')
    plotter.add_mesh(mesh, color='white', opacity=0.6, label="Dental Model")
    
    print("\n[精準選取說明]")
    print("1. 請將視角轉到牙齒的「外側面（頰側/咬合面）」。")
    print("2. 按住 'r' 鍵不放，用滑鼠左鍵點擊目標牙齦/缺牙位置。")
    print("3. 系統會自動計算射線與表面的最近交點！\n")
    
    def precise_pick_callback(point, actor=None):
        # 修正：確保傳入的是長度為 3 的一維 list/tuple
        pt_3d = [float(point[0]), float(point[1]), float(point[2])]
        closest_idx = mesh.find_closest_point(pt_3d)
        surface_pt = mesh.points[closest_idx]
        
        print("\n" + "="*40)
        print(f" 🎯 修正後的表面精準座標 (X, Y, Z):")
        print(f" X = {surface_pt[0]:.3f}")
        print(f" Y = {surface_pt[1]:.3f}")
        print(f" Z = {surface_pt[2]:.3f}")
        print("="*40 + "\n")
        
        plotter.add_mesh(pv.PolyData(surface_pt), color='lime', point_size=18, render_points_as_spheres=True)

    plotter.enable_point_picking(callback=precise_pick_callback, show_point=True, point_size=12, color='red')
    plotter.add_legend()
    plotter.show(interactive=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Precise Surface Point Picker")
    parser.add_argument("--stl", type=str, default=r"F:\AI\OpenedFrameSurgicalGuide\data\upper_mod.stl")
    args = parser.parse_args()
    main(args.stl)