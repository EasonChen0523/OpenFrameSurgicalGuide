import numpy as np
import networkx as nx
from scipy.spatial import cKDTree
from scipy.interpolate import splprep, splev
import pyvista as pv
import skimage.measure
import time
import os

class PointCloudRouter:
    def __init__(self, pts_path, voxel_size=0.5, safety_margin=1.5):
        print(f"1. 讀取 AI 點雲檔案: {pts_path}...")
        self.voxel_size = voxel_size
        self.safety_margin = safety_margin
        
        try:
            data = np.loadtxt(pts_path, delimiter=None)
        except ValueError:
            data = np.loadtxt(pts_path, delimiter=',')
            
        points = data[:, :3]
        labels = data[:, 3]
        
        self.all_points = points
        self.all_labels = labels
        
        crown_mask = labels != -1.0
        self.crown_points = points[crown_mask]
        print(f"   -> 成功過濾背景，載入 {len(self.crown_points)} 個牙冠點。")
        
        self.min_bound = np.min(self.crown_points, axis=0) - 10.0
        self.max_bound = np.max(self.crown_points, axis=0) + 10.0
        self.shape = np.ceil((self.max_bound - self.min_bound) / self.voxel_size).astype(int)
        
        self.graph = None
        self.sdf_points = None

    def get_rest_pad_coord(self, tooth_label, offset_z=1.75):
        tooth_label = float(tooth_label)
        mask = self.all_labels == tooth_label
        tooth_points = self.all_points[mask]
        
        if len(tooth_points) == 0:
            raise ValueError(f"找不到標籤為 {int(tooth_label)} 的點雲！")
            
        if 0 <= tooth_label <= 15:
            occlusal_idx = np.argmin(tooth_points[:, 2])
            direction = -1.0
            jaw_name = "上顎"
        elif 16 <= tooth_label <= 31:
            occlusal_idx = np.argmax(tooth_points[:, 2])
            direction = 1.0
            jaw_name = "下顎"
        else:
            raise ValueError(f"標籤異常：{tooth_label}")
            
        rest_pad_pt = tooth_points[occlusal_idx]
        safe_rest_pad = rest_pad_pt + np.array([0.0, 0.0, direction * offset_z])
        
        print(f"   -> 成功定位 {jaw_name} 牙位 {int(tooth_label)} 支撐點: {safe_rest_pad}")
        return safe_rest_pad

    def _coord_to_idx(self, coord):
        idx = np.round((coord - self.min_bound) / self.voxel_size).astype(int)
        return tuple(np.clip(idx, 0, self.shape - 1))

    def _idx_to_coord(self, idx):
        return np.array(idx) * self.voxel_size + self.min_bound

    def build_distance_field_and_graph(self):
        print("2. 建立 KDTree 空間與無符號距離場 (UDF)...")
        x = np.linspace(self.min_bound[0], self.max_bound[0], self.shape[0])
        y = np.linspace(self.min_bound[1], self.max_bound[1], self.shape[1])
        z = np.linspace(self.min_bound[2], self.max_bound[2], self.shape[2])
        xv, yv, zv = np.meshgrid(x, y, z, indexing='ij')
        
        self.sdf_points = np.vstack([xv.ravel(), yv.ravel(), zv.ravel()]).T
        
        tree = cKDTree(self.crown_points)
        distances, _ = tree.query(self.sdf_points, workers=-1) 
        distances = distances.reshape(self.shape)

        print("3. 建構 NetworkX 3D 圖論空間 (啟用 26-連通與對角線權重)...")
        self.graph = nx.Graph()
        
        directions = [
            (-1, 0, 0), (0, -1, 0), (0, 0, -1),
            (-1, -1, 0), (-1, 1, 0), (-1, 0, -1), (-1, 0, 1), (0, -1, -1), (0, -1, 1),
            (-1, -1, -1), (-1, -1, 1), (-1, 1, -1), (-1, 1, 1)
        ]
        
        for i in range(self.shape[0]):
            for j in range(self.shape[1]):
                for k in range(self.shape[2]):
                    dist = distances[i, j, k]
                    if dist < self.safety_margin:
                        continue
                        
                    node_id = (i, j, k)
                    self.graph.add_node(node_id)
                    
                    for di, dj, dk in directions:
                        neighbor = (i + di, j + dj, k + dk)
                        if self.graph.has_node(neighbor):
                            step_dist = np.sqrt(di**2 + dj**2 + dk**2)
                            node_weight = step_dist * (1.0 + (dist * 0.3))
                            self.graph.add_edge(node_id, neighbor, weight=node_weight)

    def find_path(self, start_pt, end_pt):
        start_idx = self._coord_to_idx(start_pt)
        end_idx = self._coord_to_idx(end_pt)
        
        if not self.graph.has_node(start_idx) or not self.graph.has_node(end_idx):
            raise ValueError("起點或終點位於碰撞禁區內！")

        def heuristic(u, v):
            return np.linalg.norm(np.array(u) - np.array(v)) * self.voxel_size

        path_indices = nx.astar_path(self.graph, start_idx, end_idx, heuristic=heuristic, weight='weight')
        return np.array([self._idx_to_coord(idx) for idx in path_indices])

    def smooth_path_bspline(self, path_coords, smoothness=3.0, tube_radius=1.75, tissue_offset=0.15):
        path_coords = np.unique(path_coords, axis=0)
        num_points = len(path_coords)
        
        if num_points > 10:
            sample_indices = np.linspace(0, num_points - 1, num=max(5, num_points // 6)).astype(int)
            path_coords = path_coords[sample_indices]
            
        tck, u = splprep([path_coords[:,0], path_coords[:,1], path_coords[:,2]], s=smoothness, k=3)
        u_new = np.linspace(0, 1, 300)
        smooth_x, smooth_y, smooth_z = splev(u_new, tck)
        smooth_pts = np.vstack([smooth_x, smooth_y, smooth_z]).T
        
        min_safe_dist = tube_radius + tissue_offset 
        tree = cKDTree(self.crown_points)
        dists, indices = tree.query(smooth_pts)
        
        collision_count = 0
        for i in range(len(smooth_pts)):
            if dists[i] < min_safe_dist:
                collision_count += 1
                closest_crown_pt = self.crown_points[indices[i]]
                repel_vector = smooth_pts[i] - closest_crown_pt
                norm = np.linalg.norm(repel_vector)
                if norm > 1e-6:
                    repel_vector /= norm
                else:
                    repel_vector = np.array([0.0, 0.0, 1.0]) 
                smooth_pts[i] = closest_crown_pt + (repel_vector * min_safe_dist)
                
        if collision_count > 0:
            print(f"   -> 偵測到 {collision_count} 處 B-Spline 切彎碰撞，已完成法向推回校正。")
            
        return smooth_pts

    def fuse_paths_to_watertight_mesh(self, paths, radius=1.75, blend_k=2.0, hole_center=None, hole_radius=2.6, hub_radius=3.8):
        print("6. 執行 SDF 平滑聯集與中心樞紐建立...")
        
        def smin(a, b, k):
            h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
            return np.minimum(a, b) - k * h * (1.0 - h)

        global_sdf = None
        
        # 1. 融合三條手臂
        for i, path in enumerate(paths):
            print(f"   -> 正在融合第 {i+1}/{len(paths)} 條骨架...")
            tree = cKDTree(path)
            d, _ = tree.query(self.sdf_points, workers=-1)
            path_sdf = d - radius
            
            if i == 0:
                global_sdf = path_sdf
            else:
                global_sdf = smin(global_sdf, path_sdf, k=blend_k)
                
        # 2. 建立封閉中心樞紐 (Capped Hub)
        if hole_center is not None:
            print(f"   -> 建立半徑 {hub_radius}mm, 總長 10mm 的封閉中心樞紐...")
            dx = self.sdf_points[:, 0] - hole_center[0]
            dy = self.sdf_points[:, 1] - hole_center[1]
            dz = np.abs(self.sdf_points[:, 2] - hole_center[2])
            
            hub_half_height = 5.0
            hub_dxy = np.sqrt(dx**2 + dy**2) - hub_radius
            hub_dz = dz - hub_half_height
            hub_sdf = np.sqrt(np.maximum(hub_dxy, 0)**2 + np.maximum(hub_dz, 0)**2) + np.minimum(np.maximum(hub_dxy, hub_dz), 0.0)
            
            global_sdf = smin(global_sdf, hub_sdf, k=blend_k)
                
        # 3. 執行 CSG 代數差集挖洞
        if hole_center is not None:
            print(f"   -> 執行 SDF 布爾差集，貫穿套管孔洞...")
            hole_half_height = 6.0 
            hole_dxy = np.sqrt(dx**2 + dy**2) - hole_radius
            hole_dz = dz - hole_half_height
            hole_sdf = np.sqrt(np.maximum(hole_dxy, 0)**2 + np.maximum(hole_dz, 0)**2) + np.minimum(np.maximum(hole_dxy, hole_dz), 0.0)
            
            global_sdf = np.maximum(global_sdf, -hole_sdf)

        global_sdf = global_sdf.reshape(self.shape)
        
        print("   -> 執行 Marching Cubes 提取水密實體網格...")
        verts, faces, normals, values = skimage.measure.marching_cubes(
            global_sdf, level=0.0, spacing=(self.voxel_size, self.voxel_size, self.voxel_size)
        )
        verts += self.min_bound
        return verts, faces


# ================= 測試區與視覺化 =================
if __name__ == "__main__":
    test_pts_path = r"F:\Projects\EZCAD2022\Bin\Release\AI\2026-07-30-17-45-26\upper_mod.pts"
    
    if os.path.exists(test_pts_path):
        start_time = time.time()
        
        router = PointCloudRouter(test_pts_path, voxel_size=0.5, safety_margin=1.5)
        router.build_distance_field_and_graph()
        
        try:
            print("\n4. 執行多分支骨架避障尋路...")
            center_sleeve_pt = router.get_rest_pad_coord(3, offset_z=8.0) 
            anchor_1 = router.get_rest_pad_coord(2, offset_z=1.75)
            anchor_2 = router.get_rest_pad_coord(4, offset_z=1.75)
            anchor_3 = router.get_rest_pad_coord(12, offset_z=1.75)
            
            paths_to_fuse = []
            anchors = [anchor_1, anchor_2, anchor_3]
            for i, anchor in enumerate(anchors):
                try:
                    rough_path = router.find_path(center_sleeve_pt, anchor)
                    smooth_path = router.smooth_path_bspline(rough_path, smoothness=3.0)
                    paths_to_fuse.append(smooth_path)
                    print(f"   -> 成功產生第 {i+1} 條避障路徑。")
                except Exception as e:
                    print(f"   -> [警告] 第 {i+1} 條路徑產生失敗: {e}")
                
            if len(paths_to_fuse) == 0:
                print("所有路徑產生失敗，無法建立導板。")
                exit()
                
            verts, faces = router.fuse_paths_to_watertight_mesh(
                paths_to_fuse, radius=1.75, blend_k=2.0,
                hole_center=center_sleeve_pt, hole_radius=2.6, hub_radius=3.8
            )
            
            print(f"--- 演算法計算完成！總耗時: {time.time() - start_time:.2f} 秒 ---")
            
            # PyVista 3D 視覺化與 STL 匯出
            plotter = pv.Plotter()
            plotter.set_background('slate_gray')
            
            point_cloud = pv.PolyData(router.crown_points)
            plotter.add_mesh(point_cloud, color='lightgray', point_size=3.0, opacity=0.8)
            
            faces_pv = np.hstack([np.full((len(faces), 1), 3), faces]).flatten()
            guide_mesh = pv.PolyData(verts, faces_pv)
            plotter.add_mesh(guide_mesh, color='goldenrod', smooth_shading=True)
            
            for anchor in anchors:
                plotter.add_mesh(pv.Sphere(radius=1.0, center=anchor), color='blue')
                
            # [新增] 匯出成標準 STL 檔案供第三方軟體驗證
            output_stl = "surgical_guide_output.stl"
            guide_mesh.save(output_stl)
            print(f"\n✅ 成功匯出水密 STL 檔案: {os.path.abspath(output_stl)}")
            
            plotter.show()
            
        except Exception as e:
            print(f"執行發生錯誤: {e}")