import numpy as np
import networkx as nx
import trimesh
from scipy.interpolate import splprep, splev

class OpenFrameRouter:
    def __init__(self, mesh_path, voxel_size=0.5, safety_margin=1.2):
        """
        初始化尋路器
        :param mesh_path: 口掃模型 STL 路徑
        :param voxel_size: 體素解析度 (mm)。PoC 建議設 0.5mm 兼顧速度與精度
        :param safety_margin: 導板骨架距離牙齒的最小安全間隙 (mm)
        """
        print("1. 載入網格模型...")
        self.mesh = trimesh.load(mesh_path)
        self.voxel_size = voxel_size
        self.safety_margin = safety_margin
        
        # 建立 3D 空間邊界包圍盒 (外擴 10mm 確保導板有空間生長)
        bounds = self.mesh.bounds
        self.min_bound = bounds[0] - 10.0
        self.max_bound = bounds[1] + 10.0
        
        # 計算 3D Grid 的維度大小
        self.shape = np.ceil((self.max_bound - self.min_bound) / self.voxel_size).astype(int)
        
        self.graph = None
        self.sdf_points = None

    def _coord_to_idx(self, coord):
        """將實際 3D 物理座標 (mm) 轉為 Graph 的整數索引"""
        idx = np.round((coord - self.min_bound) / self.voxel_size).astype(int)
        return tuple(np.clip(idx, 0, self.shape - 1))

    def _idx_to_coord(self, idx):
        """將 Graph 的整數索引轉回 3D 物理座標 (mm)"""
        return np.array(idx) * self.voxel_size + self.min_bound

    def build_sdf_and_graph(self):
        """
        建立離散 SDF 空間與 NetworkX 尋路圖
        """
        print("2. 建立 3D 體素空間與 SDF 計算...")
        # 產生所有體素的中心點座標
        x = np.linspace(self.min_bound[0], self.max_bound[0], self.shape[0])
        y = np.linspace(self.min_bound[1], self.max_bound[1], self.shape[1])
        z = np.linspace(self.min_bound[2], self.max_bound[2], self.shape[2])
        xv, yv, zv = np.meshgrid(x, y, z, indexing='ij')
        
        self.sdf_points = np.vstack([xv.ravel(), yv.ravel(), zv.ravel()]).T
        
        # 使用 Trimesh 查詢每個體素點到網格的最短距離 (此為 Unsigned Distance)
        # 註: PoC 為求速度，我們直接使用最近點距離，若距離小於 margin 即視為禁區
        _, distances, _ = trimesh.proximity.closest_point(self.mesh, self.sdf_points)
        distances = distances.reshape(self.shape)

        print("3. 建構 NetworkX 3D 圖論空間 (剃除碰撞禁區)...")
        self.graph = nx.Graph()
        
        # 遍歷 3D Grid 建立節點與邊 (採用 6-連通 或 26-連通)
        # 這裡為了 PoC 速度示範 6-連通 (上下左右前後)
        for i in range(self.shape[0]):
            for j in range(self.shape[1]):
                for k in range(self.shape[2]):
                    # 如果距離牙齒太近，視為碰撞障礙物，不加入 Graph (挖空節點)
                    dist = distances[i, j, k]
                    if dist < self.safety_margin:
                        continue
                        
                    node_id = (i, j, k)
                    self.graph.add_node(node_id)
                    
                    # 定義尋路權重 (Cost Function)
                    # 離牙齒越遠，權重越高，強迫導板貼著安全邊界走，而不致於飄到半空中
                    node_weight = 1.0 + (dist * 0.5) 
                    
                    # 建立相鄰連線
                    neighbors = [(i-1, j, k), (i, j-1, k), (i, j, k-1)]
                    for neighbor in neighbors:
                        if self.graph.has_node(neighbor):
                            self.graph.add_edge(node_id, neighbor, weight=node_weight)

    def find_path(self, start_pt, end_pt):
        """
        使用 A* 演算法在 SDF 空間中尋找最優避障路徑
        """
        print("4. 執行 A* 空間避障尋路...")
        start_idx = self._coord_to_idx(start_pt)
        end_idx = self._coord_to_idx(end_pt)
        
        # 確保起終點不在障礙物內 (若在障礙物內，找最近的合法節點替代)
        if not self.graph.has_node(start_idx) or not self.graph.has_node(end_idx):
            raise ValueError("起點或終點位於碰撞禁區內，請調整座標或 Safety Margin！")

        # 啟發式函數：歐氏距離
        def heuristic(u, v):
            return np.linalg.norm(np.array(u) - np.array(v)) * self.voxel_size

        # 執行 A* 尋路
        path_indices = nx.astar_path(self.graph, start_idx, end_idx, 
                                     heuristic=heuristic, weight='weight')
        
        # 將索引轉回 3D 物理座標
        path_coords = np.array([self._idx_to_coord(idx) for idx in path_indices])
        return path_coords

    def smooth_path_bspline(self, path_coords, smoothness=2.0):
        """
        將 A* 產出的折線路徑透過 B-Spline 進行 C2 連續平滑化
        """
        print("5. 執行 B-Spline 曲線平滑...")
        # 移除重複點避免 Spline 報錯
        path_coords = np.unique(path_coords, axis=0)
        
        tck, u = splprep([path_coords[:,0], path_coords[:,1], path_coords[:,2]], s=smoothness, k=3)
        u_new = np.linspace(0, 1, 100) # 取樣 100 個平滑點
        smooth_x, smooth_y, smooth_z = splev(u_new, tck)
        
        return np.vstack([smooth_x, smooth_y, smooth_z]).T

# ================= 測試區與視覺化 =================
if __name__ == "__main__":
    import pyvista as pv
    import time
    
    # [請替換] 填入你手邊實際的口掃 STL 檔案路徑
    # 如果網格太大，建議先降面到 2萬面 以內以加速 PoC 測試
    test_stl_path = "your_jaw_scan.stl" 
    
    print(f"--- 開始 Open-Frame 尋路測試 ---")
    start_time = time.time()
    
    try:
        # 1. 建立 Router 物件 (設定安全間隙 1.5mm)
        router = OpenFrameRouter(test_stl_path, voxel_size=0.5, safety_margin=1.5)
        router.build_sdf_and_graph()
        
        # 2. 設定起點與終點 (請依據你的 STL 座標系，指定兩個在牙齒外側的座標)
        # 例如: start_sleeve = 植體套管位置, end_rest_pad = 另一側牙齒高點
        # 以下為示意座標，請務必替換為接近你 STL 的空間座標
        start_sleeve = np.array([20.0, -10.0, 5.0]) 
        end_rest_pad = np.array([-20.0, -15.0, 5.0])
        
        # 3. 尋路與平滑
        rough_path = router.find_path(start_sleeve, end_rest_pad)
        smooth_path = router.smooth_path_bspline(rough_path)
        
        print(f"--- 計算完成！耗時: {time.time() - start_time:.2f} 秒 ---")
        
        # 4. PyVista 3D 視覺化
        print("啟動 3D 渲染視窗...")
        plotter = pv.Plotter()
        
        # 載入並渲染牙齒網格 (半透明白色)
        mesh_pv = pv.read(test_stl_path)
        plotter.add_mesh(mesh_pv, color='white', opacity=0.6, show_edges=False)
        
        # 將平滑路徑轉為 Spline，並直接生成半徑 1.75mm (直徑 3.5mm) 的圓管 (Tube)
        spline = pv.Spline(smooth_path, len(smooth_path))
        tube = spline.tube(radius=1.75)
        plotter.add_mesh(tube, color='orange', smooth_shading=True) # 經典導板橘色
        
        # 標示起點(紅)與終點(藍)
        plotter.add_mesh(pv.Sphere(radius=1.0, center=start_sleeve), color='red')
        plotter.add_mesh(pv.Sphere(radius=1.0, center=end_rest_pad), color='blue')
        
        plotter.show()
        
    except FileNotFoundError:
        print(f"找不到檔案 {test_stl_path}，請確認 STL 路徑是否正確。")
    except Exception as e:
        print(f"發生錯誤: {e}")