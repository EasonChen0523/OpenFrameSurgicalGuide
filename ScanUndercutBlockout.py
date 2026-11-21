"""口掃模型的體素有號距離倒凹填補。

導板沿著就位方向、從咬合側套上牙齒。某個體素若在就位方向的上游已經碰到口掃實心，
就一併視為實心：也就是從進入側被影子蓋住的區域會被填起來。這樣之後的導板才有機會
沿著同一條路套到位。

網格建在與就位方向對齊的座標系裡，因此方向不必平行座標軸。索引 (i, j, k) 的
世界座標是 ``origin + axes @ (i, j, k) * spacing``。``axes`` 的三欄是網格軸的
單位向量，第三欄就是就位方向；沿著第三軸索引增加的方向填實。

這個模組只產出填補後的距離場。它不修改導板的骨架、支撐臂、套筒或 smin，
也不從導板減去口掃。
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass

import numpy as np
import pyvista as pv
from scipy import ndimage

_MAX_VOXELS = 12_000_000
_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
)


def log(msg: str) -> None:
    stamp = time.strftime("%H:%M:%S", time.localtime())
    print(f"[{stamp}] {msg}", flush=True)


def _format_vec(vec: np.ndarray) -> str:
    return f"[{vec[0]:.6f}, {vec[1]:.6f}, {vec[2]:.6f}]"


@dataclass
class BlockoutGrid:
    """填補後的有號距離。內部為負，單位是毫米。"""

    values: np.ndarray
    origin: np.ndarray
    spacing: np.ndarray
    axes: np.ndarray
    insertion: np.ndarray
    scan_values: np.ndarray

    def world_to_continuous_index(self, point: np.ndarray) -> np.ndarray:
        local = self.axes.T @ (np.asarray(point, dtype=np.float64) - self.origin)
        return local / self.spacing

    def to_image(self, scalars: np.ndarray, name: str = "values") -> pv.ImageData:
        grid = pv.ImageData(
            dimensions=tuple(int(n) for n in scalars.shape),
            spacing=tuple(float(s) for s in self.spacing),
            origin=tuple(float(x) for x in self.origin),
            direction_matrix=np.asarray(self.axes, dtype=np.float64),
        )
        grid.point_data[name] = np.ravel(np.asarray(scalars), order="F")
        return grid


def load_scan_mesh(path: str) -> pv.PolyData:
    mesh = pv.read(path)
    if not isinstance(mesh, pv.PolyData):
        mesh = mesh.extract_surface()
    mesh = mesh.triangulate().clean()
    if mesh.n_cells == 0:
        raise ValueError(f"口掃網格沒有三角形：{path}")
    return mesh


def load_segmentation_points(path: str) -> tuple[np.ndarray, np.ndarray]:
    """讀分牙點雲。每列是 x y z label，label 為 -1 表示非牙冠。"""
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        first = handle.readline()
    delimiter = "," if "," in first else None
    data = np.loadtxt(path, delimiter=delimiter)
    if data.ndim != 2 or data.shape[1] < 4:
        raise ValueError("分牙點雲至少要四欄：x y z label。")
    return data[:, :3].astype(np.float64), data[:, 3].astype(np.float64)


def insertion_frame(insertion: np.ndarray) -> np.ndarray:
    """右手座標系，第三欄與就位方向相同。"""
    direction = np.asarray(insertion, dtype=np.float64).reshape(3)
    norm = np.linalg.norm(direction)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("就位方向向量長度必須大於 0。")
    w_axis = direction / norm
    helper = (
        np.array([1.0, 0.0, 0.0])
        if abs(w_axis[0]) < 0.9
        else np.array([0.0, 1.0, 0.0])
    )
    u_axis = np.cross(helper, w_axis)
    u_axis /= np.linalg.norm(u_axis)
    v_axis = np.cross(w_axis, u_axis)
    return np.column_stack((u_axis, v_axis, w_axis))


def _plane_normal(points: np.ndarray) -> np.ndarray:
    centered = points - points.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    normal = vt[-1]
    return normal / np.linalg.norm(normal)


def _plane_rms(points: np.ndarray) -> float:
    if len(points) < 3:
        return float("inf")
    centered = points - points.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    return float(singular[-1] / np.sqrt(len(points)))


def _tooth_groups(points: np.ndarray, labels: np.ndarray, min_count: int = 20):
    groups = []
    for label in np.unique(labels):
        if label < 0:
            continue
        tooth = points[labels == label]
        if len(tooth) >= min_count:
            groups.append(tooth)
    return groups


def _extreme_sets(groups, axis: np.ndarray):
    high = []
    low = []
    for tooth in groups:
        projection = tooth @ axis
        high.append(tooth[int(np.argmax(projection))])
        low.append(tooth[int(np.argmin(projection))])
    return np.vstack(high), np.vstack(low)


def _occlusal_band(groups, direction: np.ndarray, band_mm: float = 0.8) -> np.ndarray:
    chunks = []
    for tooth in groups:
        projection = tooth @ direction
        band = tooth[projection <= np.min(projection) + band_mm]
        if len(band) < 5:
            band = tooth[projection <= np.quantile(projection, 0.2)]
        chunks.append(band)
    return np.vstack(chunks)


def _filename_sign_hint(source_name: str) -> np.ndarray | None:
    """既有引擎的約定：上顎咬合側在較小的 z，下顎在較大的 z。只用來決定正負。"""
    name = os.path.basename(source_name).lower()
    if "lower" in name or "mandible" in name:
        return np.array([0.0, 0.0, -1.0])
    if "upper" in name or "maxilla" in name:
        return np.array([0.0, 0.0, 1.0])
    return None


def estimate_insertion_direction(
    points: np.ndarray,
    labels: np.ndarray,
    source_name: str = "",
) -> np.ndarray:
    """由分牙點雲估計就位方向。

    導板從咬合側套向牙齒，所以這個向量從牙尖外側指向牙冠與組織。

    步驟：
    1. 對全部牙冠點做 PCA，最小變異方向當成咬合平面法線的初值。
    2. 每顆牙沿這條軸取兩端極值。比較兩組極值哪一側更共面（平面擬合的
       均方根較小）。牙尖會落在同一張咬合平面上，所以較共面的那一側是牙尖。
    3. 就位方向指向牙尖的反側。若牙尖共面性不明顯，而 label 為 -1 的非牙冠點
       沿法線離牙冠超過 1 mm，就改由那些點決定組織側。兩邊都不明顯時，
       才用檔名裡的 upper / lower 決定正負。
    4. 沿目前的方向，收集每顆牙最靠咬合側約 0.8 mm 的點，再做一次最小平方
       平面，並重複一次。法線保持與第 3 步同一半球。
    """
    points = np.asarray(points, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) != len(labels):
        raise ValueError("點雲須為 (N, 3)，且每個點都有 label。")

    crown_mask = labels >= 0
    crown = points[crown_mask]
    base = points[~crown_mask]
    groups = _tooth_groups(points, labels)
    if len(groups) < 3 or len(crown) < 30:
        raise ValueError("牙冠點太少，無法估計咬合平面（至少需要三顆牙）。")

    rough = _plane_normal(crown)
    high, low = _extreme_sets(groups, rough)
    rms_high = _plane_rms(high)
    rms_low = _plane_rms(low)
    # 較共面的極端是牙尖。就位方向離開牙尖、指向牙齒內部。
    insertion = -rough if rms_high <= rms_low else rough.copy()
    larger = max(rms_high, rms_low)
    rms_ratio = 1.0 if larger < 1e-9 else min(rms_high, rms_low) / larger
    tip_clear = rms_ratio < 0.95

    if len(base) >= 30:
        separation = float(base.mean(axis=0) @ insertion - crown.mean(axis=0) @ insertion)
    else:
        separation = 0.0

    if (not tip_clear) and separation <= -1.0:
        insertion = -insertion
        log("牙尖兩側幾乎一樣平，改以非牙冠點決定組織側。")
    elif tip_clear and separation < -1.0:
        log("非牙冠點與牙尖側不一致，仍採用較共面的牙尖側。")
    elif (not tip_clear) and abs(separation) < 1.0 and source_name:
        hint = _filename_sign_hint(source_name)
        if hint is not None and float(np.dot(insertion, hint)) < 0.0:
            insertion = -insertion
            log("咬合側不明顯，改依檔名決定法線正負。")

    direction = insertion / np.linalg.norm(insertion)
    for _ in range(2):
        band = _occlusal_band(groups, direction)
        refined = _plane_normal(band)
        if float(np.dot(refined, direction)) < 0.0:
            refined = -refined
        direction = refined

    direction = direction / np.linalg.norm(direction)
    log(
        "估計就位方向 "
        f"{_format_vec(direction)} "
        f"（牙尖平面均方根比 {rms_ratio:.3f}，非牙冠分離 {separation:.2f} mm）"
    )
    return direction


def propagate_occupancy(occupied: np.ndarray) -> np.ndarray:
    """沿最後一軸把實心往下游累積。索引 0 是進入側，索引增加的方向是就位方向。"""
    return np.logical_or.accumulate(np.asarray(occupied, dtype=bool), axis=-1)


def occupancy_to_sdf(occupied: np.ndarray, spacing) -> np.ndarray:
    """由實心遮罩做歐氏距離轉換，得到內部為負的有號距離（毫米）。"""
    step = np.broadcast_to(np.asarray(spacing, dtype=np.float64), (3,)).astype(np.float64)
    inside = np.asarray(occupied, dtype=bool)
    dist_in = ndimage.distance_transform_edt(inside, sampling=step)
    dist_out = ndimage.distance_transform_edt(~inside, sampling=step)
    return (dist_out - dist_in).astype(np.float32)


def _mesh_volume(mesh: pv.PolyData) -> float:
    try:
        return float(mesh.volume)
    except Exception:
        return 0.0


def compute_blockout(
    mesh: pv.PolyData,
    voxel_size: float = 0.3,
    padding: float = 2.0,
    insertion=(0.0, 0.0, 1.0),
    blockout_gap: float = 0.0,
) -> BlockoutGrid:
    """在與就位方向對齊的網格上計算口掃距離，並填補下游倒凹。"""
    if not np.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError("體素大小必須是正數。")
    if not np.isfinite(padding) or padding < 0:
        raise ValueError("padding 必須大於或等於 0。")
    if not np.isfinite(blockout_gap) or blockout_gap < 0:
        raise ValueError("blockout-gap 必須大於或等於 0（往外偏移實心表面）。")

    surface = mesh.triangulate()
    if surface.n_cells == 0:
        raise ValueError("口掃網格沒有三角形。")

    axes = insertion_frame(insertion)
    vertices = np.asarray(surface.points, dtype=np.float64)
    local = vertices @ axes
    mins = local.min(axis=0) - padding
    maxs = local.max(axis=0) + padding
    counts = np.ceil((maxs - mins) / voxel_size).astype(int) + 1
    counts = np.maximum(counts, 2)
    nu, nv, nw = (int(n) for n in counts)
    voxel_count = nu * nv * nw
    if voxel_count > _MAX_VOXELS:
        raise ValueError(
            f"網格有 {nu} x {nv} x {nw} = {voxel_count} 個體素，超過 {_MAX_VOXELS}。"
            "請加大 --voxel-size 或減小 --padding。"
        )

    log(f"建立對齊就位方向的網格 {nu} x {nv} x {nw}（{voxel_count} 個體素，間距 {voxel_size:.3f} mm）")
    u_coords = mins[0] + np.arange(nu, dtype=np.float64) * voxel_size
    v_coords = mins[1] + np.arange(nv, dtype=np.float64) * voxel_size
    w_coords = mins[2] + np.arange(nw, dtype=np.float64) * voxel_size
    uu, vv, ww = np.meshgrid(u_coords, v_coords, w_coords, indexing="ij")
    local_grid = np.stack((uu, vv, ww), axis=-1).reshape(-1, 3)
    world = local_grid @ axes.T
    del uu, vv, ww, local_grid

    log("一次計算整個網格的口掃有號距離（內部為負）...")
    cloud = pv.PolyData(world)
    del world
    cloud.compute_implicit_distance(surface, inplace=True)
    scan = np.asarray(cloud.point_data["implicit_distance"], dtype=np.float64)
    del cloud
    scan = scan.reshape((nu, nv, nw))
    if _mesh_volume(surface) < 0.0:
        scan = -scan
        log("網格法線朝內，已翻轉距離符號，使內部為負。")

    occupied = scan <= 0.0
    blocked = propagate_occupancy(occupied)
    spacing = np.array([voxel_size, voxel_size, voxel_size], dtype=np.float64)
    values = occupancy_to_sdf(blocked, spacing)
    if blockout_gap > 0.0:
        values = (values.astype(np.float64) - blockout_gap).astype(np.float32)

    added = int(np.count_nonzero(blocked & ~occupied))
    log(f"倒凹填補新增 {added} 個實心體素；下游會一路填到網格邊界。")
    return BlockoutGrid(
        values=values,
        origin=axes @ mins,
        spacing=spacing,
        axes=axes,
        insertion=axes[:, 2].copy(),
        scan_values=scan.astype(np.float32),
    )


def sample_sdf(grid: BlockoutGrid, point, field: str = "values") -> float:
    """三線性內插。field 為 values（填補後）或 scan（原始口掃距離）。"""
    data = grid.values if field == "values" else grid.scan_values
    cont = np.clip(grid.world_to_continuous_index(point), 0, np.array(data.shape) - 1)
    if np.any(grid.world_to_continuous_index(point) < -1e-5) or np.any(
        grid.world_to_continuous_index(point) > np.array(data.shape) - 1 + 1e-5
    ):
        raise ValueError("取樣點超出網格。")
    i0 = np.floor(cont).astype(int)
    i1 = np.minimum(i0 + 1, np.array(data.shape) - 1)
    t = cont - i0
    c000 = data[i0[0], i0[1], i0[2]]
    c100 = data[i1[0], i0[1], i0[2]]
    c010 = data[i0[0], i1[1], i0[2]]
    c110 = data[i1[0], i1[1], i0[2]]
    c001 = data[i0[0], i0[1], i1[2]]
    c101 = data[i1[0], i0[1], i1[2]]
    c011 = data[i0[0], i1[1], i1[2]]
    c111 = data[i1[0], i1[1], i1[2]]
    c00 = c000 * (1 - t[0]) + c100 * t[0]
    c10 = c010 * (1 - t[0]) + c110 * t[0]
    c01 = c001 * (1 - t[0]) + c101 * t[0]
    c11 = c011 * (1 - t[0]) + c111 * t[0]
    c0 = c00 * (1 - t[1]) + c10 * t[1]
    c1 = c01 * (1 - t[1]) + c11 * t[1]
    return float(c0 * (1 - t[2]) + c1 * t[2])


def save_blockout_npz(path: str, grid: BlockoutGrid, blockout_gap: float = 0.0) -> None:
    np.savez_compressed(
        path,
        values=np.asarray(grid.values, dtype=np.float32),
        origin=np.asarray(grid.origin, dtype=np.float64),
        spacing=np.asarray(grid.spacing, dtype=np.float64),
        axes=np.asarray(grid.axes, dtype=np.float64),
        insertion=np.asarray(grid.insertion, dtype=np.float64),
        blockout_gap=np.float64(blockout_gap),
    )


def blockout_to_mesh(grid: BlockoutGrid, scalars: np.ndarray | None = None) -> pv.PolyData:
    data = grid.values if scalars is None else scalars
    image = grid.to_image(data)
    mesh = image.contour([0.0], scalars="values", method="marching_cubes")
    if mesh.n_cells == 0:
        raise ValueError("等值面是空的，可能體素太大，或距離沒有跨過 0。")
    return mesh


def _highlight_scalars(grid: BlockoutGrid) -> np.ndarray:
    """只在「原本是空氣、填補後變實心」的地方保持負值。"""
    added = (grid.values <= 0.0) & (grid.scan_values > 0.0)
    highlight = np.full(grid.values.shape, np.float32(1.0), dtype=np.float32)
    highlight[added] = grid.values[added]
    return highlight


def _cjk_font() -> str | None:
    for path in _FONT_CANDIDATES:
        if os.path.isfile(path):
            return path
    return None


def _tooth_centroids(points: np.ndarray, labels: np.ndarray) -> np.ndarray | None:
    groups = _tooth_groups(points, labels, min_count=15)
    if len(groups) < 2:
        return None
    return np.vstack([tooth.mean(axis=0) for tooth in groups])


def _slice_plane(grid: BlockoutGrid, centroids: np.ndarray | None):
    """挑一張含就位軸、且靠近多顆牙的平面。回傳 (原點, 法線, 靠近的牙數)。"""
    u_axis = grid.axes[:, 0]
    v_axis = grid.axes[:, 1]
    insertion = grid.insertion
    if centroids is None:
        origin = grid.origin + grid.axes @ ((np.array(grid.values.shape) - 1) * grid.spacing * 0.5)
        return origin, u_axis, 0, None

    mean = centroids.mean(axis=0)
    best = None
    for theta in np.linspace(0.0, np.pi, 48, endpoint=False):
        normal = np.cos(theta) * u_axis + np.sin(theta) * v_axis
        normal = normal / np.linalg.norm(normal)
        distance = np.abs((centroids - mean) @ normal)
        near = distance < 6.0
        count = int(np.count_nonzero(near))
        if count < 2:
            continue
        along = np.cross(normal, insertion)
        along_norm = np.linalg.norm(along)
        if along_norm < 1e-8:
            continue
        along = along / along_norm
        spread = centroids[near] @ along
        spread_len = float(spread.max() - spread.min())
        # 左右對切會把兩側後牙拉得很開，畫面上只剩兩小塊。偏好同一側、排成一列的牙。
        score = count * 100.0 + spread_len - max(0.0, spread_len - 36.0) * 4.0
        if best is None or score > best[0]:
            best = (score, normal, centroids[near].mean(axis=0), count, centroids[near])
    if best is None:
        return mean, u_axis, 0, None
    return best[2], best[1], best[3], best[4]


def _region_labels(grid: BlockoutGrid) -> np.ndarray:
    labels = np.zeros(grid.values.shape, dtype=np.float32)
    labels[grid.scan_values <= 0.0] = 1.0
    labels[(grid.values <= 0.0) & (grid.scan_values > 0.0)] = 2.0
    return labels


def _paint_slice(slice_mesh: pv.PolyData, grid: BlockoutGrid, labels: np.ndarray) -> pv.PolyData:
    if slice_mesh.n_cells == 0:
        return slice_mesh
    centers = slice_mesh.cell_centers().points
    local = (centers - grid.origin) @ grid.axes
    index = np.rint(local / grid.spacing).astype(int)
    shape = np.array(labels.shape)
    valid = np.all((index >= 0) & (index < shape), axis=1)
    sampled = np.zeros(len(centers), dtype=np.float32)
    good = index[valid]
    sampled[valid] = labels[good[:, 0], good[:, 1], good[:, 2]]
    slice_mesh.cell_data["region"] = sampled
    if "region" in slice_mesh.point_data:
        del slice_mesh.point_data["region"]
    return slice_mesh


def _new_plotter() -> pv.Plotter:
    return pv.Plotter(off_screen=True, window_size=[1500, 1050])


def _add_caption(plotter: pv.Plotter, lines: list[str]) -> None:
    """把說明放在視窗內部。角標容易把中文裁掉，所以改用像素座標。"""
    font = _cjk_font()
    kwargs = {"font_file": font} if font else {}
    # 像素座標的 y 是文字左下角，原點在視窗底邊。太靠近上緣會被裁掉。
    # 這份中文字型不含完整英數，向量那一行改用內建字型，否則不會畫出來。
    y = 860
    for index, line in enumerate(lines):
        text_kwargs = dict(kwargs)
        if not any(ord(ch) > 127 for ch in line):
            text_kwargs.pop("font_file", None)
        plotter.add_text(
            line,
            position=(28, y),
            font_size=22,
            color="black",
            name=f"caption-{index}",
            **text_kwargs,
        )
        y -= 46


def _mesh_bounds(*meshes: pv.PolyData, margin: float = 4.0):
    chunks = [np.asarray(mesh.points) for mesh in meshes if mesh is not None and mesh.n_points > 0]
    if not chunks:
        return None
    stacked = np.vstack(chunks)
    low = stacked.min(axis=0) - margin
    high = stacked.max(axis=0) + margin
    return (low[0], high[0], low[1], high[1], low[2], high[2])


def _frame_camera(plotter: pv.Plotter, view_vector: np.ndarray, viewup: np.ndarray, bounds=None) -> None:
    plotter.enable_parallel_projection()
    plotter.view_vector(view_vector, viewup=viewup, bounds=bounds)
    if bounds is None:
        plotter.camera.zoom(0.9)


def _save_plot(plotter: pv.Plotter, path: str) -> None:
    plotter.screenshot(path, return_img=False)
    plotter.close()


def save_comparison_views(
    scan_mesh: pv.PolyData,
    grid: BlockoutGrid,
    out_dir: str,
    points: np.ndarray | None = None,
    labels: np.ndarray | None = None,
    block_mesh: pv.PolyData | None = None,
) -> list[str]:
    """輸出三張比較圖：側視、沿就位方向、以及切開數顆牙的剖面。"""
    os.makedirs(out_dir, exist_ok=True)
    vector_text = (
        f"insertion = [{grid.insertion[0]:+.4f}, {grid.insertion[1]:+.4f}, {grid.insertion[2]:+.4f}]"
    )
    previous = pv.OFF_SCREEN
    pv.OFF_SCREEN = True
    paths = []
    try:
        highlight = blockout_to_mesh(grid, _highlight_scalars(grid))
        if block_mesh is None:
            block_mesh = blockout_to_mesh(grid)
        arrow_len = max(12.0, float(scan_mesh.length) * 0.16)
        lateral = grid.axes[:, 0]
        arrow_start = (
            np.asarray(scan_mesh.center, dtype=np.float64)
            - grid.insertion * arrow_len * 0.15
            + lateral * float(scan_mesh.length) * 0.22
        )
        arrow = pv.Arrow(
            start=arrow_start,
            direction=grid.insertion,
            scale=arrow_len,
            tip_length=0.28,
            tip_radius=0.07,
            shaft_radius=0.025,
        )

        side_path = os.path.join(out_dir, "blockout_side.png")
        plotter = _new_plotter()
        plotter.set_background("#eef2f5")
        plotter.add_mesh(highlight, color="#e36414", smooth_shading=True)
        plotter.add_mesh(scan_mesh, color="#d9e1e8", opacity=0.72, smooth_shading=True, specular=0.15)
        plotter.add_mesh(arrow, color="#0b3a66")
        _add_caption(
            plotter,
            [
                vector_text,
                "側視（視線垂直就位方向）",
                "藍灰半透明：原始口掃    橘色：填補的倒凹    深藍箭頭：就位方向",
            ],
        )
        plotter.add_axes(color="black", line_width=2)
        _frame_camera(plotter, grid.axes[:, 0], grid.insertion)
        _save_plot(plotter, side_path)
        paths.append(side_path)

        along_path = os.path.join(out_dir, "blockout_along_insertion.png")
        plotter = _new_plotter()
        plotter.set_background("#eef2f5")
        plotter.add_mesh(highlight, color="#e36414", smooth_shading=True)
        plotter.add_mesh(scan_mesh, color="#d9e1e8", opacity=0.72, smooth_shading=True, specular=0.15)
        _add_caption(
            plotter,
            [
                vector_text,
                "沿就位方向看（從咬合側看向牙齒，視線與就位方向相同）",
                "藍灰半透明：原始口掃    橘色：填補的倒凹",
            ],
        )
        plotter.add_axes(color="black", line_width=2)
        _frame_camera(plotter, -grid.insertion, grid.axes[:, 0])
        _save_plot(plotter, along_path)
        paths.append(along_path)

        centroids = None
        if points is not None and labels is not None:
            centroids = _tooth_centroids(points, labels)
        origin, normal, near_count, near_centroids = _slice_plane(grid, centroids)
        log(f"剖面法線 {_format_vec(normal)}，平面 6 mm 內有 {near_count} 顆牙。")
        labels_vol = _region_labels(grid)
        image = grid.to_image(labels_vol, name="region")
        slab = image.slice(normal=normal, origin=origin)
        slab = _paint_slice(slab, grid, labels_vol)
        scan_line = scan_mesh.slice(normal=normal, origin=origin)
        block_line = block_mesh.slice(normal=normal, origin=origin)

        section_path = os.path.join(out_dir, "blockout_cross_section.png")
        plotter = _new_plotter()
        plotter.set_background("white")
        if slab.n_cells > 0 and "region" in slab.cell_data:
            keep = np.flatnonzero(np.asarray(slab.cell_data["region"]) > 0.5)
            if len(keep) > 0:
                slab = slab.extract_cells(keep)
            from matplotlib.colors import ListedColormap

            plotter.add_mesh(
                slab,
                scalars="region",
                cmap=ListedColormap(["#ffffff", "#9eb4c8", "#f08a24"]),
                clim=(0, 2),
                show_scalar_bar=False,
                interpolate_before_map=False,
            )
        if scan_line.n_cells > 0:
            plotter.add_mesh(scan_line, color="#1d4e89", line_width=6)
        if block_line.n_cells > 0:
            plotter.add_mesh(block_line, color="#c2410c", line_width=4)
        _add_caption(
            plotter,
            [
                vector_text,
                "剖面（含就位軸，切開數顆牙）",
                "藍灰：原始實心    橘色：填補    藍線：原始輪廓    橘線：填補後輪廓",
            ],
        )
        if near_centroids is not None:
            section_bounds = _mesh_bounds(pv.PolyData(near_centroids), margin=18.0)
        else:
            section_bounds = _mesh_bounds(scan_line, block_line, margin=3.0)
        _frame_camera(plotter, normal, grid.insertion, bounds=section_bounds)
        _save_plot(plotter, section_path)
        paths.append(section_path)
    finally:
        pv.OFF_SCREEN = previous
    for path in paths:
        log(f"已寫入比較圖 {path}")
    return paths


def show_comparison(scan_mesh: pv.PolyData, grid: BlockoutGrid) -> None:
    plotter = pv.Plotter()
    plotter.set_background("#eef2f5")
    try:
        highlight = blockout_to_mesh(grid, _highlight_scalars(grid))
        plotter.add_mesh(highlight, color="#e36414", opacity=0.95, smooth_shading=True, label="填補倒凹")
    except ValueError as exc:
        log(str(exc))
    plotter.add_mesh(scan_mesh, color="#c5d0da", opacity=0.45, smooth_shading=True, label="口掃")
    plotter.add_legend()
    plotter.show()


def _parse_insertion(tokens: list[str]) -> np.ndarray | None:
    if len(tokens) == 1 and tokens[0].lower() == "auto":
        return None
    if len(tokens) != 3:
        raise ValueError("就位方向請給 auto，或三個數字 x y z。")
    try:
        vector = np.array([float(part) for part in tokens], dtype=np.float64)
    except ValueError as exc:
        raise ValueError("就位方向的三個分量必須是數字。") from exc
    norm = np.linalg.norm(vector)
    if not np.all(np.isfinite(vector)) or norm < 1e-12:
        raise ValueError("就位方向向量長度必須大於 0。")
    return vector / norm


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="口掃水密網格的體素 SDF 倒凹填補。不修改導板，也不從導板減去口掃。"
    )
    parser.add_argument("--stl", default="data/upper_mod.stl", help="水密口掃 STL。")
    parser.add_argument(
        "--pts",
        default="data/upper_mod.pts",
        help="分牙點雲 x y z label。--insertion auto 時用來估計就位方向。",
    )
    parser.add_argument(
        "--method",
        choices=("heightfield", "legacy"),
        default="heightfield",
        help="heightfield 用射線高度場與窄帶距離；legacy 是 0.3 mm 佔有體素加距離轉換。",
    )
    parser.add_argument("--voxel-size", type=float, default=0.3, help="legacy 的體素邊長，毫米。預設 0.3。")
    parser.add_argument("--ray-spacing", type=float, default=0.1, help="heightfield 的射線間距，毫米。預設 0.1。")
    parser.add_argument("--band", type=float, default=0.5, help="窄帶半寬，毫米。預設 0.5。")
    parser.add_argument("--band-voxel", type=float, default=0.1, help="窄帶沿就位方向的取樣間距，毫米。預設 0.1。")
    parser.add_argument(
        "--conservative-radius",
        type=float,
        default=None,
        help="鄰域內取最靠入口的高度，毫米。預設 1.5 倍射線間距。0 關閉。",
    )
    parser.add_argument("--draft-angle", type=float, default=0.0, help="陰影壁拔模角，度。預設 0。")
    parser.add_argument(
        "--smooth-fill",
        type=int,
        default=0,
        help="只平滑填補區的 Taubin 次數。接觸區保持投影到口掃。預設 0。",
    )
    parser.add_argument("--smooth-iterations", type=int, default=0, help="與 --smooth-fill 相同，0 表示不平滑。")
    parser.add_argument("--no-project-scan", action="store_true", help="不要把貼著口掃的頂點拉回表面。")
    parser.add_argument("--padding", type=float, default=2.0, help="網格在模型外圍的留白，毫米。")
    parser.add_argument(
        "--insertion",
        nargs="+",
        default=["auto"],
        metavar="VALUE",
        help="auto 會從 --pts 估計；或直接給 x y z。向量不必與座標軸平行。",
    )
    parser.add_argument(
        "--blockout-gap",
        type=float,
        default=0.0,
        help="把填補後的表面再往外偏移的距離，毫米。預設 0。",
    )
    parser.add_argument("--out-npz", default=None, help="輸出距離場。.npz 含 values、origin、spacing、axes、insertion。")
    parser.add_argument("--out-stl", default=None, help="用 marching cubes 另存填補後的表面，方便查看。")
    parser.add_argument("--views", default=None, help="把側視、就位方向視圖與剖面存成 PNG 的資料夾。")
    parser.add_argument("--show", action="store_true", help="開啟互動視窗。預設不開。")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not os.path.isfile(args.stl):
        print(f"錯誤：找不到口掃網格 (--stl): {args.stl}\n請改傳存在的 STL。", file=sys.stderr)
        return 1
    try:
        insertion = _parse_insertion(args.insertion)
        if insertion is None and not os.path.isfile(args.pts):
            print(
                f"錯誤：找不到分牙點雲 (--pts): {args.pts}\n--insertion auto 需要這個檔。",
                file=sys.stderr,
            )
            return 1

        mesh = load_scan_mesh(args.stl)
        points = None
        labels = None
        if insertion is None:
            points, labels = load_segmentation_points(args.pts)
            insertion = estimate_insertion_direction(points, labels, source_name=args.pts)
        elif os.path.isfile(args.pts):
            try:
                points, labels = load_segmentation_points(args.pts)
            except ValueError:
                points = None
                labels = None

        log(f"就位方向 {_format_vec(insertion)}")
        out_npz = args.out_npz
        if not out_npz:
            stem = os.path.splitext(os.path.basename(args.stl))[0]
            out_npz = f"{stem}_blockout.npz"

        if args.method == "heightfield":
            from ScanBlockoutHeightfield import build_heightfield_mesh, save_heightfield_npz

            smooth_fill = args.smooth_fill if args.smooth_fill else args.smooth_iterations
            block_mesh, payload, _, _, stats = build_heightfield_mesh(
                mesh,
                insertion,
                ray_spacing=args.ray_spacing,
                band_mm=args.band,
                band_voxel=args.band_voxel,
                padding=min(args.padding, 1.0),
                blockout_gap=args.blockout_gap,
                draft_angle=args.draft_angle,
                conservative_radius=args.conservative_radius,
                smooth_fill_iterations=smooth_fill,
                project_to_scan=not args.no_project_scan,
            )
            save_heightfield_npz(out_npz, payload, blockout_gap=args.blockout_gap)
            log(f"已寫入 {out_npz}（values 是二維高度圖，沒打中為 nan）")
            log(
                f"stored_voxels {stats['stored_voxels']}  vertices {stats['vertices']}  "
                f"faces {stats['faces']}  runtime_s {stats['runtime_s']:.2f}  "
                f"peak_rss_mb {stats['peak_rss_mb']:.0f}"
            )
            log(
                f"insertion_xyz: {payload['insertion'][0]:.8f} "
                f"{payload['insertion'][1]:.8f} {payload['insertion'][2]:.8f}"
            )
            if args.out_stl:
                block_mesh.save(args.out_stl)
                log(f"已寫入 {args.out_stl}")
            if args.views:
                log("heightfield 不產生舊法的體素剖面。表面請看 --out-stl。")
            if args.show:
                plotter = pv.Plotter()
                plotter.add_mesh(block_mesh, color="#c8c2b8", smooth_shading=True)
                plotter.show()
            return 0

        started = time.perf_counter()
        grid = compute_blockout(
            mesh,
            voxel_size=args.voxel_size,
            padding=args.padding,
            insertion=insertion,
            blockout_gap=args.blockout_gap,
        )
        elapsed = time.perf_counter() - started
        shape = grid.values.shape
        voxel_count = int(np.prod(shape))
        log(
            f"網格 {shape[0]} x {shape[1]} x {shape[2]} = {voxel_count} 體素，"
            f"間距 {args.voxel_size:.3f} mm，計算耗時 {elapsed:.2f} 秒"
        )
        log(f"insertion_xyz: {grid.insertion[0]:.8f} {grid.insertion[1]:.8f} {grid.insertion[2]:.8f}")

        save_blockout_npz(out_npz, grid, blockout_gap=args.blockout_gap)
        log(f"已寫入 {out_npz}")

        block_mesh = None
        if args.out_stl or args.views:
            block_mesh = blockout_to_mesh(grid)
        if args.out_stl:
            block_mesh.save(args.out_stl)
            log(f"已寫入 {args.out_stl}")
        if args.views:
            save_comparison_views(
                mesh,
                grid,
                args.views,
                points=points,
                labels=labels,
                block_mesh=block_mesh,
            )
        if args.show:
            show_comparison(mesh, grid)
        return 0
    except ValueError as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
