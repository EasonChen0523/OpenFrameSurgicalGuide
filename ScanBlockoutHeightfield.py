"""沿就位方向的高度場倒凹填補。

在與就位方向對齊的平面上做平行射線，每個欄位只保留迎向就位側的第一個交點。
該高度下游都視為實心。表面附近的窄帶才計算距離：
帶內的值是精確口掃距離與高度場距離的較小者（實心聯集）。
離表面遠的區塊直接略過，避免把整個體積都存下來。

舊的佔有體素加距離轉換仍然留在 ScanUndercutBlockout.compute_blockout。
"""

from __future__ import annotations

import time

import numpy as np
import pyvista as pv
from scipy import ndimage
from skimage.measure import marching_cubes

from ScanUndercutBlockout import insertion_frame, log

_OPEN_VDB = False
try:
    import openvdb  # noqa: F401

    _OPEN_VDB = True
except ImportError:
    _OPEN_VDB = False


def peak_rss_mb() -> float:
    """目前行程的高水位常駐記憶體，單位 MB。讀不到時回傳 nan。"""
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        return float("nan")
    return float("nan")


def _mesh_sign(mesh: pv.PolyData) -> float:
    try:
        volume = float(mesh.volume)
    except Exception:
        return 1.0
    return -1.0 if volume < 0.0 else 1.0


def _implicit_distances(mesh: pv.PolyData, points: np.ndarray, sign: float) -> np.ndarray:
    if len(points) == 0:
        return np.zeros((0,), dtype=np.float64)
    cloud = pv.PolyData(np.asarray(points, dtype=np.float64))
    cloud.compute_implicit_distance(mesh, inplace=True)
    return sign * np.asarray(cloud.point_data["implicit_distance"], dtype=np.float64)


def _ray_cast_first(mesh: pv.PolyData, origins: np.ndarray, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """沿同一方向投射許多射線，回傳第一個交點與對應的射線索引。"""
    direction = np.asarray(direction, dtype=np.float64)
    direction = direction / np.linalg.norm(direction)
    origins = np.asarray(origins, dtype=np.float64)
    try:
        points, ray_ids, _ = mesh.multi_ray_trace(
            origins,
            np.repeat(direction.reshape(1, 3), len(origins), axis=0),
            first_point=True,
        )
        if len(points) == 0:
            return np.zeros((0, 3)), np.zeros((0,), dtype=np.int64)
        return np.asarray(points, dtype=np.float64), np.asarray(ray_ids, dtype=np.int64)
    except ImportError:
        log("向量化射線不可用，改以定位器分批求交。")
        return _ray_cast_first_locator(mesh, origins, direction)


def _ray_cast_first_locator(mesh, origins, direction):
    import vtk

    tree = vtk.vtkOBBTree()
    tree.SetDataSet(mesh)
    tree.BuildLocator()
    far = np.asarray(origins, dtype=np.float64) + np.asarray(direction, dtype=np.float64) * 1.0e6
    hits = []
    ids = []
    batch = 8192
    points = vtk.vtkPoints()
    for start in range(0, len(origins), batch):
        stop = min(start + batch, len(origins))
        for index in range(start, stop):
            points.Reset()
            code = tree.IntersectWithLine(
                origins[index],
                far[index],
                points,
                None,
            )
            if code and points.GetNumberOfPoints() > 0:
                hits.append(points.GetPoint(0))
                ids.append(index)
    if not hits:
        return np.zeros((0, 3)), np.zeros((0,), dtype=np.int64)
    return np.asarray(hits, dtype=np.float64), np.asarray(ids, dtype=np.int64)


def cast_heightfield(mesh: pv.PolyData, insertion, ray_spacing: float = 0.1, padding: float = 0.3):
    """回傳 (height, u0, v0, spacing, axes)。height 是就位座標的第一交點，沒打中為 nan。"""
    if ray_spacing <= 0:
        raise ValueError("射線間距必須是正數。")
    axes = insertion_frame(insertion)
    local = np.asarray(mesh.points, dtype=np.float64) @ axes
    u0 = float(local[:, 0].min() - padding)
    v0 = float(local[:, 1].min() - padding)
    u1 = float(local[:, 0].max() + padding)
    v1 = float(local[:, 1].max() + padding)
    w_start = float(local[:, 2].min() - 1.0)
    nu = int(np.ceil((u1 - u0) / ray_spacing)) + 1
    nv = int(np.ceil((v1 - v0) / ray_spacing)) + 1
    u_coords = u0 + np.arange(nu, dtype=np.float64) * ray_spacing
    v_coords = v0 + np.arange(nv, dtype=np.float64) * ray_spacing
    uu, vv = np.meshgrid(u_coords, v_coords, indexing="ij")
    local_origins = np.column_stack(
        [uu.ravel(), vv.ravel(), np.full(uu.size, w_start, dtype=np.float64)]
    )
    origins = local_origins @ axes.T
    log(f"高度場射線 {nu} x {nv} = {nu * nv}，間距 {ray_spacing:.3f} mm")
    hit_points, ray_ids = _ray_cast_first(mesh, origins, axes[:, 2])
    flat = np.full(nu * nv, np.inf, dtype=np.float64)
    if len(ray_ids):
        hit_w = hit_points @ axes[:, 2]
        np.minimum.at(flat, ray_ids, hit_w)
    height = flat.reshape(nu, nv)
    height[~np.isfinite(height)] = np.nan
    hits = int(np.count_nonzero(np.isfinite(height)))
    log(f"射線打中 {hits} / {nu * nv} 個欄位")
    return height, u0, v0, float(ray_spacing), axes


def default_conservative_radius(ray_spacing: float) -> float:
    """至少蓋住一個射線間距，再加半個欄位，避免牆面落在兩條射線中間時少填。"""
    return float(ray_spacing) * 1.5


def apply_conservative_height(
    height: np.ndarray,
    ray_spacing: float,
    radius_mm: float = 0.0,
    draft_deg: float = 0.0,
) -> np.ndarray:
    """在鄰域內取最靠就位入口的高度（較小的 w 代表填得更多）。

    拔模角會讓鄰柱的高度再減掉 tan(角) * 距離，陰影壁因此往外斜。
    半徑 0 且拔模角 0 時原樣返回。
    """
    if radius_mm < 0 or draft_deg < 0:
        raise ValueError("保守半徑與拔模角不可為負。")
    if radius_mm == 0.0 and draft_deg == 0.0:
        return height
    if radius_mm == 0.0:
        radius_mm = max(ray_spacing, 1.0)
    radius_px = int(np.ceil(radius_mm / ray_spacing))
    offsets = np.arange(-radius_px, radius_px + 1)
    yy, xx = np.meshgrid(offsets, offsets, indexing="ij")
    dist = np.hypot(xx, yy) * float(ray_spacing)
    footprint = dist <= radius_mm + 1e-9
    structure = np.tan(np.deg2rad(draft_deg)) * dist
    work = np.where(np.isfinite(height), height, 1.0e6)
    eroded = ndimage.grey_erosion(work, footprint=footprint, structure=structure, mode="nearest")
    eroded = eroded.astype(np.float64)
    eroded[eroded > 1.0e5] = np.nan
    return eroded


def _bilinear(height: np.ndarray, u0: float, v0: float, spacing: float, u, v):
    fu = (np.asarray(u, dtype=np.float64) - u0) / spacing
    fv = (np.asarray(v, dtype=np.float64) - v0) / spacing
    i0 = np.floor(fu).astype(np.int64)
    j0 = np.floor(fv).astype(np.int64)
    nu, nv = height.shape
    valid = (i0 >= 0) & (j0 >= 0) & (i0 < nu - 1) & (j0 < nv - 1)
    i0c = np.clip(i0, 0, nu - 2)
    j0c = np.clip(j0, 0, nv - 2)
    tu = np.clip(fu - i0c, 0.0, 1.0)
    tv = np.clip(fv - j0c, 0.0, 1.0)
    h00 = height[i0c, j0c]
    h10 = height[i0c + 1, j0c]
    h01 = height[i0c, j0c + 1]
    h11 = height[i0c + 1, j0c + 1]
    finite = np.isfinite(h00) & np.isfinite(h10) & np.isfinite(h01) & np.isfinite(h11) & valid
    h = (
        h00 * (1.0 - tu) * (1.0 - tv)
        + h10 * tu * (1.0 - tv)
        + h01 * (1.0 - tu) * tv
        + h11 * tu * tv
    )
    h = np.where(finite, h, np.nan)
    return h


def evaluate_union_sdf(points, mesh, height, u0, v0, spacing, axes, gap: float = 0.0, sign: float | None = None):
    """min(口掃距離, 高度場距離)。沒有打中的欄位只留口掃距離。"""
    points = np.atleast_2d(np.asarray(points, dtype=np.float64))
    local = points @ axes
    sampled = _bilinear(height, u0, v0, spacing, local[:, 0], local[:, 1])
    height_sdf = np.where(np.isfinite(sampled), (sampled - gap) - local[:, 2], 1.0e3)
    if sign is None:
        sign = _mesh_sign(mesh)
    scan_sdf = _implicit_distances(mesh, points, sign)
    return np.minimum(scan_sdf, height_sdf)


def _tile_volume(height, i0, i1, j0, j1, u0, v0, spacing, band, voxel, gap, global_w0):
    """一個區塊的窄帶距離。w 座標對齊全域格線，相鄰區塊的接縫才會重合。"""
    h = height[i0:i1, j0:j1]
    if not np.any(np.isfinite(h)):
        return None
    h_min = float(np.nanmin(h))
    h_max = float(np.nanmax(h))
    k0 = int(np.floor((h_min - band - global_w0) / voxel))
    k1 = int(np.ceil((h_max + band - global_w0) / voxel))
    w0 = global_w0 + k0 * voxel
    nw = k1 - k0 + 1
    ni = i1 - i0
    nj = j1 - j0
    if ni < 2 or nj < 2 or nw < 2:
        return None
    if ni * nj * nw > 2_000_000:
        raise ValueError("單一窄帶區塊太大。請加大 --band-voxel 或縮小 --band。")
    uu = u0 + (i0 + np.arange(ni)) * spacing
    vv = v0 + (j0 + np.arange(nj)) * spacing
    ww = w0 + np.arange(nw) * voxel
    # 欄位對齊射線時直接用高度圖；否則在體素中心雙線性取樣。
    if abs(spacing - voxel) < 1e-9:
        h_vol = h
    else:
        ug, vg = np.meshgrid(uu, vv, indexing="ij")
        h_vol = _bilinear(height, u0, v0, spacing, ug, vg)
    sdf_h = h_vol[:, :, None] - ww[None, None, :]
    sdf_h = sdf_h - gap
    active = np.isfinite(h_vol)[:, :, None] & (np.abs(sdf_h) <= band + voxel)
    volume = np.full((ni, nj, nw), band, dtype=np.float32)
    inside = np.isfinite(h_vol)[:, :, None] & (sdf_h < -(band + voxel))
    volume[inside] = np.float32(-band)
    if not np.any(active):
        return None
    ui, vj, wk = np.nonzero(active)
    local = np.column_stack([uu[ui], vv[vj], ww[wk]])
    return (
        volume,
        local,
        (ui, vj, wk),
        sdf_h[active],
        np.array([uu[0], vv[0], ww[0]]),
        (float(spacing), float(spacing), float(voxel)),
    )


def _march_tile(volume, origin_uvw, spacing_uvw, axes, n_own_u, n_own_v):
    """只留下這個區塊擁有的立方體。重疊的一圈只用來讓邊界上的三角形對得起來。"""
    if not (np.any(volume < 0.0) and np.any(volume > 0.0)):
        return None
    verts, faces, _, _ = marching_cubes(
        np.ascontiguousarray(volume),
        level=0.0,
        spacing=spacing_uvw,
    )
    if len(faces) == 0:
        return None
    centroid = verts[faces].mean(axis=1)
    iu = np.floor(centroid[:, 0] / spacing_uvw[0] + 1e-6).astype(np.int64)
    iv = np.floor(centroid[:, 1] / spacing_uvw[1] + 1e-6).astype(np.int64)
    keep = (iu >= 0) & (iu < n_own_u) & (iv >= 0) & (iv < n_own_v)
    faces = faces[keep]
    if len(faces) == 0:
        return None
    world = (verts + origin_uvw) @ axes.T
    packed = np.column_stack([np.full(len(faces), 3, dtype=np.int64), faces.astype(np.int64)]).ravel()
    return pv.PolyData(world, packed)


def _smooth_filled_only(block_mesh: pv.PolyData, scan: pv.PolyData, sign: float, iterations: int):
    """只移動離口掃較遠的填補區頂點。接觸區先釘住，之後再投影回口掃。"""
    if iterations <= 0 or block_mesh.n_points == 0:
        return block_mesh
    sdf = _implicit_distances(scan, np.asarray(block_mesh.points), sign)
    contact = sdf < 0.2
    saved = np.asarray(block_mesh.points)[contact].copy()
    smoothed = block_mesh.smooth_taubin(
        n_iter=int(iterations),
        pass_band=0.5,
        normalize_coordinates=True,
        feature_smoothing=False,
        boundary_smoothing=False,
    )
    points = np.asarray(smoothed.points).copy()
    if points.shape[0] == sdf.shape[0]:
        points[contact] = saved
        smoothed.points = points
    return smoothed


def _project_near_scan(block_mesh: pv.PolyData, scan: pv.PolyData, sign: float, max_dist: float = 0.4):
    """非填補區、貼著口掃的頂點拉回口掃表面。離口掃遠的填補薄片不動。"""
    if block_mesh.n_points == 0:
        return block_mesh
    block_mesh.compute_normals(inplace=True, consistent_normals=True, auto_orient_normals=False)
    normals = np.asarray(block_mesh.point_normals, dtype=np.float64)
    sdf = _implicit_distances(scan, np.asarray(block_mesh.points), sign)
    sample = np.linspace(0, len(sdf) - 1, num=min(2000, len(sdf)), dtype=np.int64)
    probe = np.asarray(block_mesh.points)[sample] + 0.15 * normals[sample]
    probe_sdf = _implicit_distances(scan, probe, sign)
    if np.nanmean(probe_sdf - sdf[sample]) < 0.0:
        normals = -normals
    # 只修正幾乎已經貼在口掃上的頂點。再遠一點就是刻意多填的區域，不能拉回去。
    mask = (sdf > -0.05) & (sdf < min(max_dist, 0.08))
    if not np.any(mask):
        return block_mesh
    points = np.asarray(block_mesh.points).copy()
    points[mask] = points[mask] - sdf[mask, None] * normals[mask]
    block_mesh.points = points
    return block_mesh


def build_heightfield_mesh(
    mesh: pv.PolyData,
    insertion,
    ray_spacing: float = 0.1,
    band_mm: float = 0.5,
    band_voxel: float = 0.1,
    padding: float = 0.4,
    blockout_gap: float = 0.0,
    draft_angle: float = 0.0,
    conservative_radius: float | None = None,
    smooth_fill_iterations: int = 0,
    project_to_scan: bool = True,
    tile: int = 48,
):
    """射線高度場、窄帶聯集距離、marching cubes。平滑只作用在填補區。"""
    if band_mm <= 0 or band_voxel <= 0:
        raise ValueError("窄帶寬度與體素必須是正數。")
    if conservative_radius is None:
        conservative_radius = default_conservative_radius(ray_spacing)
    if not _OPEN_VDB:
        log("窄帶用 numpy 分塊，不使用體素資料庫。")
    started = time.perf_counter()
    surface = mesh.triangulate()
    sign = _mesh_sign(surface)
    plain, u0, v0, spacing, axes = cast_heightfield(surface, insertion, ray_spacing, padding)
    height = apply_conservative_height(plain, spacing, conservative_radius, draft_angle)
    finite_h = height[np.isfinite(height)]
    global_w0 = float(np.floor((finite_h.min() - band_mm) / band_voxel) * band_voxel) if len(finite_h) else 0.0
    both = np.isfinite(plain) & np.isfinite(height)
    extra = np.zeros(plain.shape, dtype=np.float64)
    extra[both] = plain[both] - height[both]
    log(
        f"保守填補半徑 {conservative_radius:.3f} mm，拔模角 {draft_angle:.2f} 度，"
        f"重疊欄最大多填 {float(extra.max()) if both.any() else 0.0:.3f} mm"
    )
    nu, nv = height.shape
    pieces = []
    query_points = []
    query_meta = []
    halo = 1
    for i0 in range(0, nu - 1, tile):
        for j0 in range(0, nv - 1, tile):
            i1 = min(nu, i0 + tile + halo)
            j1 = min(nv, j0 + tile + halo)
            built = _tile_volume(
                height, i0, i1, j0, j1, u0, v0, spacing, band_mm, band_voxel, blockout_gap, global_w0
            )
            if built is None:
                continue
            volume, local, index, sdf_h, origin_uvw, spacing_uvw = built
            query_points.append(local @ axes.T)
            query_meta.append((volume, index, sdf_h, origin_uvw, spacing_uvw, i0, j0, i1, j1))
    n_query = int(sum(len(chunk) for chunk in query_points))
    log(f"窄帶需要精確距離的點數 {n_query}，區塊 {len(query_meta)}")
    if n_query:
        scan_sdf = _implicit_distances(surface, np.vstack(query_points), sign)
    else:
        scan_sdf = np.zeros((0,), dtype=np.float64)
    cursor = 0
    for volume, index, sdf_h, origin_uvw, spacing_uvw, i0, j0, i1, j1 in query_meta:
        count = len(sdf_h)
        combined = np.minimum(scan_sdf[cursor : cursor + count], sdf_h)
        cursor += count
        volume[index] = combined.astype(np.float32)
        piece = _march_tile(
            volume,
            origin_uvw,
            spacing_uvw,
            axes,
            n_own_u=min(tile, volume.shape[0] - 1),
            n_own_v=min(tile, volume.shape[1] - 1),
        )
        if piece is not None:
            pieces.append(piece)
    if not pieces:
        raise ValueError("高度場沒有產生表面。")
    block_mesh = pieces[0] if len(pieces) == 1 else pv.merge(pieces, merge_points=True)
    block_mesh = _smooth_filled_only(block_mesh, surface, sign, smooth_fill_iterations)
    if project_to_scan:
        block_mesh = _project_near_scan(block_mesh, surface, sign)
    elapsed = time.perf_counter() - started
    stats = {
        "method": "heightfield",
        "ray_spacing": float(ray_spacing),
        "band_mm": float(band_mm),
        "band_voxel": float(band_voxel),
        "height_shape": (int(nu), int(nv)),
        "stored_voxels": int(n_query),
        "vertices": int(block_mesh.n_points),
        "faces": int(block_mesh.n_cells),
        "runtime_s": float(elapsed),
        "peak_rss_mb": float(peak_rss_mb()),
        "openvdb": bool(_OPEN_VDB),
        "conservative_radius": float(conservative_radius),
        "draft_angle": float(draft_angle),
        "blockout_gap": float(blockout_gap),
        "max_extra_height_mm": float(extra.max()) if np.any(both) else 0.0,
        "mean_extra_height_mm": float(extra[both].mean()) if np.any(both) else 0.0,
        "extra_volume_mm3": float(extra[both].sum() * spacing * spacing) if np.any(both) else 0.0,
        "extra_column_area_mm2": float(np.count_nonzero(np.isfinite(height) & ~np.isfinite(plain)) * spacing * spacing),
    }
    log(
        f"高度場完成：頂點 {stats['vertices']}，面 {stats['faces']}，"
        f"窄帶點 {stats['stored_voxels']}，耗時 {elapsed:.2f} 秒，"
        f"高水位記憶體約 {stats['peak_rss_mb']:.0f} MB"
    )
    payload = {
        "height": height.astype(np.float32),
        "origin": (np.array([u0, v0, 0.0]) @ axes.T).astype(np.float64),
        "spacing": np.array([spacing, spacing, band_voxel], dtype=np.float64),
        "axes": axes.astype(np.float64),
        "insertion": axes[:, 2].astype(np.float64),
        "u0": np.float64(u0),
        "v0": np.float64(v0),
        "ray_spacing": np.float64(spacing),
        "band_mm": np.float64(band_mm),
        "band_voxel": np.float64(band_voxel),
        "runtime_s": np.float64(elapsed),
        "values_kind": np.array("height"),
        "conservative_radius": np.float64(conservative_radius),
        "draft_angle": np.float64(draft_angle),
    }
    return block_mesh, payload, surface, sign, stats


def save_heightfield_npz(path: str, payload: dict, blockout_gap: float = 0.0) -> None:
    """與舊檔相同的 origin / spacing / axes / insertion。values 在此是二維高度圖，沒打中為 nan。"""
    np.savez_compressed(
        path,
        values=np.asarray(payload["height"], dtype=np.float32),
        origin=np.asarray(payload["origin"], dtype=np.float64),
        spacing=np.asarray(payload["spacing"], dtype=np.float64),
        axes=np.asarray(payload["axes"], dtype=np.float64),
        insertion=np.asarray(payload["insertion"], dtype=np.float64),
        blockout_gap=np.float64(blockout_gap),
        values_kind=payload["values_kind"],
        u0=payload["u0"],
        v0=payload["v0"],
        ray_spacing=payload["ray_spacing"],
        band_mm=payload["band_mm"],
        band_voxel=payload["band_voxel"],
        runtime_s=payload["runtime_s"],
        conservative_radius=payload["conservative_radius"],
        draft_angle=payload["draft_angle"],
    )
