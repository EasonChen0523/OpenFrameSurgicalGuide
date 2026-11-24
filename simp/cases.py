"""Standard 3D SIMP validation test cases.

Includes four benchmark problems:
1. Cantilever beam: fixed at ``x = 0``, downward tip load at ``x = nelx``.
2. Pyramid: centered loaded top plate (frozen mask), perimeter-supported base.
3. Tripod: centered loaded top plate (frozen mask), 3 base support pads.
4. Four-leg support: full loaded top plate (frozen mask), 4 corner base pads.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Tuple

import numpy as np


@dataclass
class SIMPCase:
    """Self-contained definition of a 3D SIMP benchmark problem."""

    name: str
    title: str
    shape: Tuple[int, int, int]
    h: float
    E0: float
    nu: float
    volfrac: float
    rmin: float
    penal: float
    fixed_dofs: np.ndarray
    f: np.ndarray
    frozen_mask: np.ndarray
    void_mask: np.ndarray
    description: str


def _node_dofs_on_mask(
    node_shape: Tuple[int, int, int],
    node_mask: np.ndarray,
    components: Tuple[int, ...] = (0, 1, 2),
) -> np.ndarray:
    """Return sorted unique global DOFs for all nodes where ``node_mask`` is True."""
    _, ny, nz = node_shape
    ix, iy, iz = np.nonzero(node_mask)
    nids = (ix * ny + iy) * nz + iz
    dofs = np.concatenate([3 * nids + c for c in components])
    return np.unique(dofs).astype(np.int64)


def _distribute_load(
    n_dofs: int,
    node_shape: Tuple[int, int, int],
    node_mask: np.ndarray,
    component: int,
    total_force: float,
) -> np.ndarray:
    """Create a global nodal force vector distributing ``total_force`` evenly."""
    _, ny, nz = node_shape
    ix, iy, iz = np.nonzero(node_mask)
    if ix.size == 0:
        raise ValueError("Load node mask is empty")
    nids = (ix * ny + iy) * nz + iz
    f = np.zeros(n_dofs, dtype=np.float64)
    f[3 * nids + component] = total_force / float(nids.size)
    return f


def make_cantilever_case(
    shape: Tuple[int, int, int] = (24, 8, 8),
    h: float = 1.0,
    E0: float = 1.0,
    nu: float = 0.3,
    volfrac: float = 0.30,
    rmin: float = 1.5,
    penal: float = 3.0,
    total_load: float = -1.0,
    load_region: Literal["bottom_edge", "end_face"] = "bottom_edge",
) -> SIMPCase:
    """Case 1: 3D cantilever beam fixed at ``x = 0`` with downward tip load."""
    nelx, nely, nelz = shape
    node_shape = (nelx + 1, nely + 1, nelz + 1)
    n_dofs = 3 * (nelx + 1) * (nely + 1) * (nelz + 1)

    fixed_nodes = np.zeros(node_shape, dtype=bool)
    fixed_nodes[0, :, :] = True
    fixed_dofs = _node_dofs_on_mask(node_shape, fixed_nodes)

    load_nodes = np.zeros(node_shape, dtype=bool)
    if load_region == "bottom_edge":
        load_nodes[nelx, :, 0] = True
    elif load_region == "end_face":
        load_nodes[nelx, :, :] = True
    else:
        raise ValueError(f"Unknown load_region: {load_region}")

    f = _distribute_load(n_dofs, node_shape, load_nodes, component=2, total_force=total_load)

    return SIMPCase(
        name="cantilever",
        title="Cantilever Beam",
        shape=shape,
        h=h,
        E0=E0,
        nu=nu,
        volfrac=volfrac,
        rmin=rmin,
        penal=penal,
        fixed_dofs=fixed_dofs,
        f=f,
        frozen_mask=np.zeros(shape, dtype=bool),
        void_mask=np.zeros(shape, dtype=bool),
        description="Fixed at x=0 face; downward -z tip load at x=L.",
    )


def make_pyramid_case(
    shape: Tuple[int, int, int] = (16, 16, 12),
    h: float = 1.0,
    E0: float = 1.0,
    nu: float = 0.3,
    volfrac: float = 0.22,
    rmin: float = 1.5,
    penal: float = 3.0,
    total_load: float = -1.0,
) -> SIMPCase:
    """Case 2: Pyramid — centered loaded top plate (frozen), perimeter base support."""
    nelx, nely, nelz = shape
    node_shape = (nelx + 1, nely + 1, nelz + 1)
    n_dofs = 3 * (nelx + 1) * (nely + 1) * (nelz + 1)

    # Centered square frozen top plate (approx 25% of width, at least 2x2 voxels).
    px = max(2, nelx // 4)
    py = max(2, nely // 4)
    x0 = (nelx - px) // 2
    y0 = (nely - py) // 2

    frozen_mask = np.zeros(shape, dtype=bool)
    frozen_mask[x0 : x0 + px, y0 : y0 + py, nelz - 1] = True

    # Distribute downward load across the top nodes of the frozen plate.
    load_nodes = np.zeros(node_shape, dtype=bool)
    load_nodes[x0 : x0 + px + 1, y0 : y0 + py + 1, nelz] = True
    f = _distribute_load(n_dofs, node_shape, load_nodes, component=2, total_force=total_load)

    # Fixed along the outer perimeter of the base z = 0.
    fixed_nodes = np.zeros(node_shape, dtype=bool)
    fixed_nodes[0, :, 0] = True
    fixed_nodes[nelx, :, 0] = True
    fixed_nodes[:, 0, 0] = True
    fixed_nodes[:, nely, 0] = True
    fixed_dofs = _node_dofs_on_mask(node_shape, fixed_nodes)

    return SIMPCase(
        name="pyramid",
        title="Pyramid Support",
        shape=shape,
        h=h,
        E0=E0,
        nu=nu,
        volfrac=volfrac,
        rmin=rmin,
        penal=penal,
        fixed_dofs=fixed_dofs,
        f=f,
        frozen_mask=frozen_mask,
        void_mask=np.zeros(shape, dtype=bool),
        description="Centered frozen top plate with -z load; perimeter fixed at z=0.",
    )


def make_tripod_case(
    shape: Tuple[int, int, int] = (16, 16, 12),
    h: float = 1.0,
    E0: float = 1.0,
    nu: float = 0.3,
    volfrac: float = 0.22,
    rmin: float = 1.5,
    penal: float = 3.0,
    total_load: float = -1.0,
) -> SIMPCase:
    """Case 3: Tripod — centered loaded top plate (frozen), 3 triangular base pads."""
    nelx, nely, nelz = shape
    node_shape = (nelx + 1, nely + 1, nelz + 1)
    n_dofs = 3 * (nelx + 1) * (nely + 1) * (nelz + 1)

    # Centered circular frozen top plate at z = nelz - 1.
    ex, ey = np.meshgrid(
        np.arange(nelx) + 0.5,
        np.arange(nely) + 0.5,
        indexing="ij",
    )
    cx, cy = 0.5 * nelx, 0.5 * nely
    r_top = max(1.6, 0.22 * min(nelx, nely))
    top_disk = (ex - cx) ** 2 + (ey - cy) ** 2 <= r_top**2

    frozen_mask = np.zeros(shape, dtype=bool)
    frozen_mask[:, :, nelz - 1] = top_disk

    # Load all top nodes touching the frozen plate.
    nx_grid, ny_grid = np.meshgrid(np.arange(nelx + 1), np.arange(nely + 1), indexing="ij")
    load_nodes = np.zeros(node_shape, dtype=bool)
    load_nodes[:, :, nelz] = (nx_grid - cx) ** 2 + (ny_grid - cy) ** 2 <= r_top**2
    f = _distribute_load(n_dofs, node_shape, load_nodes, component=2, total_force=total_load)

    # Three base support pads arranged at 120-degree intervals on z = 0.
    r_ring = 0.42 * min(nelx, nely)
    r_pad = max(1.4, 0.12 * min(nelx, nely))
    fixed_nodes = np.zeros(node_shape, dtype=bool)
    for angle_deg in (90.0, 210.0, 330.0):
        ang = np.deg2rad(angle_deg)
        px = cx + r_ring * np.cos(ang)
        py = cy + r_ring * np.sin(ang)
        pad = (nx_grid - px) ** 2 + (ny_grid - py) ** 2 <= r_pad**2
        fixed_nodes[:, :, 0] |= pad

    fixed_dofs = _node_dofs_on_mask(node_shape, fixed_nodes)

    return SIMPCase(
        name="tripod",
        title="Tripod Support",
        shape=shape,
        h=h,
        E0=E0,
        nu=nu,
        volfrac=volfrac,
        rmin=rmin,
        penal=penal,
        fixed_dofs=fixed_dofs,
        f=f,
        frozen_mask=frozen_mask,
        void_mask=np.zeros(shape, dtype=bool),
        description="Centered circular frozen top plate with -z load; 3 base pads at 120 deg.",
    )


def make_four_leg_case(
    shape: Tuple[int, int, int] = (16, 16, 12),
    h: float = 1.0,
    E0: float = 1.0,
    nu: float = 0.3,
    volfrac: float = 0.25,
    rmin: float = 1.5,
    penal: float = 3.0,
    total_load: float = -1.0,
) -> SIMPCase:
    """Case 4: Four-leg support — full loaded top plate (frozen), 4 corner base pads."""
    nelx, nely, nelz = shape
    node_shape = (nelx + 1, nely + 1, nelz + 1)
    n_dofs = 3 * (nelx + 1) * (nely + 1) * (nelz + 1)

    # Full top layer is a frozen loaded plate.
    frozen_mask = np.zeros(shape, dtype=bool)
    frozen_mask[:, :, nelz - 1] = True

    load_nodes = np.zeros(node_shape, dtype=bool)
    load_nodes[:, :, nelz] = True
    f = _distribute_load(n_dofs, node_shape, load_nodes, component=2, total_force=total_load)

    # 4 corner support pads on z = 0 (pad_w x pad_w nodes at each corner).
    pad_w = max(2, min(nelx, nely) // 6)
    fixed_nodes = np.zeros(node_shape, dtype=bool)
    fixed_nodes[:pad_w, :pad_w, 0] = True
    fixed_nodes[-pad_w:, :pad_w, 0] = True
    fixed_nodes[:pad_w, -pad_w:, 0] = True
    fixed_nodes[-pad_w:, -pad_w:, 0] = True
    fixed_dofs = _node_dofs_on_mask(node_shape, fixed_nodes)

    return SIMPCase(
        name="four_leg",
        title="Four-Leg Support",
        shape=shape,
        h=h,
        E0=E0,
        nu=nu,
        volfrac=volfrac,
        rmin=rmin,
        penal=penal,
        fixed_dofs=fixed_dofs,
        f=f,
        frozen_mask=frozen_mask,
        void_mask=np.zeros(shape, dtype=bool),
        description="Full frozen top plate with uniform -z load; 4 corner support pads at z=0.",
    )


def get_all_cases() -> Dict[str, SIMPCase]:
    """Return all four default validation cases keyed by name."""
    cases = [
        make_cantilever_case(),
        make_pyramid_case(),
        make_tripod_case(),
        make_four_leg_case(),
    ]
    return {c.name: c for c in cases}
