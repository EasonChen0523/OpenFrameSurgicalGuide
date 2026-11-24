"""3D SIMP topology optimization with density filtering and OC update.

Implements standard Solid Isotropic Material with Penalization (SIMP):
- Penalized stiffness: ``E(x) = Emin + x^p * (E0 - Emin)`` with ``p = 3`` and
  ``Emin = 1e-9 * E0``.
- Cone density filter of radius ``rmin`` (in voxel units).
- Optimality Criteria (OC) update with move limit ``0.2`` and bisection on the
  active-domain volume constraint.
- Support for ``frozen_mask`` (fixed density 1) and ``void_mask`` (fixed 0).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Literal, Optional, Tuple

import numpy as np
from scipy import sparse

from simp.fea_hex8 import VoxelFEASolver


@dataclass
class SIMPResult:
    """Output container for a 3D SIMP topology optimization run."""

    density: np.ndarray
    density_history: List[np.ndarray]
    compliance_history: List[float]
    volume_history: List[float]
    change_history: List[float]
    iterations: int
    converged: bool
    runtime_s: float
    u_final: np.ndarray


def build_density_filter(
    shape: Tuple[int, int, int],
    rmin: float,
) -> Tuple[sparse.csr_matrix, np.ndarray]:
    """Build the 3D cone density filter matrix ``H`` and row sums ``Hs``.

    Parameters
    ----------
    shape : tuple[int, int, int]
        Voxel grid shape ``(nelx, nely, nelz)``.
    rmin : float
        Filter radius in voxel units. Values ``<= 1.0`` return the identity.

    Returns
    -------
    H : scipy.sparse.csr_matrix
        Symmetric filter weight matrix of shape ``(n_elem, n_elem)``.
    Hs : np.ndarray
        Row sums of ``H``, shape ``(n_elem,)``.
    """
    nelx, nely, nelz = (int(shape[0]), int(shape[1]), int(shape[2]))
    n_elem = nelx * nely * nelz
    if rmin <= 1.0:
        return sparse.eye(n_elem, format="csr", dtype=np.float64), np.ones(n_elem, dtype=np.float64)

    r_ceil = int(np.ceil(rmin)) - 1
    row_chunks: List[np.ndarray] = []
    col_chunks: List[np.ndarray] = []
    val_chunks: List[np.ndarray] = []

    stride_x = nely * nelz
    stride_y = nelz

    for dx in range(-r_ceil, r_ceil + 1):
        x0_start = max(0, -dx)
        x0_end = min(nelx, nelx - dx)
        if x0_start >= x0_end:
            continue
        for dy in range(-r_ceil, r_ceil + 1):
            y0_start = max(0, -dy)
            y0_end = min(nely, nely - dy)
            if y0_start >= y0_end:
                continue
            for dz in range(-r_ceil, r_ceil + 1):
                dist = float(np.sqrt(dx * dx + dy * dy + dz * dz))
                weight = rmin - dist
                if weight <= 0.0:
                    continue
                z0_start = max(0, -dz)
                z0_end = min(nelz, nelz - dz)
                if z0_start >= z0_end:
                    continue

                xs = np.arange(x0_start, x0_end, dtype=np.int64)
                ys = np.arange(y0_start, y0_end, dtype=np.int64)
                zs = np.arange(z0_start, z0_end, dtype=np.int64)
                gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")

                i_idx = (gx * stride_x + gy * stride_y + gz).ravel()
                j_idx = ((gx + dx) * stride_x + (gy + dy) * stride_y + (gz + dz)).ravel()

                row_chunks.append(i_idx)
                col_chunks.append(j_idx)
                val_chunks.append(np.full(i_idx.size, weight, dtype=np.float64))

    rows = np.concatenate(row_chunks)
    cols = np.concatenate(col_chunks)
    vals = np.concatenate(val_chunks)
    H = sparse.coo_matrix((vals, (rows, cols)), shape=(n_elem, n_elem)).tocsr()
    Hs = np.asarray(H.sum(axis=1)).ravel()
    return H, Hs


def run_simp(
    shape: Tuple[int, int, int],
    volfrac: float,
    fixed_dofs: np.ndarray,
    f: np.ndarray,
    *,
    h: float = 1.0,
    E0: float = 1.0,
    Emin: Optional[float] = None,
    nu: float = 0.3,
    penal: float = 3.0,
    rmin: float = 1.5,
    move: float = 0.2,
    max_iter: int = 60,
    tol: float = 0.01,
    frozen_mask: Optional[np.ndarray] = None,
    void_mask: Optional[np.ndarray] = None,
    solver: Literal["auto", "spsolve", "cg_pyamg", "cg_jacobi"] = "auto",
    direct_max_dofs: int = 12000,
    cg_rtol: float = 1e-6,
    history_stride: int = 1,
) -> SIMPResult:
    """Run 3D SIMP compliance minimization on a regular voxel grid.

    Parameters
    ----------
    shape : tuple[int, int, int]
        Voxel grid dimensions ``(nelx, nely, nelz)``.
    volfrac : float
        Target mean physical density over the active (non-void) domain, in (0, 1].
    fixed_dofs : np.ndarray
        Constrained global DOF indices (homogeneous Dirichlet BCs).
    f : np.ndarray
        Global nodal force vector.
    h : float
        Voxel edge length.
    E0 : float
        Solid material Young's modulus.
    Emin : float | None
        Void-element stiffness floor (defaults to ``1e-9 * E0``).
    nu : float
        Poisson's ratio.
    penal : float
        SIMP penalization exponent (default ``3.0``).
    rmin : float
        Density filter radius in voxel units (default ``1.5``).
    move : float
        Optimality Criteria move limit per iteration (default ``0.2``).
    max_iter : int
        Maximum number of SIMP iterations.
    tol : float
        Convergence tolerance on max design-variable change.
    frozen_mask : np.ndarray | None
        Boolean array of shape ``shape`` for non-design solid voxels (density = 1).
    void_mask : np.ndarray | None
        Boolean array of shape ``shape`` for non-design void voxels (density = 0).
    solver : {"auto", "spsolve", "cg_pyamg", "cg_jacobi"}
        Linear solver backend passed to ``VoxelFEASolver``.
    direct_max_dofs : int
        Free-DOF threshold for ``"auto"`` solver selection.
    cg_rtol : float
        Relative residual tolerance for CG solves.
    history_stride : int
        Store a density snapshot every ``history_stride`` iterations (always
        includes the first and final iterations).

    Returns
    -------
    SIMPResult
        Final density, density history, compliance history, volume history,
        convergence status, runtime, and final displacements.
    """
    t0 = time.perf_counter()

    nelx, nely, nelz = (int(shape[0]), int(shape[1]), int(shape[2]))
    n_elem = nelx * nely * nelz
    if not (0.0 < volfrac <= 1.0):
        raise ValueError(f"volfrac must be in (0, 1], got {volfrac}")
    if Emin is None:
        Emin = 1e-9 * E0
    if history_stride < 1:
        raise ValueError(f"history_stride must be >= 1, got {history_stride}")

    if frozen_mask is None:
        frozen = np.zeros(shape, dtype=bool)
    else:
        frozen = np.asarray(frozen_mask, dtype=bool)
        if frozen.shape != shape:
            raise ValueError(f"frozen_mask shape {frozen.shape} != {shape}")

    if void_mask is None:
        void = np.zeros(shape, dtype=bool)
    else:
        void = np.asarray(void_mask, dtype=bool)
        if void.shape != shape:
            raise ValueError(f"void_mask shape {void.shape} != {shape}")

    if np.any(frozen & void):
        raise ValueError("frozen_mask and void_mask must not overlap")

    frozen_flat = frozen.ravel()
    void_flat = void.ravel()
    active_flat = ~void_flat
    design_flat = ~(frozen_flat | void_flat)

    n_active = int(active_flat.sum())
    n_frozen = int(frozen_flat.sum())
    n_design = int(design_flat.sum())
    if n_active == 0:
        raise ValueError("Active domain is empty (all voxels are void)")

    vol_target = volfrac * n_active
    if vol_target < n_frozen - 1e-12:
        raise ValueError(
            f"Target volume ({vol_target:.2f} voxels) is smaller than frozen voxels ({n_frozen})"
        )

    fea = VoxelFEASolver(
        shape=shape,
        h=h,
        nu=nu,
        fixed_dofs=fixed_dofs,
        solver=solver,
        direct_max_dofs=direct_max_dofs,
        cg_rtol=cg_rtol,
    )
    H, Hs = build_density_filter(shape, rmin)
    HT = H.T.tocsr()

    def filter_density(x_vec: np.ndarray) -> np.ndarray:
        xp = (H @ x_vec) / Hs
        xp[frozen_flat] = 1.0
        xp[void_flat] = 0.0
        return xp

    # Initialize design variables so the active volume fraction starts near volfrac.
    x = np.zeros(n_elem, dtype=np.float64)
    x[frozen_flat] = 1.0
    x[void_flat] = 0.0
    if n_design > 0:
        init_val = np.clip((vol_target - n_frozen) / n_design, 1e-3, 1.0)
        x[design_flat] = init_val
    x_phys = filter_density(x)

    density_history: List[np.ndarray] = []
    compliance_history: List[float] = []
    volume_history: List[float] = []
    change_history: List[float] = []

    converged = False
    u = np.zeros(fea.n_dofs, dtype=np.float64)
    prev_change = np.inf

    for it in range(1, max_iter + 1):
        # 1. Material interpolation and FEA solve
        E_elem = Emin + (x_phys**penal) * (E0 - Emin)
        u = fea.solve(E_elem, f)
        ce = fea.element_strain_energy(u)
        compliance = float(np.dot(E_elem, ce))
        vol_cur = float(x_phys[active_flat].mean())

        compliance_history.append(compliance)
        volume_history.append(vol_cur)
        if it == 1 or it % history_stride == 0:
            density_history.append(x_phys.reshape(shape).copy())

        if n_design == 0:
            converged = True
            break

        if it > 5 and prev_change < tol:
            converged = True
            break

        if it == max_iter:
            break

        # 2. Compliance and volume sensitivities w.r.t. physical density
        dc_phys = -penal * (x_phys ** (penal - 1.0)) * (E0 - Emin) * ce
        dv_phys = np.ones(n_elem, dtype=np.float64)

        # Frozen and void voxels have fixed physical density; zero their sensitivity.
        dc_phys[~design_flat] = 0.0
        dv_phys[~design_flat] = 0.0

        # Adjoint of the density filter
        dc = HT @ (dc_phys / Hs)
        dv = HT @ (dv_phys / Hs)

        dc_d = dc[design_flat]
        dv_d = np.maximum(dv[design_flat], 1e-30)
        x_d = x[design_flat]
        neg_dc_d = np.maximum(0.0, -dc_d)

        # 3. Optimality Criteria (OC) update with bisection on volume constraint
        def oc_trial(lmid: float) -> Tuple[np.ndarray, np.ndarray]:
            x_new = x.copy()
            Be = np.sqrt(neg_dc_d / np.maximum(dv_d * lmid, 1e-30))
            x_cand = x_d * Be
            x_new[design_flat] = np.clip(
                x_cand,
                np.maximum(0.0, x_d - move),
                np.minimum(1.0, x_d + move),
            )
            x_new[frozen_flat] = 1.0
            x_new[void_flat] = 0.0
            return x_new, filter_density(x_new)

        l1 = 0.0
        l2 = 1e9
        # Ensure upper bracket l2 yields volume <= vol_target.
        while oc_trial(l2)[1][active_flat].sum() > vol_target and l2 < 1e30:
            l2 *= 10.0

        x_new = x
        xp_new = x_phys
        for _ in range(60):
            if (l2 - l1) / (l1 + l2 + 1e-30) < 1e-5 or (l2 - l1) < 1e-12:
                break
            lmid = 0.5 * (l1 + l2)
            x_new, xp_new = oc_trial(lmid)
            if xp_new[active_flat].sum() > vol_target:
                l1 = lmid
            else:
                l2 = lmid

        prev_change = float(np.max(np.abs(x_new[design_flat] - x_d)))
        change_history.append(prev_change)
        x = x_new
        x_phys = xp_new

    # Ensure the final density snapshot is always present in density_history.
    final_density = x_phys.reshape(shape).copy()
    if not density_history or not np.array_equal(density_history[-1], final_density):
        density_history.append(final_density)

    runtime_s = time.perf_counter() - t0
    return SIMPResult(
        density=final_density,
        density_history=density_history,
        compliance_history=compliance_history,
        volume_history=volume_history,
        change_history=change_history,
        iterations=len(compliance_history),
        converged=converged,
        runtime_s=runtime_s,
        u_final=u,
    )
