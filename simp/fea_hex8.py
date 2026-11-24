"""8-node trilinear hexahedral (Hex8) voxel finite element solver.

Provides:
- Exact 2x2x2 Gauss-integrated isotropic linear elastic Hex8 element stiffness
  for a cubic voxel of edge length ``h``.
- Regular 3D voxel grid indexing and sparse global stiffness assembly.
- Dirichlet boundary condition enforcement and nodal load vectors.
- Linear solve via ``scipy.sparse.linalg.spsolve`` (small grids) or
  preconditioned Conjugate Gradient with PyAMG (optional) or Jacobi
  preconditioning (larger grids).
"""

from __future__ import annotations

from typing import Literal, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg, spsolve

try:
    import pyamg  # type: ignore

    HAS_PYAMG = True
except ImportError:  # pragma: no cover - optional dependency
    pyamg = None
    HAS_PYAMG = False


# Corner offsets (dx, dy, dz) in {0, 1}^3 for the 8 nodes of a Hex8 element.
HEX8_CORNER_OFFSETS = np.array(
    [
        [0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [1, 1, 1],
        [0, 1, 1],
    ],
    dtype=np.int64,
)

# Reference coordinates (xi, eta, zeta) in {-1, +1}^3 matching HEX8_CORNER_OFFSETS.
_HEX8_REF_COORDS = (2 * HEX8_CORNER_OFFSETS - 1).astype(np.float64)


def isotropic_constitutive_matrix(E: float, nu: float) -> np.ndarray:
    """Return the 6x6 isotropic linear elastic constitutive matrix C.

    Uses Voigt ordering ``[exx, eyy, ezz, gxy, gyz, gzx]``.
    """
    if E <= 0.0:
        raise ValueError(f"Young's modulus E must be positive, got {E}")
    if not (-1.0 < nu < 0.5):
        raise ValueError(f"Poisson's ratio nu must be in (-1, 0.5), got {nu}")

    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))

    C = np.zeros((6, 6), dtype=np.float64)
    C[:3, :3] = lam
    C[0, 0] = C[1, 1] = C[2, 2] = lam + 2.0 * mu
    C[3, 3] = C[4, 4] = C[5, 5] = mu
    return C


def hex8_element_stiffness(
    E: float = 1.0,
    nu: float = 0.3,
    h: float = 1.0,
) -> np.ndarray:
    """Compute the 24x24 stiffness matrix for a cubic Hex8 element of size ``h``.

    DOF ordering per node is ``(ux, uy, uz)`` for the 8 nodes ordered according
    to ``HEX8_CORNER_OFFSETS``. Integrated exactly with 2x2x2 Gauss quadrature.
    """
    if h <= 0.0:
        raise ValueError(f"Voxel edge length h must be positive, got {h}")

    C = isotropic_constitutive_matrix(E, nu)
    gp = np.array([-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)], dtype=np.float64)

    # For a cube of side h, Jacobian J = (h/2) * I_3, det(J) = (h/2)^3,
    # and dN/dx = (2/h) * dN/dxi.
    inv_j = 2.0 / h
    det_j = (h * 0.5) ** 3

    xi_a = _HEX8_REF_COORDS[:, 0]
    eta_a = _HEX8_REF_COORDS[:, 1]
    zeta_a = _HEX8_REF_COORDS[:, 2]

    KE = np.zeros((24, 24), dtype=np.float64)
    B = np.zeros((6, 24), dtype=np.float64)

    for xi in gp:
        for eta in gp:
            for zeta in gp:
                dN_dxi = 0.125 * xi_a * (1.0 + eta_a * eta) * (1.0 + zeta_a * zeta)
                dN_deta = 0.125 * (1.0 + xi_a * xi) * eta_a * (1.0 + zeta_a * zeta)
                dN_dzeta = 0.125 * (1.0 + xi_a * xi) * (1.0 + eta_a * eta) * zeta_a

                dN_dx = dN_dxi * inv_j
                dN_dy = dN_deta * inv_j
                dN_dz = dN_dzeta * inv_j

                B.fill(0.0)
                B[0, 0::3] = dN_dx
                B[1, 1::3] = dN_dy
                B[2, 2::3] = dN_dz
                B[3, 0::3] = dN_dy
                B[3, 1::3] = dN_dx
                B[4, 1::3] = dN_dz
                B[4, 2::3] = dN_dy
                B[5, 0::3] = dN_dz
                B[5, 2::3] = dN_dx

                KE += (B.T @ C @ B) * det_j

    return 0.5 * (KE + KE.T)


class VoxelFEASolver:
    """Regular 3D Hex8 voxel grid finite element assembler and solver.

    Parameters
    ----------
    shape : tuple[int, int, int]
        Number of voxel elements ``(nelx, nely, nelz)``.
    h : float
        Cubic voxel edge length.
    nu : float
        Poisson's ratio (isotropic).
    fixed_dofs : np.ndarray
        1D integer array of constrained global DOF indices (homogeneous Dirichlet).
    solver : {"auto", "spsolve", "cg_pyamg", "cg_jacobi"}
        Linear solver backend. ``"auto"`` uses ``spsolve`` when the number of
        free DOFs is at most ``direct_max_dofs``, otherwise CG with PyAMG
        (if installed) or Jacobi preconditioning.
    direct_max_dofs : int
        Free-DOF threshold below which ``"auto"`` uses ``spsolve``.
    cg_rtol : float
        Relative residual tolerance for iterative CG solves.
    cg_maxiter : int | None
        Maximum iterations for CG (defaults to ``max(2000, n_free)``).
    """

    def __init__(
        self,
        shape: Tuple[int, int, int],
        h: float = 1.0,
        nu: float = 0.3,
        fixed_dofs: Optional[np.ndarray] = None,
        solver: Literal["auto", "spsolve", "cg_pyamg", "cg_jacobi"] = "auto",
        direct_max_dofs: int = 12000,
        cg_rtol: float = 1e-6,
        cg_maxiter: Optional[int] = None,
    ) -> None:
        nelx, nely, nelz = (int(shape[0]), int(shape[1]), int(shape[2]))
        if nelx <= 0 or nely <= 0 or nelz <= 0:
            raise ValueError(f"Grid dimensions must be positive, got {shape}")

        self.shape = (nelx, nely, nelz)
        self.node_shape = (nelx + 1, nely + 1, nelz + 1)
        self.h = float(h)
        self.nu = float(nu)
        self.n_elem = nelx * nely * nelz
        self.n_nodes = (nelx + 1) * (nely + 1) * (nelz + 1)
        self.n_dofs = 3 * self.n_nodes
        self.solver = solver
        self.direct_max_dofs = int(direct_max_dofs)
        self.cg_rtol = float(cg_rtol)
        self.cg_maxiter = cg_maxiter

        # Unit-modulus (E=1) element stiffness matrix.
        self.KE0 = hex8_element_stiffness(E=1.0, nu=self.nu, h=self.h)
        self._ke0_flat = self.KE0.ravel()

        # Precompute element-to-DOF connectivity (n_elem, 24).
        self.edof_mat = self._build_edof_mat()

        # Boundary conditions.
        if fixed_dofs is None:
            fixed = np.empty(0, dtype=np.int64)
        else:
            fixed = np.unique(np.asarray(fixed_dofs, dtype=np.int64))
            if fixed.size > 0 and (fixed.min() < 0 or fixed.max() >= self.n_dofs):
                raise ValueError("fixed_dofs contains out-of-range DOF indices")
        self.fixed_dofs = fixed

        free_mask = np.ones(self.n_dofs, dtype=bool)
        free_mask[self.fixed_dofs] = False
        self.free_dofs = np.nonzero(free_mask)[0].astype(np.int64)
        self.n_free = int(self.free_dofs.size)

        # Precompute sparse COO indices restricted to free DOFs for fast assembly.
        dof_to_free = np.full(self.n_dofs, -1, dtype=np.int64)
        dof_to_free[self.free_dofs] = np.arange(self.n_free, dtype=np.int64)

        edof_free = dof_to_free[self.edof_mat]  # (n_elem, 24)
        rows = np.repeat(edof_free, 24, axis=1)  # (n_elem, 576)
        cols = np.tile(edof_free, (1, 24))  # (n_elem, 576)
        keep = (rows >= 0) & (cols >= 0)

        self._rows_ff = rows[keep].astype(np.int32)
        self._cols_ff = cols[keep].astype(np.int32)
        self._elem_idx_ff = np.broadcast_to(
            np.arange(self.n_elem, dtype=np.int32)[:, None], rows.shape
        )[keep]
        self._ke_val_ff = np.broadcast_to(self._ke0_flat[None, :], rows.shape)[keep].copy()

        self._last_u_free: Optional[np.ndarray] = None

    def _build_edof_mat(self) -> np.ndarray:
        """Build (n_elem, 24) array of global DOF indices for every voxel."""
        nelx, nely, nelz = self.shape
        nx, ny, nz = self.node_shape

        ex, ey, ez = np.meshgrid(
            np.arange(nelx, dtype=np.int64),
            np.arange(nely, dtype=np.int64),
            np.arange(nelz, dtype=np.int64),
            indexing="ij",
        )
        ex = ex.ravel()
        ey = ey.ravel()
        ez = ez.ravel()

        edof = np.empty((self.n_elem, 24), dtype=np.int64)
        for local_node, (dx, dy, dz) in enumerate(HEX8_CORNER_OFFSETS):
            nid = ((ex + dx) * ny + (ey + dy)) * nz + (ez + dz)
            edof[:, 3 * local_node] = 3 * nid
            edof[:, 3 * local_node + 1] = 3 * nid + 1
            edof[:, 3 * local_node + 2] = 3 * nid + 2
        return edof

    def node_id(
        self,
        ix: np.ndarray | int,
        iy: np.ndarray | int,
        iz: np.ndarray | int,
    ) -> np.ndarray | int:
        """Map grid node coordinates ``(ix, iy, iz)`` to flat node index."""
        _, ny, nz = self.node_shape
        return (ix * ny + iy) * nz + iz

    def node_dofs(
        self,
        ix: np.ndarray | int,
        iy: np.ndarray | int,
        iz: np.ndarray | int,
        components: Tuple[int, ...] = (0, 1, 2),
    ) -> np.ndarray:
        """Return 1D array of global DOF indices for the specified nodes."""
        nids = np.atleast_1d(np.asarray(self.node_id(ix, iy, iz), dtype=np.int64)).ravel()
        dofs = np.concatenate([3 * nids + c for c in components])
        return np.unique(dofs)

    def assemble_global(self, element_E: np.ndarray) -> sparse.csc_matrix:
        """Assemble the full global stiffness matrix ``K`` (n_dofs x n_dofs)."""
        E_flat = np.asarray(element_E, dtype=np.float64).ravel()
        if E_flat.size != self.n_elem:
            raise ValueError(f"Expected {self.n_elem} element moduli, got {E_flat.size}")

        rows = np.repeat(self.edof_mat, 24, axis=1).ravel()
        cols = np.tile(self.edof_mat, (1, 24)).ravel()
        vals = (E_flat[:, None] * self._ke0_flat[None, :]).ravel()
        return sparse.coo_matrix((vals, (rows, cols)), shape=(self.n_dofs, self.n_dofs)).tocsc()

    def assemble_free(
        self,
        element_E: np.ndarray,
        fmt: Literal["csc", "csr"] = "csc",
    ) -> sparse.spmatrix:
        """Assemble the reduced stiffness matrix ``K_ff`` on free DOFs."""
        E_flat = np.asarray(element_E, dtype=np.float64).ravel()
        if E_flat.size != self.n_elem:
            raise ValueError(f"Expected {self.n_elem} element moduli, got {E_flat.size}")

        vals = E_flat[self._elem_idx_ff] * self._ke_val_ff
        coo = sparse.coo_matrix(
            (vals, (self._rows_ff, self._cols_ff)),
            shape=(self.n_free, self.n_free),
        )
        return coo.tocsr() if fmt == "csr" else coo.tocsc()

    def _choose_backend(self) -> Literal["spsolve", "cg_pyamg", "cg_jacobi"]:
        if self.solver == "auto":
            if self.n_free <= self.direct_max_dofs:
                return "spsolve"
            return "cg_pyamg" if HAS_PYAMG else "cg_jacobi"
        if self.solver == "cg_pyamg" and not HAS_PYAMG:
            return "cg_jacobi"
        return self.solver

    def solve(
        self,
        element_E: np.ndarray,
        f: np.ndarray,
        u_init: Optional[np.ndarray] = None,
        warm_start: bool = True,
    ) -> np.ndarray:
        """Solve ``K(element_E) u = f`` with homogeneous Dirichlet BCs.

        Parameters
        ----------
        element_E : np.ndarray
            Young's modulus per voxel, shape ``(nelx, nely, nelz)`` or ``(n_elem,)``.
        f : np.ndarray
            Global nodal load vector of length ``n_dofs``.
        u_init : np.ndarray | None
            Optional initial guess (full length ``n_dofs``) for iterative CG.
        warm_start : bool
            If True and ``u_init`` is None, reuse the previous solution as CG
            initial guess.

        Returns
        -------
        u : np.ndarray
            Global nodal displacement vector of length ``n_dofs``.
        """
        f_vec = np.asarray(f, dtype=np.float64).ravel()
        if f_vec.size != self.n_dofs:
            raise ValueError(f"Force vector length {f_vec.size} != n_dofs {self.n_dofs}")

        u = np.zeros(self.n_dofs, dtype=np.float64)
        if self.n_free == 0:
            return u

        f_free = f_vec[self.free_dofs]
        if np.linalg.norm(f_free) == 0.0:
            return u

        backend = self._choose_backend()

        if backend == "spsolve":
            K_ff = self.assemble_free(element_E, fmt="csc")
            u_free = spsolve(K_ff, f_free)
        else:
            K_csr = self.assemble_free(element_E, fmt="csr")
            if backend == "cg_pyamg" and HAS_PYAMG:
                ml = pyamg.smoothed_aggregation_solver(K_csr)
                M = ml.aspreconditioner(cycle="V")
            else:
                diag = K_csr.diagonal()
                inv_diag = np.where(diag > 0.0, 1.0 / diag, 1.0)
                M = LinearOperator(
                    K_csr.shape,
                    matvec=lambda x: inv_diag * x,
                    dtype=np.float64,
                )

            x0 = None
            if u_init is not None:
                x0 = np.asarray(u_init, dtype=np.float64).ravel()[self.free_dofs]
            elif warm_start and self._last_u_free is not None:
                x0 = self._last_u_free

            maxiter = self.cg_maxiter or max(2000, self.n_free)
            u_free, info = cg(
                K_csr,
                f_free,
                x0=x0,
                rtol=self.cg_rtol,
                atol=0.0,
                maxiter=maxiter,
                M=M,
            )
            if info != 0:
                # Fallback to direct solve if CG fails to converge within maxiter.
                u_free = spsolve(K_csr.tocsc(), f_free)

        self._last_u_free = u_free
        u[self.free_dofs] = u_free
        return u

    def element_strain_energy(self, u: np.ndarray) -> np.ndarray:
        """Compute unit-modulus strain energy ``u_e^T KE0 u_e`` for every voxel."""
        u_vec = np.asarray(u, dtype=np.float64).ravel()
        Ue = u_vec[self.edof_mat]  # (n_elem, 24)
        return np.einsum("ij,jk,ik->i", Ue, self.KE0, Ue)

    def displacement_field(self, u: np.ndarray) -> np.ndarray:
        """Reshape global displacement vector into ``(nx, ny, nz, 3)``."""
        return np.asarray(u, dtype=np.float64).reshape((*self.node_shape, 3))
