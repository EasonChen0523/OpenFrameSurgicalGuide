# 3D SIMP Topology Optimization Validation (Hex8 Voxel FEA)

This document summarizes the standalone validation of the minimal 3D SIMP topology optimization module (`simp/`) on four canonical benchmark problems before integrating it into the surgical guide pipeline (see GitHub issue #3).

## Setup & Formulation

### Finite Element Model (`simp/fea_hex8.py`)
- **Element**: 8-node trilinear hexahedron (Hex8) on a regular cubic voxel grid of edge length $h$, integrated exactly with $2 \times 2 \times 2$ Gauss-Legendre quadrature.
- **Constitutive law**: Linear elastic, isotropic, parameterized by Young's modulus $E$ and Poisson's ratio $\nu$.
- **Linear solver**: Reduced free-DOF sparse assembly (`K_ff`) solved with `scipy.sparse.linalg.spsolve` for small grids ($\le 12{,}000$ free DOFs) and warm-started Preconditioned Conjugate Gradient (`cg`) with PyAMG smoothed aggregation (when installed) or Jacobi diagonal preconditioning for larger grids.
- **Analytical verification**: On a solid slender cantilever (`32x4x4`, $h = 0.5$, $E = 2000$, $\nu = 0.3$, $L/H = 8$), the Hex8 tip deflection matches Euler-Bernoulli beam theory ($\delta = P L^3 / (3 E I)$) within 10% (verified in `tests/test_simp_hex8.py`).

### SIMP Optimizer (`simp/simp.py`)
- **Material interpolation**:
  $$E(\tilde{\rho}_e) = E_{\min} + \tilde{\rho}_e^p (E_0 - E_{\min}), \qquad p = 3, \quad E_{\min} = 10^{-9} E_0$$
- **Density filter**: 3D linear cone filter of radius $r_{\min}$ (in voxel units) applied to design variables, with exact adjoint sensitivity filtering.
- **Masks**: `frozen_mask` enforces $\tilde{\rho}_e = 1$ (non-design solid, e.g. loaded top plate) and `void_mask` enforces $\tilde{\rho}_e = 0$ (non-design void) at every iteration.
- **Update rule**: Optimality Criteria (OC) with move limit $m = 0.2$ and bisection on the active-domain physical volume constraint.

## Parameters

All four cases were executed via `python scripts/run_simp_cases.py` using `E0 = 1.0`, `Emin = 1e-9`, `nu = 0.3`, `h = 1.0`, `penal = 3.0`, `rmin = 1.5`, `move = 0.2`, `max_iter = 50`, `tol = 0.01`, and total downward load $F_z = -1.0$:

| Case | Boundary Conditions & Frozen Mask |
| --- | --- |
| **Cantilever Beam** | Fixed (`ux=uy=uz=0`) at $x = 0$ face; downward tip load along bottom-right edge ($x = L, z = 0$). No frozen mask. |
| **Pyramid Support** | Centered $4 \times 4 \times 1$ frozen top plate at $z = H$ with uniform downward load; outer perimeter fixed at $z = 0$. |
| **Tripod Support** | Centered circular frozen top plate at $z = H$ with uniform downward load; 3 circular support pads at $120^\circ$ intervals on $z = 0$. |
| **Four-Leg Support** | Full $16 \times 16 \times 1$ frozen top plate at $z = H$ with uniform downward load; 4 corner support pads on $z = 0$. |

## Results

Measured on a Windows laptop (Python 3.11, NumPy 2.4, SciPy 1.17, direct `spsolve` backend since all four coarse grids have $\le 12{,}000$ free DOFs):

| Case | Grid | Target (Final) VolFrac | Iterations | Initial Compliance | Final Compliance | Runtime |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Cantilever Beam | `24x8x8` | 0.30 (0.3000) | 50 | 545.6 | 61.55 | 9.04 s |
| Pyramid Support | `16x16x12` | 0.22 (0.2200) | 50 | 15.59 | 0.6376 | 37.25 s |
| Tripod Support | `16x16x12` | 0.22 (0.2200) | 50 | 16.02 | 0.4459 | 36.87 s |
| Four-Leg Support | `16x16x12` | 0.25 (0.2500) | 50 | 46.8 | 0.7515 | 48.65 s |

Key observations:
- Every case runs well under the 2-minute target (9–49 s).
- Compliance drops smoothly by 89%–98% from the initial uniform field.
- Final active-domain volume fraction matches the target to within $< 10^{-4}$ (well within the 1% threshold).
- Frozen top plates remain strictly at density $1.0$ throughout optimization and cleanly transfer load into the emerging struts.

## Figures

### Normalized Compliance History
![Normalized compliance history across all four cases](simp_figures/compliance_history.png)

### Case 1: Cantilever Beam
![Cantilever beam 3D SIMP result](simp_figures/cantilever.png)

### Case 2: Pyramid Support
![Pyramid support 3D SIMP result](simp_figures/pyramid.png)

### Case 3: Tripod Support
![Tripod support 3D SIMP result](simp_figures/tripod.png)

### Case 4: Four-Leg Support
![Four-leg support 3D SIMP result](simp_figures/four_leg.png)

## Fine-Grid Scaling Study (1.5× per axis, ~3.4× voxels)

To verify mesh-resolution scaling and the iterative CG solver path, all four cases were re-run at 1.5× linear resolution (`rmin = 2.0`, `max_iter = 50`) via `python scripts/run_simp_cases.py --resolution fine`. Because every fine grid exceeds the 12,000 free-DOF threshold, `VoxelFEASolver` automatically switched from direct `spsolve` to warm-started Jacobi-preconditioned CG (`cg_jacobi`).

| Case | Fine Grid | Voxels (~Free DOFs) | Solver | Target (Final) VolFrac | Iterations | Initial Compliance | Final Compliance | Runtime |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Cantilever Beam | `36x12x12` | 5,184 (~18k) | `cg_jacobi` | 0.30 (0.3000) | 50 | 368.4 | 37.47 | 42.96 s |
| Pyramid Support | `24x24x18` | 10,368 (~35k) | `cg_jacobi` | 0.22 (0.2200) | 50 | 11.48 | 0.4061 | 24.46 s |
| Tripod Support | `24x24x18` | 10,368 (~35k) | `cg_jacobi` | 0.22 (0.2200) | 50 | 10.53 | 0.2751 | 34.45 s |
| Four-Leg Support | `24x24x18` | 10,368 (~35k) | `cg_jacobi` | 0.25 (0.2500) | 50 | 11.37 | 0.3958 | 39.63 s |

Key scaling observations:
- Warm-started `cg_jacobi` is **4–15× faster** than direct `spsolve` at these grid sizes (e.g., `24x24x18` pyramid runs in **24.46 s** total vs ~9 s *per iteration* with `spsolve`), so all three `24x24x18` cases actually finished faster than the coarser `16x16x12` `spsolve` runs despite having 3.4× as many voxels.
- Structural features (cantilever web profile, pyramid arches, tripod legs, and four-leg haunches) become noticeably smoother and better resolved while preserving the exact same topologies and target volume fractions.

### Fine-Grid Figures
![Fine-grid normalized compliance history](simp_figures/compliance_history_fine.png)
![Fine-grid cantilever beam](simp_figures/cantilever_fine.png)
![Fine-grid pyramid support](simp_figures/pyramid_fine.png)
![Fine-grid tripod support](simp_figures/tripod_fine.png)
![Fine-grid four-leg support](simp_figures/four_leg_fine.png)

## Ultra-Resolution Study (~24k voxels, ~80k free DOFs)

At higher resolution (`python scripts/run_simp_cases.py --resolution ultra --max-iter 45`) with lower volume fractions (`0.16–0.20`), finer structural features emerge — including Y-shaped branching capitals under the four-leg top plate, slender vaulted arches in the pyramid, and thin-walled 3D truss webs in the cantilever:

| Case | Ultra Grid | Voxels (~Free DOFs) | Solver | Target (Final) VolFrac | Iterations | Initial Compliance | Final Compliance | Runtime |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Cantilever Beam | `60x20x20` | 24,000 (~78k) | `cg_jacobi` | 0.20 (0.2000) | 45 | 754.7 | 36.22 | 380.76 s |
| Pyramid Support | `32x32x24` | 24,576 (~80k) | `cg_jacobi` | 0.16 (0.1600) | 45 | 23.65 | 0.4177 | 64.80 s |
| Tripod Support | `32x32x24` | 24,576 (~80k) | `cg_jacobi` | 0.16 (0.1600) | 45 | 20.06 | 0.2679 | 94.04 s |
| Four-Leg Support | `32x32x24` | 24,576 (~80k) | `cg_jacobi` | 0.18 (0.1800) | 45 | 25.48 | 0.4827 | 113.94 s |

### Ultra-Resolution Figures
![Ultra-resolution normalized compliance history](simp_figures/compliance_history_ultra.png)
![Ultra-resolution cantilever beam](simp_figures/cantilever_ultra.png)
![Ultra-resolution pyramid support](simp_figures/pyramid_ultra.png)
![Ultra-resolution tripod support](simp_figures/tripod_ultra.png)
![Ultra-resolution four-leg support](simp_figures/four_leg_ultra.png)

## Known Limitations

1. **Coarse voxel resolution & staircasing**: Regular Hex8 grids on coarse meshes produce stair-stepped surfaces; converting to a smooth printable surgical guide will require finer grids plus marching-cubes / SDF smoothing.
2. **Intermediate ("gray") densities**: Density filtering without Heaviside projection leaves a 1–2 voxel gray transition band along boundaries; thresholding at $\rho = 0.5$ can slightly alter effective volume and thin-member connectivity.
3. **Linear solver scaling**: `spsolve` (SuperLU) scales super-linearly in memory and time in 3D. Above ~12,000 free DOFs the solver switches to CG; without `pyamg` installed, Jacobi-preconditioned CG converges much more slowly on high-contrast ($10^9$) SIMP stiffness matrices.
4. **Single static load case & linear elasticity**: Current cases optimize compliance for a single static vertical load under small-strain linear elasticity. Real surgical guides experience multi-directional drilling forces and torque, requiring multi-load compliance formulations.
5. **No manufacturing or anatomical constraints yet**: Minimum feature thickness, overhang/3D-printing constraints, and dental undercut / tissue clearance masks are not yet coupled into this standalone validation module.
