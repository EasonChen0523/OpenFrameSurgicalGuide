"""Unit and validation tests for 3D Hex8 FEA and SIMP topology optimization."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simp.cases import (  # noqa: E402
    make_cantilever_case,
    make_four_leg_case,
    make_pyramid_case,
    make_tripod_case,
)
from simp.fea_hex8 import VoxelFEASolver, hex8_element_stiffness
from simp.simp import run_simp


def test_hex8_element_stiffness_properties():
    """Hex8 KE must be symmetric, scale linearly with E and h, and have 6 zero modes."""
    ke1 = hex8_element_stiffness(E=1.0, nu=0.3, h=1.0)
    assert ke1.shape == (24, 24)
    np.testing.assert_allclose(ke1, ke1.T, atol=1e-14)

    eigvals = np.linalg.eigvalsh(ke1)
    # 6 rigid-body modes (3 translations + 3 rotations) with zero eigenvalue,
    # 18 positive strain modes.
    np.testing.assert_allclose(eigvals[:6], 0.0, atol=1e-12)
    assert np.all(eigvals[6:] > 1e-3)

    ke_scaled = hex8_element_stiffness(E=2500.0, nu=0.3, h=0.5)
    np.testing.assert_allclose(ke_scaled, 2500.0 * 0.5 * ke1, rtol=1e-12, atol=1e-12)


def test_cantilever_matches_euler_bernoulli():
    """(a) Solid voxel cantilever tip deflection must match Euler-Bernoulli within 10%."""
    # Slender beam: L/H = 8 so Timoshenko shear correction is tiny and
    # trilinear Hex8 bending accuracy is well within 10%.
    nelx, nely, nelz = 32, 4, 4
    h = 0.5
    E0 = 2000.0
    nu = 0.3
    P = 10.0

    case = make_cantilever_case(
        shape=(nelx, nely, nelz),
        h=h,
        E0=E0,
        nu=nu,
        total_load=-P,
        load_region="end_face",
    )
    fea = VoxelFEASolver(
        shape=case.shape,
        h=h,
        nu=nu,
        fixed_dofs=case.fixed_dofs,
        solver="spsolve",
    )
    E_solid = np.full(case.shape, E0, dtype=np.float64)
    u = fea.solve(E_solid, case.f)
    disp = fea.displacement_field(u)  # (nx, ny, nz, 3)

    # Mean downward tip deflection on the loaded end face x = L.
    tip_deflection_fea = -float(disp[nelx, :, :, 2].mean())

    L = nelx * h
    b = nely * h
    H = nelz * h
    I = b * (H**3) / 12.0
    tip_deflection_eb = P * (L**3) / (3.0 * E0 * I)

    rel_err = abs(tip_deflection_fea - tip_deflection_eb) / tip_deflection_eb
    assert rel_err < 0.10, (
        f"Cantilever tip deflection FEA={tip_deflection_fea:.6e} vs "
        f"Euler-Bernoulli={tip_deflection_eb:.6e} (rel_err={rel_err:.2%})"
    )


def test_cg_jacobi_matches_spsolve():
    """Preconditioned CG (Jacobi) must agree closely with direct spsolve."""
    case = make_cantilever_case(shape=(12, 4, 4), total_load=-1.0, load_region="end_face")
    E_elem = np.full(case.shape, 1.0, dtype=np.float64)

    u_direct = VoxelFEASolver(
        case.shape, h=case.h, nu=case.nu, fixed_dofs=case.fixed_dofs, solver="spsolve"
    ).solve(E_elem, case.f)
    u_cg = VoxelFEASolver(
        case.shape,
        h=case.h,
        nu=case.nu,
        fixed_dofs=case.fixed_dofs,
        solver="cg_jacobi",
        cg_rtol=1e-8,
    ).solve(E_elem, case.f)

    np.testing.assert_allclose(u_cg, u_direct, rtol=1e-5, atol=1e-8)


def test_simp_compliance_decreases_and_volume_matches_target():
    """(b) Compliance must decrease overall and final volume fraction match target within 1%."""
    volfrac = 0.30
    case = make_cantilever_case(shape=(12, 4, 6), volfrac=volfrac, rmin=1.5)
    res = run_simp(
        shape=case.shape,
        volfrac=case.volfrac,
        fixed_dofs=case.fixed_dofs,
        f=case.f,
        h=case.h,
        E0=case.E0,
        nu=case.nu,
        penal=case.penal,
        rmin=case.rmin,
        max_iter=25,
        tol=0.01,
    )

    assert len(res.compliance_history) >= 5
    assert len(res.density_history) >= 2
    # Overall compliance must decrease substantially from initial uniform field.
    assert res.compliance_history[-1] < res.compliance_history[0]
    assert res.compliance_history[-1] < 0.7 * res.compliance_history[0]

    # Final volume fraction must equal target within 1% (0.01 absolute).
    final_vol = float(res.density.mean())
    assert abs(final_vol - volfrac) <= 0.01, (
        f"Final volume fraction {final_vol:.4f} differs from target {volfrac:.4f}"
    )


@pytest.mark.parametrize(
    "case_fn",
    [make_pyramid_case, make_tripod_case, make_four_leg_case],
)
def test_frozen_and_void_masks_respected(case_fn):
    """(c) Frozen voxels must stay at density 1 and void voxels at 0."""
    case = case_fn(shape=(8, 8, 6), volfrac=0.30, rmin=1.4)

    # Also add a small void notch in the design region (disjoint from frozen_mask)
    # to verify void_mask enforcement simultaneously.
    void_mask = np.zeros(case.shape, dtype=bool)
    void_mask[3:5, 3:5, 2] = True
    void_mask &= ~case.frozen_mask

    res = run_simp(
        shape=case.shape,
        volfrac=case.volfrac,
        fixed_dofs=case.fixed_dofs,
        f=case.f,
        h=case.h,
        E0=case.E0,
        nu=case.nu,
        penal=case.penal,
        rmin=case.rmin,
        frozen_mask=case.frozen_mask,
        void_mask=void_mask,
        max_iter=15,
        tol=0.01,
    )

    assert np.any(case.frozen_mask)
    assert np.any(void_mask)

    for snap in res.density_history:
        np.testing.assert_allclose(snap[case.frozen_mask], 1.0, atol=1e-12)
        np.testing.assert_allclose(snap[void_mask], 0.0, atol=1e-12)

    np.testing.assert_allclose(res.density[case.frozen_mask], 1.0, atol=1e-12)
    np.testing.assert_allclose(res.density[void_mask], 0.0, atol=1e-12)

    # Compliance decreases and active-domain volume fraction hits target within 1%.
    assert res.compliance_history[-1] < res.compliance_history[0]
    active_vol = float(res.density[~void_mask].mean())
    assert abs(active_vol - case.volfrac) <= 0.01
