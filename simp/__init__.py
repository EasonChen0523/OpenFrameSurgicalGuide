"""Minimal 3D SIMP topology optimization with Hex8 voxel FEA."""

from simp.fea_hex8 import VoxelFEASolver, hex8_element_stiffness
from simp.simp import SIMPResult, build_density_filter, run_simp

__all__ = [
    "VoxelFEASolver",
    "hex8_element_stiffness",
    "SIMPResult",
    "build_density_filter",
    "run_simp",
]
