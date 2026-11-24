"""Run all four 3D SIMP validation cases and save figures to docs/simp_figures/.

Usage:
    python scripts/run_simp_cases.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simp.cases import (  # noqa: E402
    SIMPCase,
    get_all_cases,
    make_cantilever_case,
    make_four_leg_case,
    make_pyramid_case,
    make_tripod_case,
)
from simp.simp import SIMPResult, run_simp  # noqa: E402


def get_cases_for_resolution(resolution: str) -> Dict[str, SIMPCase]:
    """Return the four validation cases at either 'coarse' or 'fine' (1.5x) resolution."""
    if resolution == "coarse":
        return get_all_cases()
    if resolution == "fine":
        cases = [
            make_cantilever_case(shape=(36, 12, 12), rmin=2.0),
            make_pyramid_case(shape=(24, 24, 18), rmin=2.0),
            make_tripod_case(shape=(24, 24, 18), rmin=2.0),
            make_four_leg_case(shape=(24, 24, 18), rmin=2.0),
        ]
        return {c.name: c for c in cases}
    raise ValueError(f"Unknown resolution: {resolution}")


def _set_equal_3d_axes(ax: plt.Axes, shape: Tuple[int, int, int]) -> None:
    """Set equal aspect ratio on a 3D axes matching the voxel box."""
    nx, ny, nz = shape
    ax.set_xlim(0, nx)
    ax.set_ylim(0, ny)
    ax.set_zlim(0, nz)
    ax.set_box_aspect((nx, ny, nz))


def save_case_figure(
    case: SIMPCase,
    result: SIMPResult,
    out_path: Path,
    threshold: float = 0.5,
) -> None:
    """Save a 2x2 summary figure: 3D voxels, XZ slice, XY slice, compliance history."""
    density = result.density
    nelx, nely, nelz = case.shape

    fig = plt.figure(figsize=(12, 9), dpi=140)
    fig.suptitle(
        f"{case.title}  |  grid={nelx}x{nely}x{nelz}, "
        f"vol={result.volume_history[-1]:.3f} (target {case.volfrac:.2f}), "
        f"iters={result.iterations}, t={result.runtime_s:.1f}s",
        fontsize=12,
        fontweight="bold",
    )

    # 1. 3D voxel visualization (thresholded)
    ax3d = fig.add_subplot(2, 2, 1, projection="3d")
    solid = density >= threshold
    colors = np.empty(case.shape + (4,), dtype=np.float32)
    colors[:] = [0.20, 0.55, 0.65, 0.92]  # teal for optimized design voxels
    if np.any(case.frozen_mask):
        colors[case.frozen_mask] = [0.88, 0.45, 0.18, 0.96]  # orange for frozen plate
    ax3d.voxels(solid, facecolors=colors, edgecolor=(0.1, 0.1, 0.1, 0.25), linewidth=0.3)
    _set_equal_3d_axes(ax3d, case.shape)
    ax3d.set_xlabel("X")
    ax3d.set_ylabel("Y")
    ax3d.set_zlabel("Z")
    elev, azim = (22, -55) if case.name == "cantilever" else (26, -45)
    ax3d.view_init(elev=elev, azim=azim)
    title_3d = f"3D Solid Voxels (rho >= {threshold:.1f})"
    if np.any(case.frozen_mask):
        title_3d += "  [orange = frozen]"
    ax3d.set_title(title_3d, fontsize=10)

    # 2. XZ mid-plane slice (y = nely // 2)
    ax_xz = fig.add_subplot(2, 2, 2)
    iy_mid = nely // 2
    im_xz = ax_xz.imshow(
        density[:, iy_mid, :].T,
        origin="lower",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        aspect="equal",
        interpolation="nearest",
    )
    ax_xz.set_xlabel("X (voxels)")
    ax_xz.set_ylabel("Z (voxels)")
    ax_xz.set_title(f"XZ Slice at y = {iy_mid}", fontsize=10)
    fig.colorbar(im_xz, ax=ax_xz, fraction=0.046, pad=0.04, label="Density")

    # 3. XY mid-height slice (z = nelz // 2)
    ax_xy = fig.add_subplot(2, 2, 3)
    iz_mid = nelz // 2
    im_xy = ax_xy.imshow(
        density[:, :, iz_mid].T,
        origin="lower",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        aspect="equal",
        interpolation="nearest",
    )
    ax_xy.set_xlabel("X (voxels)")
    ax_xy.set_ylabel("Y (voxels)")
    ax_xy.set_title(f"XY Slice at z = {iz_mid}", fontsize=10)
    fig.colorbar(im_xy, ax=ax_xy, fraction=0.046, pad=0.04, label="Density")

    # 4. Compliance & volume history
    ax_hist = fig.add_subplot(2, 2, 4)
    iters = np.arange(1, len(result.compliance_history) + 1)
    c_line = ax_hist.plot(iters, result.compliance_history, "o-", color="#1f77b4", markersize=3, label="Compliance")
    ax_hist.set_xlabel("Iteration")
    ax_hist.set_ylabel("Compliance", color="#1f77b4")
    ax_hist.tick_params(axis="y", labelcolor="#1f77b4")
    ax_hist.grid(True, alpha=0.3)

    ax_vol = ax_hist.twinx()
    v_line = ax_vol.plot(iters, result.volume_history, "--", color="#d62728", linewidth=1.5, label="Volume frac")
    t_line = ax_vol.axhline(case.volfrac, color="#2ca02c", linestyle=":", linewidth=1.5, label="Target vol")
    ax_vol.set_ylabel("Volume fraction", color="#d62728")
    ax_vol.tick_params(axis="y", labelcolor="#d62728")
    ax_vol.set_ylim(0.0, min(1.0, max(case.volfrac * 1.6, 0.5)))

    lines = c_line + v_line + [t_line]
    labels = [ln.get_label() for ln in lines]
    ax_hist.legend(lines, labels, loc="upper right", fontsize=8)
    ax_hist.set_title("Compliance & Volume History", fontsize=10)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def save_compliance_summary(
    results: Dict[str, Tuple[SIMPCase, SIMPResult]],
    out_path: Path,
) -> None:
    """Save a combined normalized compliance-history plot across all cases."""
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=140)
    for name, (case, res) in results.items():
        c = np.asarray(res.compliance_history, dtype=np.float64)
        c_norm = c / c[0]
        iters = np.arange(1, len(c) + 1)
        ax.plot(
            iters,
            c_norm,
            marker="o",
            markersize=3,
            linewidth=1.8,
            label=f"{case.title} ({c[-1] / c[0]:.2f}x c0)",
        )

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Normalized Compliance (c / c0)")
    ax.set_title("3D SIMP Validation: Normalized Compliance History")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3D SIMP validation cases.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "docs" / "simp_figures",
        help="Directory for output PNG figures.",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=50,
        help="Maximum SIMP iterations per case.",
    )
    parser.add_argument(
        "--resolution",
        choices=("coarse", "fine"),
        default="coarse",
        help="Grid preset: coarse (24x8x8 / 16x16x12) or fine (36x12x12 / 24x24x18).",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=0.01,
        help="Convergence tolerance on max design-variable change.",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cases = get_cases_for_resolution(args.resolution)
    suffix = "" if args.resolution == "coarse" else f"_{args.resolution}"
    results: Dict[str, Tuple[SIMPCase, SIMPResult]] = {}

    rows: List[str] = []
    for name, case in cases.items():
        print(f"Running {name} ({case.shape}, volfrac={case.volfrac}, rmin={case.rmin})...", flush=True)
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
            void_mask=case.void_mask,
            max_iter=args.max_iter,
            tol=args.tol,
        )
        results[name] = (case, res)

        out_png = args.out_dir / f"{name}{suffix}.png"
        save_case_figure(case, res, out_png)

        grid_str = f"{case.shape[0]}x{case.shape[1]}x{case.shape[2]}"
        c0 = res.compliance_history[0]
        cf = res.compliance_history[-1]
        vf = res.volume_history[-1]
        print(
            f"  done: iters={res.iterations}, converged={res.converged}, "
            f"vol={vf:.4f}, c0={c0:.4g} -> cf={cf:.4g}, runtime={res.runtime_s:.2f}s"
        )
        rows.append(
            f"| {case.title} | `{grid_str}` | {case.volfrac:.2f} ({vf:.4f}) | "
            f"{res.iterations} | {c0:.4g} | {cf:.4g} | {res.runtime_s:.2f} s |"
        )

    save_compliance_summary(results, args.out_dir / f"compliance_history{suffix}.png")

    print("\nMarkdown summary table:")
    print("| Case | Grid | Target (Final) VolFrac | Iterations | Initial Compliance | Final Compliance | Runtime |")
    print("| --- | --- | --- | ---: | ---: | ---: | ---: |")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
