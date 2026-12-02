# Open Frame Surgical Guide

A Python pipeline that builds an open-frame dental surgical guide as a voxel signed-distance field. It reads a segmented arch, lays buccal and lingual rails plus occlusal loops, and fuses stepped implant sleeves with a smooth union. Marching cubes turns the field into one mesh.

This branch, `feature/topology-optimization`, is the line the commands below run on. Three further lines of work live on other branches and are not importable from this tree. Their status is summarized below.

## Pipeline

```mermaid
flowchart TD
  pts["Segmented points .pts"] --> teeth["Order teeth around the arch"]
  teeth --> rails["Buccal and lingual splines"]
  teeth --> loops["Occlusal loops and distal end loops"]
  json["Sleeve JSON"] --> sites["Implant sites"]
  rails --> tubes["Tube field, radius 0.75 mm"]
  loops --> struts["Loop struts"]
  sites --> arms["Two buccal arms and one lingual arm"]
  sites --> sleeves["Stepped sleeve solids"]
  tubes --> blend["Polynomial smooth union"]
  struts --> blend
  arms --> blend
  sleeves --> blend
  blend --> bore["Subtract the stepped bore and stopper"]
  bore --> mesh["Marching cubes"]
  mesh --> view["Interactive window"]
  scan["Watertight scan STL"] --> view
  scan --> block["Undercut block-out, separate tool"]
  block --> cache["Block-out .npz"]
```

What each stage does on this branch:

1. The point file is `x y z label`. A label of `-1` is tissue, and every other label is one crown. Teeth are ordered around the arch. For each crown the code picks a buccal point, a lingual point, and an occlusal point, then projects short splines back onto the crown.
2. The buccal and lingual points become long splines. Occlusal loops and the two distal end loops become struts. Around each sleeve the buccal side gets two arms spread along the rail, and the lingual side gets one arm.
3. Rails and struts are tubes of radius 0.75 mm. Struts blend into the rails with a C1 polynomial smooth minimum (`k = 0.6`). Each sleeve is a cylinder with a stepped bore: the stopper is a smaller diameter at the apical end. Sleeves blend in with `k = 0.8`, and the bore is subtracted so the stopper ledge survives.
4. The field is a narrow band, 4.5 mm past the rails and sleeve centers, stored as `float32`. On `data/upper_mod.pts` that grid is 225 × 171 × 58 (about 2.2 million voxels). A headless call of the same function in this workspace finished in a few seconds.
5. The scan mesh is drawn in the window as a translucent backdrop. This command does not subtract the scan from the guide, and it does not write an STL.

The block-out tool is a side path. It fills undercuts along a seating direction and writes a `.npz`. The guide command on this branch does not read that file.

## Install and run

Python 3.12 or newer. Direct dependencies are pinned in `requirements.txt`: `numpy`, `scipy`, `pyvista`, `scikit-image`, and `vtk`.

```bash
python -m pip install -r requirements.txt
```

`OpenFrameGuide_CompleteEngine.py` imports NumPy, SciPy, and PyVista. PyVista needs VTK. `ArchSDFBooleanCore.py` also imports scikit-image. `MacroBackbone_TissueOffset.py` imports VTK directly.

Generate the guide from the repository root. The three flags default to these paths, and all three files must exist. A missing sleeve JSON stops the program.

```bash
python OpenFrameGuide_CompleteEngine.py --pts data/upper_mod.pts --json data/upper_mod_sleeve_params.json --stl data/upper_mod.stl
```

That command opens an interactive 3D window and writes nothing. The same three files are the inputs for the guide figures in this README.

Fill undercuts along the seating direction:

```bash
python ScanUndercutBlockout.py --stl data/upper_mod.stl --insertion auto --pts data/upper_mod.pts --out-npz upper_mod_blockout.npz
python ScanUndercutBlockout.py --stl data/upper_mod.stl --insertion 0 0 1 --out-npz upper_mod_blockout.npz
```

`--insertion auto` estimates the direction from the segmented cloud:

1. PCA on the crown points supplies a first occlusal-plane normal.
2. Each tooth's two ends along that axis are compared. The flatter end is treated as the cusp side.
3. The seating direction points away from the cusps, from the occlusal side onto the teeth. If the two ends are almost equally flat and the `label == -1` points sit more than 1 mm off the crowns, those points pick the tissue side. If neither cue is clear, the file name decides: an upper arch has its occlusal side toward smaller z, a lower arch (`lower` or `mandible`) toward larger z.
4. The occlusal-most 0.8 mm of each tooth is refit, and the estimate is repeated once.

The vector form does not have to lie on an axis.

`--method heightfield` is the default. It casts parallel rays along the seating direction at `--ray-spacing` (0.1 mm). Each column keeps the first hit on the approach side, and everything downstream of that hit is solid. `--conservative-radius` defaults to 1.5 ray spacings and takes the more occlusal height in that neighborhood, so a steep wall that falls between two rays is still filled. Set it to 0 to disable. `--draft-angle` (default 0) tilts that neighborhood toward the entrance. Inside a band of `--band` (0.5 mm) the distance is the smaller of the exact scan distance and the height-field distance. `--smooth-fill` (default 0) smooths only the filled region. Contact vertices are projected back onto the scan.

`--method legacy` is the older occupied-voxel distance, with `--voxel-size` defaulting to 0.3 mm. It refuses grids above 12 million voxels.

`--blockout-gap` (default 0) offsets the filled surface outward. `--show` opens a window. `--views` writes comparison PNGs for the legacy method only. A missing STL, or `--insertion auto` without a point file, exits with code 1 and names the missing path.

If `--out-npz` is omitted, the default name is `<scan-stem>_blockout.npz` in the working directory. `--out-stl` is optional. On a full arch that mesh is large, and it should stay out of git.

Height-field `.npz` keys include `values` (a 2D height map, `float32`, `nan` where a ray misses), `values_kind` (`height`), `origin`, `spacing`, `axes`, `insertion`, and `blockout_gap`. World position of map index `(i, j)` follows `origin` and `axes`; the third column of `axes` is the seating direction. The legacy `.npz` stores a 3D distance instead, negative inside the filled solid, and omits `values_kind`.

Tests use pytest, which is not required to run the guide. See the Development note in `requirements.txt`.

```bash
python -m pip install pytest
pytest
```

Optional: `python -m pip install trimesh embreex` speeds the height-field ray cast. Without those packages the same path uses a locator in batches.

Many of the older stage scripts still default to absolute paths from another machine. Pass `--pts`, `--json`, and `--stl` explicitly if you run them. The two commands above already use paths inside this repository.

## Module map

| Module | Role |
| --- | --- |
| `OpenFrameGuide_CompleteEngine.py` | Guide generator used by the command above: skeleton, asymmetric arms, smooth union, stepped sleeves, marching cubes, interactive preview. |
| `OpenFrameGuide_CompleteEngine_AR.py` | Same generator with a black background for a headset-style preview. |
| `ScanUndercutBlockout.py` | Block-out command: seating direction, legacy voxel fill, and the height-field path. |
| `ScanBlockoutHeightfield.py` | Ray height field, conservative neighborhood, and the 2D `.npz` writer. |
| `ArchSDFBooleanCore.py` | Earlier full-arch boolean. Writes `ClinicalSurgicalGuide_Output.stl`. |
| `MacroBackbone_VerifyAnatomy.py`, `MacroBackbone_VerifyPaths.py` | Stage checks for tooth order and the rail splines. |
| `MacroBackbone_SolidSweeping.py`, `MacroBackboneSolidSweeper_WithSleeves.py` | Tube sweeps, then sweeps plus sleeve struts. |
| `MacroBackbone_SDFBoolean.py`, `MacroBackbone_SDFBooleanEngine.py` | SDF union experiments that led to the integrated engine. |
| `MacroBackbone_SleeveIntegrated.py` | Sleeve centers on the rails. Can export `data/arch_backbone_splines.npz`. |
| `MacroBackbone_TissueOffset.py` | Offsets a guide against the watertight scan and writes `data/<arch>_surgical_guide.stl`. |
| `SleeveSDF_PrimitiveOrigo.py`, `SleeveSDF_DualCylinders.py`, `SleeveSDF_TripleCylindersStep.py`, `SleeveSDF_PlaneCut.py` | Small sleeve solids: one cylinder, two cylinders, the stepped bore, and a plane cut. |
| `PreviewSleeveSimulation.py`, `Integrate_Sleeve_SDF_and_MeshPreview.py` | Mesh sleeves and a mesh-versus-SDF preview. |
| `PickPointHelper.py` | Click a point on the scan surface. |
| `tests/test_scan_undercut_blockout.py` | Block-out tests: mushroom undercut, seating direction, CLI errors, height field. |
| `data/` | `upper_mod` and `lower_mod` scans (`.stl`), segmented clouds (`.pts`), sleeve JSON, and two hand-saved segmentation previews (`.png`). |

## Figures

The PNGs below were rendered headlessly from `data/upper_mod.stl`, `data/upper_mod.pts`, and `data/upper_mod_sleeve_params.json`. Each file is under 300 KB. The guide mesh is the return value of `MacroBackboneSDFEngine.compute_backbone_sdf` at the engine's 0.3 mm voxel size. The sleeve close-up uses `build_sdf_sleeve_grid` at 0.18 mm so the bore is easier to see. The CLI itself only opens a window.

### Upper scan, occlusal view

![Upper arch scan from the occlusal side](docs/images/upper_scan_occlusal.png)

`data/upper_mod.stl`, viewed from the occlusal side (smaller z on an upper arch). This is the seating side. The checked-in `data/upper_mod.png` is a colored segmentation preview at about 1.4 MB, so it is not copied here.

### Open-frame guide on the scan

![Open-frame guide drawn over the translucent upper scan](docs/images/open_frame_on_scan.png)

Buccal and lingual rails, occlusal loops, and the two sleeves from `data/upper_mod_sleeve_params.json`. The scan is a backdrop. The guide was not boolean-cut against it, which is how this branch behaves.

### Guide mesh alone

![Open-frame guide mesh](docs/images/open_frame_guide.png)

The same mesh without the scan. The two cylinders are the sleeves. The short branches beside them are the buccal pair and the single lingual arm.

### Stepped sleeve

![Stepped implant sleeve with the drill bore visible from above](docs/images/stepped_sleeve.png)

Site 1 of the sleeve JSON: outer diameter 4.0 mm, bore 2.3 mm, height 5.0 mm. The stopper is an internal ledge, 2.0 mm diameter over the apical 2.0 mm. This outside view shows the bore entrance; the ledge is inside the solid.

### D-profile cross-section

**Result image: TODO, to be added**

Before-and-after sections through the buccal and lingual rails (posterior and anterior), from `CheckGuideCrossSection.py` on `fix/guide-cross-section`. Producing them needs the shell-band code, which is not on this branch.

### Sleeve axial support

**Result image: TODO, to be added**

Occlusal comparison of no extra support, vertical ribs, and inclined struts, from `CheckSleeveSupport.py` on `fix/sleeve-axial-support`.

### SIMP tripod benchmark

**Result image: TODO, to be added**

Density field for the tripod support case in `experiment/simp-validation` (`docs/simp-validation.md` on that branch). The optimizer is not imported by the guide generator.

## Where the other work stands

```mermaid
flowchart LR
  base["This branch: round-tube open frame"] --> shell["fix/guide-cross-section: D-profile shell"]
  shell --> axial["fix/sleeve-axial-support: ribs or inclined struts"]
  shell --> simp["experiment/simp-validation: Hex8 SIMP benchmarks"]
```

The sleeve branch and the SIMP branch both start from the D-profile work. Neither contains the other, and this branch contains none of the three.

### Problem 1: D-profile shell

Branch: `fix/guide-cross-section`.

A round 0.75 mm tube, once it is cut back by the tooth, collapses into a thin crescent. That branch builds an equal-thickness shell on the block-out field: inner surface at clearance `c = 0.12 mm`, outer surface at `c + t_wall` with `t_wall = 3.0 mm` (3.12 mm). A C1 polynomial smooth maximum (`smax`) intersects that shell with the skeleton band. The section is flat against the tooth and round on the outside.

Across an edentulous span, the rail is projected with a tangent-orthogonal frame and a bridge of radius `t_wall / 2`, so the lingual rail does not tear or bulge. The unit test for that projection requires steps shorter than 0.3 mm.

`tests/test_guide_cross_section.py` checks the shell boundaries, a conservative smooth maximum, a D-shaped section at least 2.5 mm thick through the middle, and a crescent-shaped control that stays under 1.0 mm, with no intrusion into the block-out. `CheckGuideCrossSection.py` reports the minimum buccal and lingual wall thickness (target at least 2.5 mm) and the deepest guide vertex inside the scan (target 0), and writes four section PNGs under `docs/cross_sections/`. It exits non-zero when a target is missed.

The guide command there accepts `--blockout-npz`, `--gap`, `--wall-thickness`, `--out-stl`, and `--no-show`. Those flags are not on this branch.

### Problem 2: sleeve axial support

Branch: `fix/sleeve-axial-support`.

`SleeveAxialSupport.py` adds mesial and distal structure under each sleeve so drilling load has a path down to the neighboring teeth. `--support-mode` selects it:

- `none` leaves the guide field unchanged, including the original two-buccal plus one-lingual arms.
- `ribs` uses one buccal arm and one lingual arm, plus vertical ribs (default 2.0 mm thick and 5.0 mm deep, across the 5 mm sleeve height) from the lower outer wall of the sleeve out to occlusal pads on the neighbor teeth.
- `struts` uses the same one-plus-one arms, plus inclined struts. `strut_angle_deg` is 30 to 45 degrees, default 40.

Supports are smooth-unioned with `blend_radius = 0.5 mm`, kept `gap = 0.12 mm` off the blocked-out scan, and kept out of a 2.0 mm cylinder on the drill axis below the sleeve opening. Occlusal loops on this branch are planar and orthogonal to the arch, replacing the older three-point splines.

The synthetic tests require a clear drill path of at least 2.0 mm, no scan intrusion, and both rest pads connected. The verification note on that branch records this check of `data/upper_mod.stl`:

| Mode | Site | Min support thickness | Drill clearance | Max scan intrusion | Rest pads | Status |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `ribs` | 1 | 1.668 mm | 10.000 mm | 0 | 10, 13 | PASS |
| `ribs` | 2 | 1.773 mm | 10.000 mm | 0 | 15, 13 | PASS |
| `struts` at 40° | 1 | 1.261 mm | 10.000 mm | 0 | 10, 13 | PASS |
| `struts` at 40° | 2 | 2.280 mm | 10.000 mm | 0 | 15, 13 | PASS |

Those four rows are the numbers written down on that branch. They were not re-run for this README.

### SIMP validation

Branch: `experiment/simp-validation`.

`simp/` is a standalone 3D topology-optimization check, meant to run before any of it is wired into the guide. `simp/fea_hex8.py` is an 8-node hexahedron on a regular grid, integrated with 2×2×2 Gauss points, linear isotropic elasticity. Small grids use a sparse direct solve; above about 12,000 free degrees of freedom the solver switches to preconditioned conjugate gradient. A solid cantilever test in `tests/test_simp_hex8.py` matches Euler-Bernoulli tip deflection within 10 percent.

`simp/simp.py` uses the usual SIMP law, `E = Emin + density^3 * (E0 - Emin)`, with `Emin = 1e-9 E0`, a cone density filter, and an optimality-criteria update (move limit 0.2). Frozen cells stay at density 1, void cells stay at 0.

`python scripts/run_simp_cases.py` runs four cases (`E0 = 1`, `nu = 0.3`, `h = 1`, filter radius 1.5, 50 iterations, downward load 1). The coarse-grid report on that branch:

| Case | Grid | Volume fraction | Iterations | Compliance, start to end | Runtime |
| --- | --- | ---: | ---: | --- | ---: |
| Cantilever | 24×8×8 | 0.30 | 50 | 545.6 → 61.55 | 9.0 s |
| Pyramid | 16×16×12 | 0.22 | 50 | 15.59 → 0.638 | 37.3 s |
| Tripod | 16×16×12 | 0.22 | 50 | 16.02 → 0.446 | 36.9 s |
| Four-leg | 16×16×12 | 0.25 | 50 | 46.8 → 0.752 | 48.7 s |

Final volume matches the target to well under 1 percent, and compliance falls by about 89 to 98 percent. A 1.5× fine grid switches to Jacobi-preconditioned CG and keeps the same topologies. An ultra grid (about 24,000 voxels) shows thinner members, including a branching capital under the four-leg plate; the cantilever case on that grid is the long one, about 381 s for 45 iterations. Figures and the full tables are in `docs/simp-validation.md` on that branch.

Nothing in `simp/` is called by `OpenFrameGuide_CompleteEngine.py`.

## Limitations

- The guide window does not write an STL, and it does not subtract the scan. The rails can pass through crowns.
- Rails are round 0.75 mm tubes. Cutting that tube back by the tooth is what produces the crescent section that problem 1 is aimed at. The shell-band fix is only on `fix/guide-cross-section`.
- Block-out output is not an input to the guide on this branch. The height-field zero level is exact only inside the surface band. The legacy field is a voxel distance, so the zero level is off by about one voxel. Both methods fill from the first hit all the way through the downstream padding, which leaves a skirt past the real tooth.
- The legacy block-out stops above 12 million voxels and asks for a coarser spacing.
- Drilling load, torque, a minimum strut thickness, and print overhangs are not constraints on the guide field.
- The SIMP cases are single-load, linear, and static. Density filtering leaves a gray band a voxel or two wide. Manufacturing limits and the dental scan are not masks in that solver.
- Earlier outputs are still tracked on this branch: `ClinicalSurgicalGuide_Output.stl` and its `_Upper01` / `_Lower02` copies, `surgical_guide_output.stl`, `full_arch_sdf_guide_thin.stl`, and `data/upper_mod_surgical_guide.stl` together with `data/lower_mod_surgical_guide.stl`. The scan inputs that must stay are `data/upper_mod.stl` and `data/lower_mod.stl`. `fix/guide-cross-section` additionally tracked a ~60 MB `upper_mod_blockout.stl`.

## Next steps

- Bring the D-profile shell onto this branch, with `--out-stl` and `--no-show`, and keep the generated `.stl` and `.npz` files out of git.
- Add the sleeve ribs and inclined struts, including the switch to one buccal arm and one lingual arm when axial support is on.
- Subtract the blocked-out scan from the guide by default, with the 0.12 mm clearance, and export a mesh without opening a window.
- Point the older stage scripts at `data/` so they run with the same relative paths as the engine.
- Use the SIMP benchmarks as a design step for the struts under a drilling load, with a thickness limit and a mask for the scan clearance.
- Replace the gray SIMP boundary with a projection step before a density field is turned into a printable surface.
