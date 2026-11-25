# 3D Model & Cross-Section Verification Views

This document summarizes the visual verification views for the Open Frame Surgical Guide pipeline on `data/upper_mod.stl` (`voxel_size = 0.3 mm`, clearance gap `c = 0.12 mm`, shell wall thickness `t_wall = 3.0 mm`).

---

## 1. Sleeve Axial Support (`fix/sleeve-axial-support`)

Each implant sleeve is supported against axial (occlusal-direction) drilling pressure via `SleeveAxialSupport.py`, selectable through `--support-mode`:

- **`support_mode="none"`** (Before): Baseline guide with legacy asymmetric 2-buccal + 1-lingual tripod struts only; reproduces the previous output bit-for-bit.
- **`support_mode="ribs"`** (Option A): Symmetric 1-buccal + 1-lingual backbone struts paired with mesial/distal vertical ribs (`2.0 mm` thick × `5.0 mm` deep, spanning the `5.0 mm` sleeve height) running from the sleeve's lower outer wall sideways to occlusal rest pads on the neighboring teeth.
- **`support_mode="struts"`** (Option B): Symmetric 1-buccal + 1-lingual backbone struts paired with mesial/distal inclined arch struts (`strut_angle_deg = 40°`, configurable 30–45°) running from the sleeve's lower outer wall over the proximal marginal ridges to occlusal rest pads on the neighboring teeth.

All supports are unioned to the guide SDF using a polynomial smooth min (`blend_radius = 0.5 mm`), clipped to the blocked-out scan with `gap = 0.12 mm` (zero scan intrusion), and kept clear of the `2.0 mm` drill-path cylinder below each sleeve opening.

### Verification Summary (`CheckSleeveSupport.py`)

| Support Mode | Site | Min Support Thickness | Drill-Path Clearance (target ≥ 2.0 mm) | Max Scan Intrusion (target 0) | Connected Rest Pads | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ribs` | Site 1 | `1.867 mm` | `10.000 mm` | `0.0000 mm` | `[10, 13]` (2/2) | PASS |
| `ribs` | Site 2 | `2.000 mm` | `10.000 mm` | `0.0000 mm` | `[15, 13]` (2/2) | PASS |
| `struts` (40°) | Site 1 | `1.078 mm` | `10.000 mm` | `0.0000 mm` | `[10, 13]` (2/2) | PASS |
| `struts` (40°) | Site 2 | `2.283 mm` | `10.000 mm` | `0.0000 mm` | `[15, 13]` (2/2) | PASS |

### Cross-Occlusal Loops — Legacy 3-Point Spline vs. Scheme A Planar Orthogonal Loops

![Planar Occlusal Loops Comparison](sleeve_support/planar_occlusal_loops_comparison.png)

### Occlusal 3D View (Before vs. Ribs vs. Struts)

![Occlusal View Comparison](sleeve_support/occlusal_view_comparison.png)

### Buccal 3D Side View (Before vs. Ribs vs. Struts)

![3D Buccal Side Comparison](sleeve_support/sleeve_3d_side_comparison.png)

### Side Cross-Section Through Sleeve Site 1 (Mesial-Distal Plane)

![Sleeve Site 1 Side Comparison](sleeve_support/sleeve_01_side_comparison.png)

### Side Cross-Section Through Sleeve Site 2 (Mesial-Distal Plane)

![Sleeve Site 2 Side Comparison](sleeve_support/sleeve_02_side_comparison.png)

---

## 2. Arch Cross-Section Shell Band (`fix/guide-cross-section`)

Cross-section verification views from `CheckGuideCrossSection.py` (uniform shell band `c = 0.12 mm`, `t_wall = 3.0 mm` with `smax` D-profile intersection):

- ![Buccal Posterior Cross-Section](cross_sections/section_01_buccal_posterior.png)
- ![Buccal Anterior Cross-Section](cross_sections/section_02_buccal_anterior.png)
- ![Lingual Anterior Cross-Section](cross_sections/section_03_lingual_anterior.png)
- ![Lingual Posterior Cross-Section](cross_sections/section_04_lingual_posterior.png)
