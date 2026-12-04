# AI Developer Intern Assignment — Technical Submission Report

**Project**: CAD-to-Real Part Presence Verification & Metrology Architecture  
**Codebase**: `cad_part_verification/` ([README.md](README.md), [architecture_ps2.md](docs/architecture_ps2.md))

---

## Executive Summary

This submission delivers:

1. **Problem Statement 1 (Working Python/OpenCV Solution)**: An automated, cross-domain computer-vision pipeline that registers real physical part photographs against digital CAD renders, filters CAD stencil mask artifacts, classifies every listed JSON part as `PRESENT`, `ABSENT`, or `NOT_VISIBLE_IN_CAD_VIEW`, and renders side-by-side green (`PRESENT`) and red (`ABSENT`) visual highlights onto the original photographs. Across all **5 real test images** in `TestCase1` and `TestCase2` (**64 visible part instances**), the pipeline achieves **100% expected classification accuracy** and passes all **4 automated unit/integration tests** (including a synthetically shifted `+180, -110` px and `0.90x` scaled test).
2. **Problem Statement 2 (High-Level Metrology Architecture)**: A 6-stage, datum-anchored 3D/rectified metrology architecture capable of verifying whether present parts are at the **correct physical location** and have the **correct dimensions** relative to the CAD model, complete with metric scale-recovery tiers, sub-pixel geometric primitive fitting, tolerance gating, and uncertainty propagation.

---

## Problem Statement 1: Part Presence & Absence Detection

### 1. Dataset Observations & Engineering Challenges

Inspecting the provided `AI_sample_CAD` dataset (`TestCase1` and `TestCase2`) uncovered four subtle challenges that break naive pixel-comparison or raw-mask approaches:

| Challenge | Observation in Provided Data | How Our Pipeline Handles It |
| :--- | :--- | :--- |
| **Mask Anti-Aliasing Artifacts** | `Mask_00_00.bmp` encodes `StencilValue` in the Red channel, but anti-aliased boundary pixels produce intermediate IDs (`15` in `TestCase1`, `14` in `TestCase2`) that appear as 1–2 px slivers. | `extract_visible_parts` applies `3x3` morphological erosion per connected component (`>= 50` eroded px and `>= 300` area), cleanly separating true parts from border slivers and `0`-px occluded parts. |
| **CAD–Real Appearance Gap & Pose Offset** | CAD renders (`FG_00.png`) have synthetic blue/magenta/yellow shading on black, whereas real photos (`BG_00*.png`) show gray painted steel against patterned fabric or room clutter, with slight camera pose/scale mismatch. | Registration operates purely on **Sobel gradient magnitude** masked around the dilated CAD object (`roi_mask`) using coarse-to-fine FFT edge matching + **ECC Homography** (`cv2.findTransformECC`). |
| **Diverse Defect Types** | Missing parts appear as flat painted patches (`BG_00_TestImage`), empty circular recessed holes (`TestCase2/BG_00`), scribbled-out bolt heads inside intact washers (`BG_00_TestImage3`), and missing silhouette protrusions (`#27` in `TestCase1`). | Multi-cue verification combines boundary Chamfer recall, smoothed normal orientation cosine, distance-transform core gradient/variance, luminance entropy, and exterior LAB background contrast. |
| **Present but Displaced Hardware** | In `BG_00_TestImage2.png`, the top-right bolt & washer (`#10`, `#24`) are rotated and slightly shifted, yet physically present. | Bounded local boundary refinement (`max_shift` proportional to part size) re-aligns local hardware without letting empty holes drift onto neighboring edges. |

---

### 2. Implemented Pipeline Architecture

1. **Ingestion & Mask Hygiene (`src/io_utils.py`)**: Auto-discovers both Drive naming (`FG_00`, `BG_00*`, `Mask_00_00.bmp`, `0000.json`) and prompt naming (`*_CAD`, `*_Real`, `*_Mask`, `*_PartNamesToPixelMap.json`). Separates visible CAD parts, `0`-px occluded parts (`NOT_VISIBLE_IN_CAD_VIEW`), and AA slivers.
2. **Cross-Domain Alignment (`src/registration.py`)**: Checks identity gradient correlation (`id_cc`); if `< 0.30`, executes multi-scale masked FFT normalized cross-correlation over `(0.75x..1.18x)` scales, then refines via masked gradient ECC Homography (with Affine and determinant safety fallbacks).
3. **Regime-Aware Part Verification (`src/detector.py`)**:
   * **`LARGE_STRUCTURAL`** (`box`, `Box`, `Side cover-1`): Validated via boundary recall (`>= 0.45`), normal cosine (`>= 0.35`), and structural entropy (`>= 2.5`)—smooth painted interiors are expected.
   * **`INTERIOR_MOUNTED`** (washers, hex bolts, nuts, threaded studs): Validated via boundary recall (`>= 0.48`, catches painted-out regions & empty holes), smoothed boundary normal cosine (`>= 0.32`), interior gradient/std (`cgm >= 4.0`, `std >= 6.0`), and luminance entropy (`>= 3.0`, catches quantized flat-brush scribbles).
   * **`EXTERIOR_PROTRUDING`** (silhouette edge bolts): Validated via outer-arc edge recall (`>= 0.50`), normal cosine (`>= 0.35`), interior std (`>= 10.0`), and LAB color separation against adjacent exterior background (`>= 12.0`).
4. **Native-Resolution Visual Reporting (`src/visualizer.py`)**: Projects aligned CAD masks and local offsets onto the unwarped real photo, exporting `present_parts.png` (green), `absent_parts.png` (red), `inspection_summary.png` (combined view + status table), and `report.json`.

---

### 3. Experimental Results Across All Provided Cases

| Test Case / Image | Alignment (`id_cc -> ecc_cc`) | Present / Visible | Occluded in CAD | Detected Absent Parts (`StencilValue` & Name) |
| :--- | :---: | :---: | :---: | :--- |
| **`TestCase1/BG_00.png`** | `0.504 -> 0.652` | **13 / 14** | 3 | `#27 hex nut style 1 gradeab_iso-7_BRep_1.003` *(upper-left silhouette protrusion absent in photo)* |
| **`TestCase1/BG_00_TestImage.png`** | `0.493 -> 0.631` | **11 / 14** | 3 | `#10 large_washer_1`, `#24 hex nut style 1 gradeab_iso-7_BRep_1.021`, `#27 hex nut ...1.003` |
| **`TestCase1/BG_00_TestImage2.png`** | `0.498 -> 0.635` | **13 / 14** | 3 | `#27 hex nut ...1.003` *(`#10` & `#24` correctly verified `PRESENT` despite rotation/offset)* |
| **`TestCase1/BG_00_TestImage3.png`** | `0.506 -> 0.649` | **12 / 14** | 3 | `#25 hex nut style 1 gradeab_iso-7_BRep_1.017` *(scribbled head)*, `#27 hex nut ...1.003` *(`#07 large_washer_4` stays `PRESENT`)* |
| **`TestCase2/BG_00.png`** | `0.564 -> 0.771` | **6 / 8** | 10 | `#30 Bolts_M8_2`, `#31 Bolts_M8_1` *(empty circular top holes on side cover)* |

* **Automated Test Suite (`tests/test_pipeline.py`)**: `python -m unittest discover -s tests -v` — **4/4 tests passed (`OK` in 117.642s)**, including `test_coarse_to_fine_shifted_and_scaled_real` (`+180, -110` px translation + `0.90x` scale).

---

## Problem Statement 2: High-Level Architecture for Location & Dimension Verification

Verifying **exact location** and **physical dimensions** requires moving beyond 2D pixel presence because:
1. **Monocular Depth–Scale Ambiguity**: Apparent pixel size obeys $w_{\text{px}} \approx f_x W_{\text{mm}} / Z$, conflating undersized parts with increased camera distance.
2. **Perspective Foreshortening & Parallax**: Camera tilt skews rectangles and circles, while protruding parts shift relative to the background plane.
3. **Datum Coupling Bias**: Fitting alignment over sub-parts hides misplaced sub-parts; alignment must anchor **exclusively on the rigid primary datum** (`Box`).
4. **Shadow Inflation**: Drop shadows around metallic fasteners corrupt raw intensity contours unless localized via sub-pixel gradient zero-crossings or depth discontinuities.

![Problem Statement 2 Architecture](docs/ps2_architecture_diagram.png)

### Sensing Tiers for Metric Grounding
* **Tier 1 (Monocular RGB + Known CAD Datum Scale)**: Uses camera intrinsics $K$ + known CAD datum dimensions via 6-DoF PnP (or per-face planar homography rectification) to compute local $\text{mm/px}$ scale (~1–3% dimension accuracy).
* **Tier 2 (Calibrated RGB-D / Structured Light — Recommended for Production QC)**: Captures metric 3D point clouds aligned via RANSAC + Point-to-Plane ICP (~0.2–1.0 mm 3D accuracy, detects unseated bolts along $\Delta z$).
* **Tier 3 (Multi-View Rig / Turntable)**: Fuses 4–8 calibrated cameras in shared 3D CAD space to eliminate single-view occlusion.

### Six-Stage Inspection Pipeline
1. **Datum-Anchored 6-DoF Pose Estimation**: Extract cross-domain features (SuperPoint/ALIKED + LightGlue or FoundationPose/MegaPose) strictly inside the rigid datum mask; solve $(R, t) \in SE(3)$ via EPnP-RANSAC + Chamfer/ICP refinement.
2. **Surface Rectification & CAD Projection**: Warp each supporting CAD plane $\Pi_k$ into canonical orthographic coordinates and compute local $\text{mm/px}$ scale $s_k = W_{\text{datum,mm}} / W_{\text{datum,px}}$ plus Z-buffer occlusion masks.
3. **Sub-Part Localization & Sub-Pixel Fitting**: Prompt SAM2 / Mask2Former inside an expanded ROI around each projected nominal part, refine edges to sub-pixel Laplacian zero-crossings (eliminating shadows), and fit geometric primitives (circle/ellipse for washers, 6-line hex polygon for bolts, oriented bounding box for plates).
4. **Location Metrology**: Compute metric centroid offset $\Delta \mathbf{p}_i = \mathbf{p}_{i,\text{real}} - \mathbf{p}_{i,\text{cad}}$ (mm), angular skew $\Delta\theta_i$, and unshifted vs. locally centered mask $\text{IoU}$.
5. **Dimension Metrology**: Compare rectified diameter, OBB width/height, area ratio $A_{\text{real}} / A_{\text{cad}}$, aligned $\text{IoU}$, and 95th-percentile symmetric Hausdorff boundary distance $d_{H95}$ against CAD tolerances.
6. **Tolerance Gate & Uncertainty Calibration**: Propagate pose residual and sub-pixel edge uncertainty ($\sigma_{\text{meas}}$) to classify each part into `PASS`, `MISPLACED`, `WRONG_DIMENSION`, `MISPLACED & WRONG_DIMENSION`, `ABSENT`, `OCCLUDED_IN_VIEW`, or `REVIEW_REQUIRED` (when within $2\sigma_{\text{meas}}$ of tolerance limits).
