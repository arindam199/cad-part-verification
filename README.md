# CAD-to-Real Part Presence Verification & Metrology Architecture

This project addresses both problem statements of the AI Developer Intern assignment:

1. **Problem Statement 1 (Working Code)**: Given a CAD render (`FG_00.png` / `<>_CAD.png`), a CAD stencil mask (`Mask_00_00.bmp` / `<>_Mask.png`), a part-name-to-pixel mapping JSON (`0000.json` / `<>_PartNamesToPixelMap.json`), and real photograph(s) (`BG_00*.png` / `<>_Real.jpeg`), determine which CAD parts are **present** vs. **absent** in the real image and visually highlight both sets side-by-side.
2. **Problem Statement 2 (High-Level Architecture)**: A metric 6-DoF pose, rectification, and sub-pixel metrology architecture documented in [docs/architecture_ps2.md](docs/architecture_ps2.md) to verify whether present parts are at the **correct location** and have the **correct dimensions** relative to the CAD specification.

---

## Project Structure

```text
cad_part_verification/
├── data/
│   ├── TestCase1/                  # Box front view: BG_00 + 3 modified test images
│   └── TestCase2/                  # Side cover view: BG_00 (missing 2 top bolts)
├── docs/
│   └── architecture_ps2.md         # Problem Statement 2 architecture & diagrams
├── outputs/                        # Generated Present / Absent / Summary visuals & report.json
├── src/
│   ├── io_utils.py                 # Generic data discovery, mask parsing & AA artifact filtering
│   ├── registration.py             # Coarse-to-fine FFT edge matching + Masked Gradient ECC alignment
│   ├── detector.py                 # Multi-cue part presence/absence classifier & confidence scoring
│   ├── visualizer.py               # Side-by-side Present, Absent & Dashboard image rendering
│   └── pipeline.py                 # End-to-end orchestration API
├── tests/
│   └── test_pipeline.py            # Automated unit & integration tests (including shifted/scaled test)
├── requirements.txt
└── run_verification.py             # CLI entry point
```

---

## How Problem Statement 1 Works

1. **Mask Hygiene & Anti-Aliasing Filtering (`src/io_utils.py`)**:
   * Reads single-channel or Red-channel stencil values from `Mask_00_00.bmp` / `<>_Mask.png`.
   * Separates parts listed in JSON into:
     * **Visible CAD parts** (connected components surviving `3x3` morphological erosion with substantial interior area),
     * **Occluded parts** (`0` pixels in this camera view, labeled `NOT_VISIBLE_IN_CAD_VIEW`), and
     * **Anti-aliasing edge artifacts** (1–2 px rasterization boundary slivers between adjacent stencil IDs that erode to `0` pixels).

2. **Cross-Domain CAD-to-Real Alignment (`src/registration.py`)**:
   * CAD renders and real photos differ sharply in color/material (blue/magenta/yellow CAD shading vs. painted gray steel). Alignment operates on **Sobel gradient magnitude** masked around the CAD silhouette (`roi_mask`) so background clutter (bedsheets, walls, furniture) does not distract the warp.
   * Runs an identity gradient-correlation fast path when already close, or **multi-scale masked FFT normalized cross-correlation** when shifted/scaled, followed by **ECC Homography refinement** (with Affine fallback and determinant guards).

3. **Local Refinement & Multi-Cue Presence Verification (`src/detector.py`)**:
   * Performs bounded local Chamfer edge-distance + smoothed boundary-normal alignment (`local_shift_px`) to handle residual 3D parallax or slightly displaced parts (e.g., `BG_00_TestImage2.png`).
   * Evaluates three physically distinct part regimes:
     * **Large Structural Parts** (`box`, `Box`, `Side cover-1`): verified via boundary recall, normal cosine orientation, and structural entropy.
     * **Interior Mounted Sub-Parts** (bolts, washers, nuts, threaded studs): combines boundary recall & normal alignment (catches painted-out surfaces and empty circular bolt holes), distance-transform interior gradient texture, and luminance entropy (catches digital flat-brush occlusions such as `BG_00_TestImage3.png`).
     * **Exterior Protruding Parts** (side bolts on object silhouette): additionally verifies LAB color separation against the immediate exterior background so background texture bleeding into an absent silhouette protrusion (e.g. `SV=27` in `TestCase1`) is not misclassified as hardware.

4. **Side-by-Side Visual Outputs (`src/visualizer.py`)**:
   Projects CAD part masks and local offsets onto the native unmodified real photograph and exports:
   * `present_parts.png`: CAD vs. Real highlighting **PRESENT** parts in green.
   * `absent_parts.png`: CAD vs. Real highlighting **ABSENT** parts in red with callout boxes.
   * `inspection_summary.png`: Full combined CAD vs. Real dashboard with a per-part status and confidence table.
   * `report.json`: Machine-readable JSON report with per-part metrics, shifts, status, and reasons.

---

## Setup & Usage

```powershell
# Activate virtual environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# Or install dependencies into a fresh venv:
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt

# Run on all datasets in data/
.\.venv\Scripts\python.exe run_verification.py

# Run on a specific CAD/Real/Mask/JSON tuple (prompt naming convention supported too)
.\.venv\Scripts\python.exe run_verification.py `
  --cad path/to/part_CAD.png `
  --real path/to/part_Real.jpeg `
  --mask path/to/part_Mask.png `
  --json path/to/part_PartNamesToPixelMap.json `
  --output-dir outputs/custom_run

# Run automated tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
