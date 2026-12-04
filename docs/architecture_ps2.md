# Problem Statement 2: High-Level Architecture for Part Location & Dimension Verification

## 1. Problem Formulation & Why 2D Presence Logic Is Not Enough

Problem Statement 1 answers **existence**: *is part $P_i$ visible near its expected region?*
Problem Statement 2 asks **geometric metrology**: *is present part $P_i$ at the **correct location** and of the **correct dimensions** compared to the CAD reference?*

Transitioning from presence to metrology introduces four fundamental computer-vision challenges that simple 2D pixel comparison cannot solve reliably:

1. **Monocular Depth–Scale Ambiguity**: In a single 2D image, apparent pixel size is $w_{\text{px}} \approx f_x \cdot W_{\text{mm}} / Z$. A bolt appearing 10% smaller could be a wrong M8 part instead of M10, *or* simply 10% farther from the camera.
2. **Perspective Foreshortening & Tilt**: Off-axis camera angles turn circles into ellipses, skew rectangles into trapezoids, and shift elevated/protruding parts relative to the background plane (3D parallax).
3. **Datum Coupling Bias**: If global alignment fits *all* parts jointly, a misplaced bolt or wrong-sized plate pulls the alignment toward itself, masking its own error. Alignment must be anchored strictly on the **rigid primary datum** (e.g., `Box` or `Side cover`).
4. **Shadow vs. Physical Boundary Separation**: Real metallic fasteners cast soft drop shadows that inflate naive intensity segmentation masks and skew apparent dimensions unless boundaries are extracted via sub-pixel gradient/edge localization or 3D depth discontinuities.

---

## 2. System Architecture Overview

```mermaid
flowchart TD
    subgraph Offline["Offline CAD Preparation"]
        CAD3D["3D CAD Assembly (STEP / Mesh)"] --> Datum["Extract Datum Features & Part Specs<br/>(Nominal XYZ, Dimensions, Tolerances)"]
        CAD3D --> Render["Render Reference View / Depth / Stencil Mask"]
    end

    subgraph Runtime["Runtime Inspection Pipeline"]
        RealIn["Real Inspection Input<br/>(RGB / RGB-D / Multi-View)"] --> Stage1["1. Datum-Anchored 6-DoF Pose Estimation<br/>(Feature Match + PnP-RANSAC / FoundationPose + ICP)"]
        Datum --> Stage1
        Render --> Stage1

        Stage1 --> Stage2["2. CAD Projection & Surface Rectification<br/>(Project Nominal Contours, Compute mm/px Jacobian)"]
        Stage2 --> Stage3["3. Per-Part Fine Localization & Segmentation<br/>(Prompted SAM2 / Sub-Pixel Edge & Primitive Fitting)"]
        RealIn --> Stage3

        Stage3 --> Stage4["4. Location Metrology Engine<br/>(Centroid Offset Δp, Angular Skew Δθ, Unshifted IoU)"]
        Stage3 --> Stage5["5. Dimension Metrology Engine<br/>(Rectified OBB / Diameter Fit, Area Ratio, 95th-pct Hausdorff)"]

        Stage4 --> Gate["6. Tolerance Gate & Uncertainty Calibration<br/>(PASS / MISPLACED / WRONG_SIZE / ABSENT / REVIEW)"]
        Stage5 --> Gate
    end

    Gate --> Outputs["Visual Overlay (Error Vectors + Dimension Callouts)<br/>+ Structured Metrology JSON / MES Alert"]
```

---

## 3. Sensing & Scale Recovery Tiers

Depending on hardware constraints at the inspection station, the architecture supports three pluggable metric-grounding modes:

| Tier | Sensor Setup | How Physical Scale (mm/px) Is Recovered | Achievable Accuracy | Best Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1 (Monocular + CAD Scale)** | Single calibrated RGB camera | Known camera intrinsics $K$ + known physical dimensions of the primary rigid datum (`Box`) solved via **6-DoF PnP** (or planar homography $H_{\text{face}}$ per CAD plane) | ~1–3% relative dimension; ~1–3 mm planar offset | Existing 2D camera / smartphone QA (like the provided dataset) |
| **Tier 2 (RGB-D / Structured Light)** | Calibrated RGB-D sensor (e.g., RealSense / Photoneo) | Direct metric 3D point cloud $P_{\text{real}} \in \mathbb{R}^{N \times 3}$ aligned to CAD mesh via **FPFH + RANSAC + Point-to-Plane ICP** | ~0.2–1.0 mm in 3D $(X, Y, Z)$ | Fixed factory QC station, handles 3D height/depth & tilt |
| **Tier 3 (Multi-View Rig / Turntable)** | 4–8 calibrated cameras around assembly | Multi-view triangulation + CAD pose fusion; eliminates single-view occlusion | < 0.2 mm full 3D metrology | Complex 3D assemblies with obscured back/side fasteners |

---

## 4. Detailed Pipeline Stages

### Stage 1: Datum-Anchored 6-DoF Pose Estimation
* **Goal**: Align the CAD model to the real physical assembly **using only the invariant rigid datum body** (e.g., `Box` / main frame), never sub-parts whose placement is under test.
* **Monocular Path**:
  1. Coarse object localization via zero-shot detector or multi-scale edge template matching.
  2. Cross-domain keypoint/edge matching (e.g., **SuperPoint/ALIKED + LightGlue** on synthesized CAD renders, or **FoundationPose** / **MegaPose** render-and-compare) restricted to the datum mask.
  3. Solve camera pose $(R, t) \in SE(3)$ via **EPnP + RANSAC**, refined by **Levenberg-Marquardt** minimizing Chamfer distance between projected CAD datum edges and real image gradients.
* **RGB-D Path**: Align CAD point cloud to masked real depth cloud via global RANSAC + multi-scale Point-to-Plane ICP.

### Stage 2: Surface Rectification & Canonical Frame Mapping
* For each visible CAD part $P_i$:
  * Determine its **supporting CAD surface plane** $\Pi_k$ (e.g., front box face, side cover plane) and surface normal $\mathbf{n}_k$.
  * In monocular mode, compute the planar homography $H_{\Pi_k}$ mapping the tilted real surface face into an **orthographic top-down CAD plane** with known metric scale $s_k$ (mm/px) derived from the datum face dimensions:
    $$s_k = \frac{W_{\text{datum, mm}}}{W_{\text{datum, px}}}$$
  * **Why rectify first?** Measuring width/height/radius on a tilted raw camera image biases dimensions by $\cos\theta$; rectifying each planar face into orthographic CAD space removes perspective distortion before measurement.

### Stage 3: Per-Part Detection, Segmentation & Sub-Pixel Geometry Fitting
* **Bounded Search ROI**: Crop around the projected nominal part region $\hat{B}_i$ expanded by maximum expected displacement margin (e.g., $+50\%$ of part diameter or $\pm 25\text{ mm}$).
* **Part Localization & Segmentation**:
  * **Primary**: CAD-prompted **SAM2** (or lightweight fine-tuned **Mask2Former** / **YOLO-Seg**) seeded at the projected region, combined with **non-rigid/rigid local contour matching** so shifted or rotated parts (such as the rotated bolt in `BG_00_TestImage2.png`) are accurately re-localized.
  * **Shadow Rejection**: Refine segmentation edges onto **zero-crossings of image Laplacian / sub-pixel Sobel peaks** along outward normals, filtering soft shadow gradients from crisp metallic/painted edges.
  * **Geometric Primitive Fitting**:
    * Circular parts (washers, holes, cylindrical studs) $\rightarrow$ RANSAC ellipse/circle fit $(c_x, c_y, r_{\text{major}}, r_{\text{minor}})$.
    * Hexagonal bolts/nuts $\rightarrow$ 6-line RANSAC polygon fit or minimum bounding hexagon / circumscribed diameter.
    * Plates/brackets $\rightarrow$ Minimum-area Oriented Bounding Box (OBB) $(c_x, c_y, w, h, \theta)$.

### Stage 4: Location Verification (Positional Metrology)
For each localized real part instance mapped back into rectified CAD / 3D metric coordinates:
1. **Centroid Displacement Vector**:
   $$\Delta \mathbf{p}_i = \mathbf{p}_{i,\text{real}} - \mathbf{p}_{i,\text{cad}} \quad (\text{mm}), \qquad e_{\text{pos}, i} = \|\Delta \mathbf{p}_i\|_2$$
   *(Decomposed into in-plane $( \Delta x, \Delta y )$ and, if RGB-D is available, out-of-plane seating gap $\Delta z$ to catch unseated/loose bolts!)*
2. **Angular Misalignment** (for non-circular parts like plates, brackets, slotted covers):
   $$\Delta \theta_i = \text{wrap}_{[-\pi, \pi]}(\theta_{i,\text{real}} - \theta_{i,\text{cad}})$$
3. **Unshifted Contour Alignment**: Compute $\text{IoU}_{\text{nominal}}$ between the real part mask and the **unshifted** projected CAD mask. High $\text{IoU}_{\text{shifted}}$ combined with low $\text{IoU}_{\text{nominal}}$ unambiguously distinguishes *"part present, wrong location"* (like `BG_00_TestImage2`) from *"part absent"*.

### Stage 5: Dimension Verification (Dimensional Metrology)
Compare the rectified/3D physical measurements of part $P_i$ against nominal CAD specifications:
1. **Principal Dimensions** (diameter $D$, width $W$, length $L$):
   $$\Delta D_i = D_{i,\text{real}} - D_{i,\text{cad}}, \qquad \epsilon_{\text{dim}, i} = \frac{|D_{i,\text{real}} - D_{i,\text{cad}}|}{D_{i,\text{cad}}}$$
   *Example*: An M8 hex bolt head ($13\text{ mm}$ across flats) mistakenly installed in place of an M10 hex bolt ($17\text{ mm}$ across flats) produces $\epsilon_{\text{dim}} = -23.5\%$, flagging `OUT_OF_SPEC_DIMENSION` even when centered properly.
2. **Area & Aspect Ratio Ratios**:
   $$r_{\text{area}, i} = \frac{A_{i,\text{real}}}{A_{i,\text{cad}}}, \qquad \Delta \text{AR}_i = \left|\frac{W_{i,\text{real}}}{H_{i,\text{real}}} - \frac{W_{i,\text{cad}}}{H_{i,\text{cad}}}\right|$$
3. **Shape Fidelity (After Local Re-centering)**:
   * **Aligned Mask IoU** ($\text{IoU}_{\text{aligned}}$)
   * **Symmetric 95th-Percentile Hausdorff Distance** ($d_{H95}$ in mm) between real contour and locally aligned CAD contour — robust to isolated edge noise while sensitive to warped/wrong-sized profiles.

### Stage 6: Tolerance Engine, Uncertainty Propagation & Decision Logic

```mermaid
flowchart LR
    M["Measured:<br/>e_pos, Δdim, IoU_nom, IoU_aligned"] --> P{"Part Detected?"}
    P -- No --> ABS["ABSENT"]
    P -- Yes --> POS{"e_pos ≤ τ_pos<br/>AND Δθ ≤ τ_θ?"}
    POS -- No --> DIM1{"|Δdim| ≤ τ_dim?"}
    DIM1 -- Yes --> MIS["MISPLACED<br/>(Report Δx, Δy mm)"]
    DIM1 -- No --> BOTH["MISPLACED &<br/>WRONG_DIMENSION"]
    POS -- Yes --> DIM2{"|Δdim| ≤ τ_dim<br/>AND d_H95 ≤ τ_shape?"}
    DIM2 -- No --> WDIM["WRONG_DIMENSION<br/>(Report ΔW, ΔH, ΔD mm)"]
    DIM2 -- Yes --> UNC{"Margin > 2σ_meas?"}
    UNC -- Yes --> PASS["PASS"]
    UNC -- No --> REV["REVIEW_REQUIRED<br/>(Borderline Confidence)"]
```

* **Uncertainty Budget ($\sigma_{\text{meas}}$)**: Propagate datum registration residual ($\sigma_{\text{pose}}$), sub-pixel boundary discretization ($\approx 0.5 \cdot s_k$), and segmentation edge variance. Flagging measurements within $2\sigma_{\text{meas}}$ of a tolerance boundary prevents noisy false rejects on factory lines.
* **Nested / Occluding Assemblies**: Evaluate parent-child dependency trees (e.g., `large_washer` occluded underneath `hex nut` head). When a bolt sits centered on a washer, validate the washer via its **exposed outer annulus radius** rather than requiring its occluded center pixels.

---

## 5. Practical Production Considerations

1. **Calibration & Drift Monitoring**: Periodically validate camera intrinsics $K$ (or fixed-rig extrinsics) with a known calibration artifact; track datum `ecc_cc` / PnP reprojection RMSE per unit to catch camera bumps early.
2. **Multi-View Fusion for Full Coverage**: Single-view CAD renders cannot verify rear/hidden fasteners (e.g., `TestCase2` has 10 CAD parts completely occluded from the front). A 2–4 camera rig fuses per-view detections in shared 3D CAD space, requiring every BOM part to pass in at least one unoccluded view.
3. **Latency Budget (Target < 300–500 ms/unit on Edge GPU)**:
   * Datum pose estimation + rectification: ~80–120 ms (TensorRT SuperPoint/LightGlue or FoundationPose).
   * Batched ROI SAM2 / Mask2Former + sub-pixel contour fitting: ~100–200 ms.
   * Metrology & JSON/overlay export: ~20 ms.
4. **Actionable Visual Reporting**: Render displacement arrows ($\mathbf{p}_{\text{cad}} \rightarrow \mathbf{p}_{\text{real}}$ labeled in mm), dual contours (dashed cyan = nominal CAD, solid yellow/red = actual physical contour), and explicit dimension annotations (`Ø13.1 mm vs nominal 17.0 mm (-22.9%)`).
