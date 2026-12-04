from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import cv2
import numpy as np

from .io_utils import PartSpec, VisiblePart


@dataclass
class PartResult:
    stencil_value: int
    name: str
    node_id: int
    status: str  # "PRESENT" | "ABSENT" | "NOT_VISIBLE_IN_CAD_VIEW"
    confidence: float
    regime: str
    bbox_cad: Tuple[int, int, int, int]
    area_cad: int
    local_shift_px: Tuple[int, int]
    metrics: Dict[str, float] = field(default_factory=dict)
    reasons: List[str] = field(default_factory=list)


def _clip01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def _linear_ramp(val: float, low: float, high: float) -> float:
    if high <= low:
        return 1.0 if val >= high else 0.0
    return _clip01((val - low) / (high - low))


def verify_parts_presence(
    cad_img: np.ndarray,
    real_aligned_img: np.ndarray,
    cad_mask: np.ndarray,
    visible_parts: List[VisiblePart],
    occluded_parts: List[PartSpec],
) -> List[PartResult]:
    """Classify each CAD part as PRESENT, ABSENT, or NOT_VISIBLE_IN_CAD_VIEW."""
    h_img, w_img = cad_img.shape[:2]
    cad_obj = (cad_mask > 0).astype(np.uint8)
    total_obj_area = max(1, int(cad_obj.sum()))
    cad_bg_0 = cad_mask == 0

    bg_gray = cv2.cvtColor(real_aligned_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg_lab = cv2.cvtColor(real_aligned_img, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg_gx = cv2.Sobel(bg_gray, cv2.CV_32F, 1, 0, ksize=3)
    bg_gy = cv2.Sobel(bg_gray, cv2.CV_32F, 0, 1, ksize=3)
    bg_gm = np.hypot(bg_gx, bg_gy)

    bg_canny = cv2.Canny(real_aligned_img, 25, 80)
    bg_dist = cv2.distanceTransform(255 - bg_canny, cv2.DIST_L2, 3)

    results: List[PartResult] = []

    for part in visible_parts:
        x1, y1, x2, y2 = part.bbox
        w = x2 - x1 + 1
        h = y2 - y1 + 1
        area = part.area
        pm_crop = part.mask[y1 : y2 + 1, x1 : x2 + 1]

        is_large = (area > 100000) or (area > 0.05 * total_obj_area)

        # Boundary mask & exterior-silhouette fraction
        bndry = (
            cv2.dilate(pm_crop, np.ones((3, 3), np.uint8))
            - cv2.erode(pm_crop, np.ones((3, 3), np.uint8))
        ) > 0
        ext_dil = (
            cv2.dilate(cad_bg_0.astype(np.uint8), np.ones((7, 7), np.uint8))[
                y1 : y2 + 1, x1 : x2 + 1
            ]
            > 0
        )
        outer_bndry = bndry & ext_dil
        outer_frac = float(outer_bndry.sum() / max(1, int(bndry.sum())))
        is_exterior = (not is_large) and (outer_frac >= 0.25)

        # Tight local boundary refinement (bounded proportionally so small parts stay local)
        max_shift = 0 if is_large else min(12, max(5, int(0.18 * min(w, h))))
        by_pts, bx_pts = np.where(bndry)
        if len(by_pts) > 400:
            idx = np.linspace(0, len(by_pts) - 1, 400, dtype=int)
            by_pts, bx_pts = by_pts[idx], bx_pts[idx]

        # Use lightly smoothed binary mask for boundary normals so serrated/threaded edges
        # (e.g. threaded bolts) yield clean macro-envelope normals instead of +/-45 deg sawtooth flip.
        pm_smooth = cv2.GaussianBlur(pm_crop.astype(np.float32), (7, 7), 1.6)
        nx = cv2.Sobel(pm_smooth, cv2.CV_32F, 1, 0, ksize=3)[by_pts, bx_pts]
        ny = cv2.Sobel(pm_smooth, cv2.CV_32F, 0, 1, ksize=3)[by_pts, bx_pts]
        nn = np.hypot(nx, ny) + 1e-6
        nx /= nn
        ny /= nn

        best_score = -1e9
        best_dx, best_dy = 0, 0
        best_brec, best_bcos = 0.0, 0.0
        step = 2 if max_shift > 7 else 1

        for dy in range(-max_shift, max_shift + 1, step):
            for dx in range(-max_shift, max_shift + 1, step):
                yy = np.clip(y1 + by_pts + dy, 0, h_img - 1)
                xx = np.clip(x1 + bx_pts + dx, 0, w_img - 1)
                dists = bg_dist[yy, xx]
                rec = float((dists <= 5.0).mean())
                gx_v = bg_gx[yy, xx]
                gy_v = bg_gy[yy, xx]
                gm_v = bg_gm[yy, xx] + 1e-6
                cos_v = float(np.abs((gx_v * nx + gy_v * ny) / gm_v).mean())
                sc = rec + 0.35 * cos_v - 0.004 * float(np.hypot(dx, dy))
                if sc > best_score:
                    best_score = sc
                    best_dx, best_dy = dx, dy
                    best_brec, best_bcos = rec, cos_v

        outer_brec = best_brec
        if int(outer_bndry.sum()) > 20:
            oy, ox = np.where(outer_bndry)
            yy = np.clip(y1 + oy + best_dy, 0, h_img - 1)
            xx = np.clip(x1 + ox + best_dx, 0, w_img - 1)
            outer_brec = float((bg_dist[yy, xx] <= 5.0).mean())

        sy1 = int(np.clip(y1 + best_dy, 0, h_img - h))
        sx1 = int(np.clip(x1 + best_dx, 0, w_img - w))
        mb_gray = bg_gray[sy1 : sy1 + h, sx1 : sx1 + w]
        mb_lab = bg_lab[sy1 : sy1 + h, sx1 : sx1 + w]
        mb_gm = bg_gm[sy1 : sy1 + h, sx1 : sx1 + w]

        # Distance-transform interior core (preserves annular rings like washers)
        dist_in = cv2.distanceTransform(pm_crop, cv2.DIST_L2, 3)
        max_r = float(dist_in.max())
        core = dist_in >= max(2.0, 0.25 * max_r)
        if int(core.sum()) < 40:
            core = pm_crop > 0

        core_u8 = np.clip(mb_gray[core], 0, 255).astype(np.uint8)
        hist = np.bincount(core_u8, minlength=256).astype(np.float32)
        p_h = hist[hist > 0] / max(1.0, float(hist.sum()))
        entropy = float(-np.sum(p_h * np.log2(p_h)))
        core_std = float(mb_gray[core].std())
        core_gm = float(mb_gm[core].mean())

        ext_bg_dist = 999.0
        if is_exterior:
            px1, py1 = max(0, sx1 - 60), max(0, sy1 - 60)
            px2, py2 = min(w_img, sx1 + w + 60), min(h_img, sy1 + h + 60)
            local_ext = cad_bg_0[py1:py2, px1:px2]
            obj_dil = cv2.dilate(cad_obj[py1:py2, px1:px2], np.ones((25, 25), np.uint8)) > 0
            clean_ext = local_ext & (~obj_dil)
            if int(clean_ext.sum()) > 50:
                ext_med = np.median(bg_lab[py1:py2, px1:px2][clean_ext], axis=0)
                part_med = np.median(mb_lab[core], axis=0)
                ext_bg_dist = float(np.linalg.norm(part_med - ext_med))

        reasons: List[str] = []
        if is_large:
            regime = "LARGE_STRUCTURAL"
            ok_shape = best_brec >= 0.45 and best_bcos >= 0.35
            ok_ent = entropy >= 2.5
            present = ok_shape and ok_ent
            if not ok_shape:
                reasons.append(f"weak_boundary(rec={best_brec:.2f},cos={best_bcos:.2f})")
            if not ok_ent:
                reasons.append(f"low_entropy({entropy:.2f})")
            presence_score = (
                0.55 * _linear_ramp(best_brec, 0.30, 0.68)
                + 0.30 * _linear_ramp(best_bcos, 0.25, 0.52)
                + 0.15 * _linear_ramp(entropy, 2.0, 3.6)
            )
        elif is_exterior:
            regime = "EXTERIOR_PROTRUDING"
            ok_edge = outer_brec >= 0.50 and best_bcos >= 0.35
            ok_bg = ext_bg_dist >= 12.0
            ok_int = entropy >= 2.5 and core_std >= 10.0
            present = ok_edge and ok_bg and ok_int
            if not ok_edge:
                reasons.append(f"missing_silhouette_edge(rec={outer_brec:.2f},cos={best_bcos:.2f})")
            if not ok_bg:
                reasons.append(f"matches_background(Lab_dist={ext_bg_dist:.1f})")
            if not ok_int:
                reasons.append(f"flat_region(std={core_std:.1f},ent={entropy:.2f})")
            presence_score = (
                0.28 * _linear_ramp(outer_brec, 0.35, 0.78)
                + 0.22 * _linear_ramp(best_bcos, 0.25, 0.58)
                + 0.35 * _linear_ramp(ext_bg_dist, 6.0, 18.0)
                + 0.15 * _linear_ramp(core_std, 6.0, 18.0)
            )
            if not ok_bg:
                presence_score *= 0.35
        else:
            regime = "INTERIOR_MOUNTED"
            ok_shape = best_brec >= 0.48 and best_bcos >= 0.32
            ok_ent = entropy >= 3.0
            ok_int = core_gm >= 4.0 and core_std >= 6.0
            present = ok_shape and ok_ent and ok_int
            if not ok_shape:
                reasons.append(f"shape_mismatch(rec={best_brec:.2f},cos={best_bcos:.2f})")
            if not ok_ent:
                reasons.append(f"flat_or_quantized(ent={entropy:.2f})")
            if not ok_int:
                reasons.append(f"low_interior_texture(gm={core_gm:.1f},std={core_std:.1f})")
            presence_score = (
                0.40 * _linear_ramp(best_brec, 0.35, 0.72)
                + 0.20 * _linear_ramp(best_bcos, 0.25, 0.50)
                + 0.25 * _linear_ramp(entropy, 2.2, 4.2)
                + 0.15 * (0.5 * _linear_ramp(core_gm, 2.0, 10.0) + 0.5 * _linear_ramp(core_std, 4.0, 12.0))
            )
            if not present:
                # Cap presence score when a required gate fails (e.g., empty hole or scribbled interior)
                presence_score = min(presence_score, 0.42)

        conf = presence_score if present else (1.0 - presence_score)

        results.append(
            PartResult(
                stencil_value=part.stencil_value,
                name=part.name,
                node_id=part.node_id,
                status="PRESENT" if present else "ABSENT",
                confidence=round(float(conf), 4),
                regime=regime,
                bbox_cad=part.bbox,
                area_cad=area,
                local_shift_px=(int(best_dx), int(best_dy)),
                metrics={
                    "boundary_recall": round(best_brec, 4),
                    "outer_boundary_recall": round(outer_brec, 4),
                    "boundary_cos": round(best_bcos, 4),
                    "core_grad_mean": round(core_gm, 3),
                    "core_std": round(core_std, 3),
                    "entropy_bits": round(entropy, 3),
                    "ext_bg_lab_dist": round(ext_bg_dist, 2),
                },
                reasons=reasons,
            )
        )

    for spec in occluded_parts:
        results.append(
            PartResult(
                stencil_value=spec.stencil_value,
                name=spec.name,
                node_id=spec.node_id,
                status="NOT_VISIBLE_IN_CAD_VIEW",
                confidence=0.0,
                regime="OCCLUDED_IN_CAD",
                bbox_cad=(0, 0, 0, 0),
                area_cad=0,
                local_shift_px=(0, 0),
                metrics={},
                reasons=["occluded_or_zero_pixels_in_cad_mask"],
            )
        )

    results.sort(key=lambda r: r.stencil_value)
    return results
