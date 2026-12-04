from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

from .detector import PartResult


GREEN = (60, 210, 80)       # BGR
RED = (50, 50, 240)         # BGR
AMBER = (0, 185, 255)       # BGR
WHITE = (245, 245, 245)
DARK_BG = (28, 30, 34)
MUTED = (170, 175, 185)


def _warp_part_mask_to_real(
    mask_cad: np.ndarray,
    shift_cad: Tuple[int, int],
    h_cad_to_real: np.ndarray,
    real_shape: Tuple[int, int],
) -> np.ndarray:
    """Shift a CAD-frame part mask by its local offset and warp into Real image coords."""
    dx, dy = shift_cad
    if dx != 0 or dy != 0:
        m_shift = np.float32([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]])
        shifted = cv2.warpAffine(
            mask_cad,
            m_shift,
            (mask_cad.shape[1], mask_cad.shape[0]),
            flags=cv2.INTER_NEAREST,
        )
    else:
        shifted = mask_cad

    # Note: H_full satisfies p_real = H_full @ p_cad, so warpPerspective without WARP_INVERSE_MAP
    # maps CAD-space images directly into Real-space images.
    h_r, w_r = real_shape
    warped = cv2.warpPerspective(
        shifted,
        h_cad_to_real,
        (w_r, h_r),
        flags=cv2.INTER_NEAREST,
    )
    return (warped > 0).astype(np.uint8)


def _overlay_parts(
    base_img: np.ndarray,
    part_masks_and_meta: List[Tuple[np.ndarray, PartResult, Tuple[int, int, int]]],
    alpha: float = 0.28,
    draw_bbox_for_absent: bool = True,
) -> np.ndarray:
    """Render translucent mask fills, crisp contours, and non-overlapping ID badges."""
    canvas = base_img.copy()
    fill_layer = base_img.copy()

    # Paint large parts slightly lighter so small foreground parts stand out clearly
    ordered = sorted(part_masks_and_meta, key=lambda x: int(x[0].sum()), reverse=True)
    for m, res, color in ordered:
        is_large = res.regime == "LARGE_STRUCTURAL"
        part_alpha = 0.10 if is_large else alpha
        pts = m > 0
        if not np.any(pts):
            continue
        blend = (
            fill_layer[pts].astype(np.float32) * (1.0 - part_alpha)
            + np.array(color, dtype=np.float32) * part_alpha
        )
        fill_layer[pts] = np.clip(blend, 0, 255).astype(np.uint8)

    canvas = fill_layer

    # Draw contours and bounding callouts
    scale_ref = max(canvas.shape[:2]) / 1600.0
    contour_th = max(2, int(round(2.5 * scale_ref)))
    font_scale = max(0.55, 0.72 * scale_ref)
    font_th = max(1, int(round(1.8 * scale_ref)))

    placed_boxes: List[Tuple[int, int, int, int]] = []

    def _find_non_overlapping_pos(cx: int, cy: int, tw: int, th: int) -> Tuple[int, int]:
        step_y = th + 14
        candidates = [
            (cx - tw // 2, cy - th // 2),
            (cx - tw // 2, cy - step_y),
            (cx - tw // 2, cy + step_y),
            (cx + 18, cy - th // 2),
            (cx - tw - 18, cy - th // 2),
            (cx - tw // 2, cy - 2 * step_y),
            (cx - tw // 2, cy + 2 * step_y),
            (cx + 18, cy - step_y),
            (cx - tw - 18, cy + step_y),
        ]
        h_img, w_img = canvas.shape[:2]
        pad_box = 6
        for bx, by in candidates:
            bx = max(8, min(w_img - tw - 8, bx))
            by = max(th + 10, min(h_img - 8, by))
            rect = (bx - pad_box, by - th - pad_box, bx + tw + pad_box, by + pad_box)
            overlap = any(
                not (rect[2] < r[0] or rect[0] > r[2] or rect[3] < r[1] or rect[1] > r[3])
                for r in placed_boxes
            )
            if not overlap:
                placed_boxes.append(rect)
                return bx, by
        bx = max(8, min(w_img - tw - 8, cx - tw // 2))
        by = max(th + 10, min(h_img - 8, cy - 2 * step_y))
        placed_boxes.append((bx - pad_box, by - th - pad_box, bx + tw + pad_box, by + pad_box))
        return bx, by

    # Draw small parts' contours after large parts so small borders stay sharp
    for m, res, color in ordered:
        if int(m.sum()) == 0:
            continue
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, color, contour_th)

        ys, xs = np.where(m > 0)
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        if draw_bbox_for_absent and res.status == "ABSENT":
            pad = max(8, int(round(10 * scale_ref)))
            cv2.rectangle(
                canvas,
                (max(0, x1 - pad), max(0, y1 - pad)),
                (min(canvas.shape[1] - 1, x2 + pad), min(canvas.shape[0] - 1, y2 + pad)),
                color,
                contour_th + 1,
            )

        # Badge label: "#<sv>" for present (clean, uncluttered), "[ABSENT] #<sv> <short>" for absent
        if res.status == "ABSENT":
            short_name = res.name if len(res.name) <= 22 else res.name[:19] + "..."
            label = f"ABSENT #{res.stencil_value}: {short_name}"
        else:
            label = f"#{res.stencil_value}"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_th)
        if res.regime == "LARGE_STRUCTURAL":
            anchor_x, anchor_y = x1 + 40, y1 + 40
        else:
            anchor_x, anchor_y = (x1 + x2) // 2, y1 - 8 if res.status == "ABSENT" else (y1 + y2) // 2

        lx, ly = _find_non_overlapping_pos(anchor_x, anchor_y, tw + 12, th + 10)
        cv2.rectangle(canvas, (lx - 4, ly - th - 4), (lx + tw + 6, ly + 4), (20, 20, 24), -1)
        cv2.rectangle(canvas, (lx - 4, ly - th - 4), (lx + tw + 6, ly + 4), color, 2)
        cv2.putText(
            canvas,
            label,
            (lx + 1, ly - 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            WHITE,
            font_th,
            cv2.LINE_AA,
        )

    return canvas


def _add_header(img: np.ndarray, title: str, accent: Tuple[int, int, int]) -> np.ndarray:
    h_bar = max(48, int(round(img.shape[0] * 0.032)))
    bar = np.full((h_bar, img.shape[1], 3), DARK_BG, dtype=np.uint8)
    cv2.line(bar, (0, h_bar - 3), (img.shape[1], h_bar - 3), accent, 3)
    f_sc = max(0.7, h_bar / 48.0 * 0.85)
    f_th = max(2, int(round(f_sc * 2.0)))
    cv2.putText(
        bar,
        title,
        (20, int(h_bar * 0.68)),
        cv2.FONT_HERSHEY_SIMPLEX,
        f_sc,
        WHITE,
        f_th,
        cv2.LINE_AA,
    )
    return np.vstack([bar, img])


def _resize_to_match_height(left: np.ndarray, right: np.ndarray, target_width: int = 1800) -> np.ndarray:
    h = min(left.shape[0], right.shape[0])
    l_r = cv2.resize(left, (int(round(left.shape[1] * h / left.shape[0])), h))
    r_r = cv2.resize(right, (int(round(right.shape[1] * h / right.shape[0])), h))
    combined = np.hstack([l_r, r_r])
    if combined.shape[1] > target_width:
        scale = target_width / combined.shape[1]
        combined = cv2.resize(
            combined,
            (target_width, int(round(combined.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return combined


def render_comparison_visuals(
    cad_img: np.ndarray,
    real_img: np.ndarray,
    part_results: List[PartResult],
    part_masks_by_sv: dict,
    h_cad_to_real: np.ndarray,
    out_present_path: str,
    out_absent_path: str,
    out_summary_path: str,
    title_prefix: str = "",
) -> None:
    """Render and save Present, Absent, and Full Summary visualizations."""
    real_hw = (real_img.shape[0], real_img.shape[1])

    present_cad_items = []
    present_real_items = []
    absent_cad_items = []
    absent_real_items = []

    for res in part_results:
        if res.status == "NOT_VISIBLE_IN_CAD_VIEW":
            continue
        m_cad = part_masks_by_sv[res.stencil_value]
        m_real = _warp_part_mask_to_real(m_cad, res.local_shift_px, h_cad_to_real, real_hw)
        if res.status == "PRESENT":
            present_cad_items.append((m_cad, res, GREEN))
            present_real_items.append((m_real, res, GREEN))
        else:
            absent_cad_items.append((m_cad, res, RED))
            absent_real_items.append((m_real, res, RED))

    # 1. Present Parts Highlight (CAD vs Real)
    cad_pres = _add_header(
        _overlay_parts(cad_img, present_cad_items, alpha=0.25),
        f"{title_prefix}CAD Reference - PRESENT Parts ({len(present_cad_items)})",
        GREEN,
    )
    real_pres = _add_header(
        _overlay_parts(real_img, present_real_items, alpha=0.25),
        f"{title_prefix}Real Image - PRESENT Parts ({len(present_real_items)})",
        GREEN,
    )
    cv2.imwrite(out_present_path, _resize_to_match_height(cad_pres, real_pres))

    # 2. Absent Parts Highlight (CAD vs Real)
    cad_abs = _add_header(
        _overlay_parts(cad_img, absent_cad_items, alpha=0.32),
        f"{title_prefix}CAD Reference - ABSENT Parts ({len(absent_cad_items)})",
        RED if absent_cad_items else GREEN,
    )
    real_abs_base = _overlay_parts(real_img, absent_real_items, alpha=0.35)
    if not absent_real_items:
        cv2.putText(
            real_abs_base,
            "ALL VISIBLE CAD PARTS PRESENT",
            (40, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.6,
            GREEN,
            3,
            cv2.LINE_AA,
        )
    real_abs = _add_header(
        real_abs_base,
        f"{title_prefix}Real Image - ABSENT Parts ({len(absent_real_items)})",
        RED if absent_real_items else GREEN,
    )
    cv2.imwrite(out_absent_path, _resize_to_match_height(cad_abs, real_abs))

    # 3. Full Inspection Dashboard (Present=Green, Absent=Red + Legend Table)
    all_cad_items = present_cad_items + absent_cad_items
    all_real_items = present_real_items + absent_real_items
    cad_all = _add_header(
        _overlay_parts(cad_img, all_cad_items, alpha=0.25),
        f"{title_prefix}CAD Model (Green=Present, Red=Absent)",
        AMBER,
    )
    real_all = _add_header(
        _overlay_parts(real_img, all_real_items, alpha=0.28),
        f"{title_prefix}Real Photo ({len(present_real_items)} Present / {len(absent_real_items)} Absent)",
        GREEN if not absent_real_items else RED,
    )
    top_panel = _resize_to_match_height(cad_all, real_all, target_width=1800)

    # Build clean 2-column summary table below
    visible_only = [r for r in part_results if r.status != "NOT_VISIBLE_IN_CAD_VIEW"]
    occluded_cnt = sum(1 for r in part_results if r.status == "NOT_VISIBLE_IN_CAD_VIEW")
    rows_per_col = max(1, (len(visible_only) + 1) // 2)
    row_h = 28
    pad_top = 48
    table_h = pad_top + rows_per_col * row_h + 24
    table = np.full((table_h, top_panel.shape[1], 3), DARK_BG, dtype=np.uint8)

    verdict_txt = (
        f"VERDICT: PASS - All {len(visible_only)} visible CAD parts detected"
        if not absent_real_items
        else f"VERDICT: INCOMPLETE - {len(absent_real_items)} of {len(visible_only)} visible CAD parts ABSENT"
    )
    verdict_col = GREEN if not absent_real_items else RED
    cv2.putText(table, verdict_txt, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, verdict_col, 2, cv2.LINE_AA)
    cv2.putText(
        table,
        f"(Occluded / 0px in CAD view: {occluded_cnt} parts)",
        (top_panel.shape[1] - 430, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        MUTED,
        1,
        cv2.LINE_AA,
    )

    col_w = top_panel.shape[1] // 2
    for idx, r in enumerate(visible_only):
        col = idx // rows_per_col
        row = idx % rows_per_col
        x0 = 20 + col * col_w
        y0 = pad_top + (row + 1) * row_h - 6
        c = GREEN if r.status == "PRESENT" else RED
        cv2.circle(table, (x0 + 6, y0 - 5), 6, c, -1)
        nm = r.name if len(r.name) <= 30 else r.name[:27] + "..."
        line = f"#{r.stencil_value:02d} {nm:<30s} | {r.status:<7s} | conf={r.confidence:.2f}"
        if r.status == "ABSENT" and r.reasons:
            reason_str = ", ".join(r.reasons)
            max_chars = 80
            if len(line) + 3 + len(reason_str) > max_chars:
                avail = max(10, max_chars - len(line) - 6)
                reason_str = reason_str[:avail] + "..."
            line += f" ({reason_str})"
        cv2.putText(table, line, (x0 + 20, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE if r.status == "PRESENT" else (140, 140, 255), 1, cv2.LINE_AA)

    cv2.imwrite(out_summary_path, np.vstack([top_panel, table]))
