from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


@dataclass
class AlignmentResult:
    h_cad_to_real: np.ndarray  # 3x3 float32 matrix: p_real = H @ p_cad
    real_aligned_to_cad: np.ndarray
    ecc_cc: float
    identity_cc: float
    method: str


def _grad_magnitude(gray: np.ndarray, blur_k: int = 5) -> np.ndarray:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    if blur_k > 1:
        mag = cv2.GaussianBlur(mag, (blur_k, blur_k), 1.5)
    return mag


def _masked_edge_ncc(search_edges: np.ndarray, tmpl_edges: np.ndarray, tmpl_mask: np.ndarray) -> Tuple[float, Tuple[int, int]]:
    """Compute exact masked normalized cross-correlation via FFT (O(N log N))."""
    sh, sw = search_edges.shape
    th, tw = tmpl_edges.shape
    if th >= sh or tw >= sw:
        return -1.0, (0, 0)

    w_m = tmpl_mask.astype(np.float64)
    n_mask = float(w_m.sum())
    if n_mask < 10:
        return -1.0, (0, 0)

    t_masked = tmpl_edges.astype(np.float64) * w_m
    t_mean = t_masked.sum() / n_mask
    t_zero = (t_masked - t_mean) * w_m
    t_norm = np.sqrt(np.sum(t_zero ** 2))
    if t_norm < 1e-8:
        return -1.0, (0, 0)

    # Zero-pad to linear correlation size
    fh = int(2 ** np.ceil(np.log2(sh + th)))
    fw = int(2 ** np.ceil(np.log2(sw + tw)))

    S = search_edges.astype(np.float64)
    F_S = np.fft.rfft2(S, s=(fh, fw))
    F_S2 = np.fft.rfft2(S * S, s=(fh, fw))
    # Flip templates for correlation
    F_T = np.fft.rfft2(t_zero[::-1, ::-1], s=(fh, fw))
    F_M = np.fft.rfft2(w_m[::-1, ::-1], s=(fh, fw))

    corr_num = np.fft.irfft2(F_S * F_T, s=(fh, fw))[th - 1 : sh, tw - 1 : sw]
    sum_s = np.fft.irfft2(F_S * F_M, s=(fh, fw))[th - 1 : sh, tw - 1 : sw]
    sum_s2 = np.fft.irfft2(F_S2 * F_M, s=(fh, fw))[th - 1 : sh, tw - 1 : sw]

    var_s = np.maximum(0.0, sum_s2 - (sum_s * sum_s) / n_mask)
    denom = t_norm * np.sqrt(var_s) + 1e-8
    ncc_map = corr_num / denom
    # Suppress border numerical artifacts
    ncc_map[var_s < 1e-4] = -1.0

    idx = int(np.argmax(ncc_map))
    ry, rx = divmod(idx, ncc_map.shape[1])
    return float(ncc_map[ry, rx]), (int(rx), int(ry))


def align_real_to_cad(
    cad_img: np.ndarray,
    real_img: np.ndarray,
    cad_mask: np.ndarray,
) -> AlignmentResult:
    """Register the Real photograph onto the CAD coordinate frame.

    Uses a two-stage coarse-to-fine strategy:
      1. Identity gradient-correlation check (fast path when CAD pose is already close).
         If identity correlation is weak, runs multi-scale masked FFT edge matching to
         find coarse (scale, dx, dy).
      2. Masked Gradient-Magnitude ECC Homography refinement (with Affine fallback),
         guarded against degenerate warps.
    """
    fg_obj = (cad_mask > 0).astype(np.uint8)
    roi_mask = cv2.dilate(fg_obj, np.ones((81, 81), np.uint8))

    cad_gray = cv2.cvtColor(cad_img, cv2.COLOR_BGR2GRAY)
    real_gray = cv2.cvtColor(real_img, cv2.COLOR_BGR2GRAY)

    # Work at ~640px max dimension for fast ECC convergence (~1-2s)
    ecc_scale = min(0.25, 640.0 / max(cad_img.shape[:2]))
    ew = max(64, int(round(cad_img.shape[1] * ecc_scale)))
    eh = max(64, int(round(cad_img.shape[0] * ecc_scale)))

    g_cad = _grad_magnitude(cv2.resize(cad_gray, (ew, eh), interpolation=cv2.INTER_AREA))
    g_real = _grad_magnitude(cv2.resize(real_gray, (ew, eh), interpolation=cv2.INTER_AREA))
    roi_e = cv2.resize(roi_mask, (ew, eh), interpolation=cv2.INTER_NEAREST)

    v1 = g_cad[roi_e > 0]
    v2 = g_real[roi_e > 0]
    id_cc = float(np.corrcoef(v1, v2)[0, 1]) if v1.std() > 0 and v2.std() > 0 else 0.0

    init_warp = np.eye(3, 3, dtype=np.float32)
    method = "ECC_HOMOGRAPHY"

    if id_cc < 0.30:
        # Coarse multi-scale masked FFT search using normalized gradient edges
        c_scale = min(0.12, 320.0 / max(cad_img.shape[:2]))
        cw = max(48, int(round(cad_img.shape[1] * c_scale)))
        ch = max(48, int(round(cad_img.shape[0] * c_scale)))

        fg_c = cv2.resize(cad_gray, (cw, ch), interpolation=cv2.INTER_AREA)
        bg_c = cv2.resize(real_gray, (cw, ch), interpolation=cv2.INTER_AREA)
        # Normalize local edge energy to reduce background texture dominance
        e_fg_c = _grad_magnitude(fg_c, blur_k=3)
        e_bg_c = _grad_magnitude(bg_c, blur_k=3)
        e_fg_c = np.sqrt(np.maximum(0.0, e_fg_c))
        e_bg_c = np.sqrt(np.maximum(0.0, e_bg_c))

        m_c = cv2.resize(fg_obj, (cw, ch), interpolation=cv2.INTER_NEAREST)
        m_c_dil = cv2.dilate(m_c, np.ones((7, 7), np.uint8))
        ys, xs = np.where(m_c_dil > 0)
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        tmpl = e_fg_c[y1 : y2 + 1, x1 : x2 + 1]
        tmpl_m = m_c_dil[y1 : y2 + 1, x1 : x2 + 1]

        best_ncc = -1.0
        ratio = ecc_scale / c_scale
        for sc in (0.75, 0.85, 0.92, 1.0, 1.08, 1.18):
            rw = int(round(tmpl.shape[1] * sc))
            rh = int(round(tmpl.shape[0] * sc))
            if rw >= e_bg_c.shape[1] or rh >= e_bg_c.shape[0] or rw < 16 or rh < 16:
                continue
            t_r = cv2.resize(tmpl, (rw, rh), interpolation=cv2.INTER_AREA)
            m_r = cv2.resize(tmpl_m, (rw, rh), interpolation=cv2.INTER_NEAREST)
            ncc_val, (mx, my) = _masked_edge_ncc(e_bg_c, t_r, m_r)
            if ncc_val > best_ncc:
                best_ncc = ncc_val
                tx = (mx - sc * x1) * ratio
                ty = (my - sc * y1) * ratio
                init_warp = np.array(
                    [[sc, 0.0, tx], [0.0, sc, ty], [0.0, 0.0, 1.0]],
                    dtype=np.float32,
                )
        method = "COARSE_FFT+ECC_HOMOGRAPHY"

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-4)
    warp = init_warp.copy()
    ecc_cc = id_cc

    try:
        ecc_cc, warp = cv2.findTransformECC(
            g_cad, g_real, warp, cv2.MOTION_HOMOGRAPHY, criteria, inputMask=roi_e
        )
    except cv2.error:
        try:
            warp2 = init_warp[:2, :].copy()
            ecc_cc, warp2 = cv2.findTransformECC(
                g_cad, g_real, warp2, cv2.MOTION_AFFINE, criteria, inputMask=roi_e
            )
            warp = np.vstack([warp2, [0.0, 0.0, 1.0]]).astype(np.float32)
            method = method.replace("HOMOGRAPHY", "AFFINE")
        except cv2.error:
            warp = init_warp.copy()
            method = "COARSE_FALLBACK"

    # Guard against degenerate homographies
    det = float(np.linalg.det(warp[:2, :2]))
    if not (0.4 <= det <= 2.5) or abs(warp[2, 0]) > 2e-3 or abs(warp[2, 1]) > 2e-3:
        warp = init_warp.copy()
        method = "IDENTITY_GUARD_FALLBACK"

    # Map ECC warp from ecc_scale back to full CAD/Real pixel resolution
    s_mat = np.diag([ew / cad_img.shape[1], eh / cad_img.shape[0], 1.0]).astype(np.float32)
    s_inv = np.diag([cad_img.shape[1] / ew, cad_img.shape[0] / eh, 1.0]).astype(np.float32)
    h_full = (s_inv @ warp @ s_mat).astype(np.float32)

    real_aligned = cv2.warpPerspective(
        real_img,
        h_full,
        (cad_img.shape[1], cad_img.shape[0]),
        flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )

    return AlignmentResult(
        h_cad_to_real=h_full,
        real_aligned_to_cad=real_aligned,
        ecc_cc=float(ecc_cc),
        identity_cc=float(id_cc),
        method=method,
    )
