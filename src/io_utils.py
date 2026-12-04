from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class PartSpec:
    stencil_value: int
    name: str
    node_id: int = 0


@dataclass
class VisiblePart:
    stencil_value: int
    name: str
    node_id: int
    mask: np.ndarray  # Binary uint8 mask (H, W) with values {0, 1}
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) inclusive
    area: int


def load_part_mapping(json_path: str) -> List[PartSpec]:
    """Load part-name-to-pixel-value mapping from JSON.

    Supports both `{ "<mask_key>": [ {NodeId, Name, StencilValue}, ... ] }`
    and direct list/dict formats.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        entries = None
        for val in data.values():
            if isinstance(val, list):
                entries = val
                break
        if entries is None:
            # Handle flat {"part_name": pixel_val} fallback
            return [
                PartSpec(stencil_value=int(v), name=str(k))
                for k, v in data.items()
            ]
    elif isinstance(data, list):
        entries = data
    else:
        raise ValueError(f"Unsupported JSON structure in {json_path}")

    specs: List[PartSpec] = []
    for item in entries:
        sv = int(item.get("StencilValue", item.get("pixel_value", item.get("id"))))
        name = str(item.get("Name", item.get("name", f"part_{sv}")))
        node_id = int(item.get("NodeId", 0))
        specs.append(PartSpec(stencil_value=sv, name=name, node_id=node_id))
    return specs


def load_mask_array(mask_path: str, expected_values: Optional[List[int]] = None) -> np.ndarray:
    """Load the CAD part stencil mask as a single-channel integer array."""
    raw = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Failed to read mask image: {mask_path}")
    if raw.ndim == 2:
        return raw.astype(np.int32)

    # OpenCV loads BGR(A). CAD stencil masks store StencilValue in Red channel (index 2)
    # or identically across RGB channels.
    b, g, r = raw[:, :, 0], raw[:, :, 1], raw[:, :, 2]
    if np.array_equal(r, g) and np.array_equal(g, b):
        return r.astype(np.int32)
    if expected_values:
        exp_set = set(expected_values)
        best_ch = max(
            (r, g, b),
            key=lambda ch: len(set(np.unique(ch).tolist()) & exp_set),
        )
        return best_ch.astype(np.int32)
    return r.astype(np.int32)


def extract_visible_parts(
    mask: np.ndarray,
    part_specs: List[PartSpec],
    min_eroded_pixels: int = 50,
    min_part_area: int = 300,
) -> Tuple[List[VisiblePart], List[PartSpec], List[PartSpec]]:
    """Separate genuinely visible CAD parts from occluded parts and 1px AA artifacts.

    Returns:
        visible_parts: Cleaned binary masks for parts visible in the CAD render.
        occluded_parts: Parts listed in JSON with zero mask pixels in this view.
        artifact_parts: Parts that only appear as thin 1-2px anti-aliasing edge slivers.
    """
    kernel3 = np.ones((3, 3), np.uint8)
    visible: List[VisiblePart] = []
    occluded: List[PartSpec] = []
    artifacts: List[PartSpec] = []

    for spec in sorted(part_specs, key=lambda s: s.stencil_value):
        raw_m = (mask == spec.stencil_value).astype(np.uint8)
        if int(raw_m.sum()) == 0:
            occluded.append(spec)
            continue

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_m)
        if num_labels <= 1:
            occluded.append(spec)
            continue

        clean_m = np.zeros_like(raw_m)
        max_valid_cc = 0
        for cid in range(1, num_labels):
            cc_area = int(stats[cid, cv2.CC_STAT_AREA])
            if cc_area < min_eroded_pixels:
                continue
            cm = (labels == cid).astype(np.uint8)
            ero_area = int(cv2.erode(cm, kernel3).sum())
            if ero_area >= min_eroded_pixels:
                clean_m[labels == cid] = 1
                max_valid_cc = max(max_valid_cc, cc_area)

        clean_area = int(clean_m.sum())
        if clean_area >= min_part_area and max_valid_cc >= min_part_area:
            ys, xs = np.where(clean_m > 0)
            bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
            visible.append(
                VisiblePart(
                    stencil_value=spec.stencil_value,
                    name=spec.name,
                    node_id=spec.node_id,
                    mask=clean_m,
                    bbox=bbox,
                    area=clean_area,
                )
            )
        else:
            artifacts.append(spec)

    return visible, occluded, artifacts


def discover_case_files(case_dir: str) -> Dict[str, object]:
    """Discover CAD, Mask, JSON, and Real image(s) inside a test case directory.

    Supports both Drive naming (`FG_*.png`, `BG_*.png`, `Mask_*.bmp`, `*.json`)
    and prompt naming (`*_CAD.*`, `*_Real.*`, `*_Mask.*`, `*_PartNamesToPixelMap.json`).
    """
    all_files = sorted(
        f for f in os.listdir(case_dir) if os.path.isfile(os.path.join(case_dir, f))
    )

    def find_first(patterns: List[str]) -> Optional[str]:
        for pat in patterns:
            matches = sorted(glob.glob(os.path.join(case_dir, pat)))
            if matches:
                return matches[0]
        return None

    cad_path = find_first(["*_CAD.*", "FG_*.*"])
    mask_path = find_first(["*_Mask.*", "Mask_*.*"])
    json_path = find_first(["*_PartNamesToPixelMap.json", "*.json"])

    real_paths: List[str] = []
    for fname in all_files:
        low = fname.lower()
        if any(low.endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".bmp")):
            if "_real." in low or low.startswith("bg_"):
                real_paths.append(os.path.join(case_dir, fname))

    if not (cad_path and mask_path and json_path and real_paths):
        raise FileNotFoundError(
            f"Incomplete dataset in {case_dir}: cad={cad_path}, mask={mask_path}, "
            f"json={json_path}, real={real_paths}"
        )

    return {
        "cad": cad_path,
        "mask": mask_path,
        "json": json_path,
        "reals": real_paths,
    }
