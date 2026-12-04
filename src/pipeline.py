from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from typing import Dict, List, Optional

import cv2

from .detector import PartResult, verify_parts_presence
from .io_utils import (
    discover_case_files,
    extract_visible_parts,
    load_mask_array,
    load_part_mapping,
)
from .registration import align_real_to_cad
from .visualizer import render_comparison_visuals


def verify_cad_vs_real(
    cad_path: str,
    real_path: str,
    mask_path: str,
    json_path: str,
    output_dir: str,
    case_label: Optional[str] = None,
    show: bool = False,
) -> Dict[str, object]:
    """Run full CAD-to-Real part presence verification for one (CAD, Real) pair."""
    t0 = time.time()
    os.makedirs(output_dir, exist_ok=True)

    cad_img = cv2.imread(cad_path, cv2.IMREAD_COLOR)
    real_img = cv2.imread(real_path, cv2.IMREAD_COLOR)
    if cad_img is None:
        raise FileNotFoundError(f"Could not read CAD image: {cad_path}")
    if real_img is None:
        raise FileNotFoundError(f"Could not read Real image: {real_path}")

    part_specs = load_part_mapping(json_path)
    cad_mask = load_mask_array(mask_path, expected_values=[s.stencil_value for s in part_specs])
    visible_parts, occluded_parts, aa_parts = extract_visible_parts(cad_mask, part_specs)

    align_res = align_real_to_cad(cad_img, real_img, cad_mask)
    part_results = verify_parts_presence(
        cad_img=cad_img,
        real_aligned_img=align_res.real_aligned_to_cad,
        cad_mask=cad_mask,
        visible_parts=visible_parts,
        occluded_parts=occluded_parts,
    )

    present_list = [r for r in part_results if r.status == "PRESENT"]
    absent_list = [r for r in part_results if r.status == "ABSENT"]
    occluded_list = [r for r in part_results if r.status == "NOT_VISIBLE_IN_CAD_VIEW"]

    out_present = os.path.join(output_dir, "present_parts.png")
    out_absent = os.path.join(output_dir, "absent_parts.png")
    out_summary = os.path.join(output_dir, "inspection_summary.png")
    out_report = os.path.join(output_dir, "report.json")

    prefix = f"[{case_label}] " if case_label else ""
    part_masks_by_sv = {p.stencil_value: p.mask for p in visible_parts}
    render_comparison_visuals(
        cad_img=cad_img,
        real_img=real_img,
        part_results=part_results,
        part_masks_by_sv=part_masks_by_sv,
        h_cad_to_real=align_res.h_cad_to_real,
        out_present_path=out_present,
        out_absent_path=out_absent,
        out_summary_path=out_summary,
        title_prefix=prefix,
    )

    elapsed = round(time.time() - t0, 3)
    report = {
        "case_label": case_label or os.path.basename(real_path),
        "inputs": {
            "cad": cad_path,
            "real": real_path,
            "mask": mask_path,
            "json": json_path,
        },
        "alignment": {
            "method": align_res.method,
            "identity_cc": round(align_res.identity_cc, 4),
            "ecc_cc": round(align_res.ecc_cc, 4),
            "h_cad_to_real": [[round(float(x), 6) for x in row] for row in align_res.h_cad_to_real],
        },
        "summary": {
            "all_visible_parts_present": len(absent_list) == 0,
            "visible_parts_total": len(visible_parts),
            "present_count": len(present_list),
            "absent_count": len(absent_list),
            "occluded_in_cad_count": len(occluded_list),
            "aa_artifact_stencil_count": len(aa_parts),
            "present_part_names": [r.name for r in present_list],
            "absent_part_names": [r.name for r in absent_list],
            "runtime_seconds": elapsed,
        },
        "outputs": {
            "present_parts_image": out_present,
            "absent_parts_image": out_absent,
            "inspection_summary_image": out_summary,
            "report_json": out_report,
        },
        "parts": [asdict(r) for r in part_results],
    }

    with open(out_report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if show:
        for win_name, img_path in [
            ("Present Parts (CAD vs Real)", out_present),
            ("Absent Parts (CAD vs Real)", out_absent),
            ("Inspection Summary", out_summary),
        ]:
            img = cv2.imread(img_path)
            if img is not None:
                cv2.imshow(win_name, img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return report


def run_case_directory(case_dir: str, output_root: str, show: bool = False) -> List[Dict[str, object]]:
    """Run verification on all Real images found inside a case directory."""
    files = discover_case_files(case_dir)
    case_name = os.path.basename(os.path.abspath(case_dir))
    reports: List[Dict[str, object]] = []
    for real_path in files["reals"]:
        real_stem = os.path.splitext(os.path.basename(real_path))[0]
        out_dir = os.path.join(output_root, case_name, real_stem)
        rep = verify_cad_vs_real(
            cad_path=files["cad"],
            real_path=real_path,
            mask_path=files["mask"],
            json_path=files["json"],
            output_dir=out_dir,
            case_label=f"{case_name}/{real_stem}",
            show=show,
        )
        reports.append(rep)
    return reports
