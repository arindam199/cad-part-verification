from __future__ import annotations

import os
import tempfile
import unittest

import cv2
import numpy as np

from src.io_utils import discover_case_files, extract_visible_parts, load_mask_array, load_part_mapping
from src.pipeline import verify_cad_vs_real


DATA_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))


class TestCadVerificationPipeline(unittest.TestCase):
    def test_mask_filtering_removes_antialiasing_artifacts(self) -> None:
        tc1 = discover_case_files(os.path.join(DATA_ROOT, "TestCase1"))
        specs1 = load_part_mapping(tc1["json"])
        mask1 = load_mask_array(tc1["mask"], [s.stencil_value for s in specs1])
        vis1, occ1, aa1 = extract_visible_parts(mask1, specs1)
        self.assertEqual(len(vis1), 14)
        self.assertEqual(len(occ1), 3)
        self.assertEqual(len(aa1), 15)

        tc2 = discover_case_files(os.path.join(DATA_ROOT, "TestCase2"))
        specs2 = load_part_mapping(tc2["json"])
        mask2 = load_mask_array(tc2["mask"], [s.stencil_value for s in specs2])
        vis2, occ2, aa2 = extract_visible_parts(mask2, specs2)
        self.assertEqual(len(vis2), 8)
        self.assertEqual(len(occ2), 10)
        self.assertEqual(len(aa2), 14)

    def test_testcase1_all_real_variants(self) -> None:
        tc1 = discover_case_files(os.path.join(DATA_ROOT, "TestCase1"))
        expected_absent_by_name = {
            "BG_00.png": {27},
            "BG_00_TestImage.png": {10, 24, 27},
            "BG_00_TestImage2.png": {27},
            "BG_00_TestImage3.png": {25, 27},
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            for real_path in tc1["reals"]:
                bname = os.path.basename(real_path)
                rep = verify_cad_vs_real(
                    cad_path=tc1["cad"],
                    real_path=real_path,
                    mask_path=tc1["mask"],
                    json_path=tc1["json"],
                    output_dir=os.path.join(tmpdir, bname),
                    case_label=bname,
                    show=False,
                )
                absent_svs = {
                    p["stencil_value"] for p in rep["parts"] if p["status"] == "ABSENT"
                }
                self.assertEqual(
                    absent_svs,
                    expected_absent_by_name[bname],
                    msg=f"Mismatch on {bname}: got {absent_svs}",
                )
                for key in ("present_parts_image", "absent_parts_image", "inspection_summary_image", "report_json"):
                    self.assertTrue(os.path.isfile(rep["outputs"][key]))

    def test_testcase2_missing_bolts(self) -> None:
        tc2 = discover_case_files(os.path.join(DATA_ROOT, "TestCase2"))
        with tempfile.TemporaryDirectory() as tmpdir:
            rep = verify_cad_vs_real(
                cad_path=tc2["cad"],
                real_path=tc2["reals"][0],
                mask_path=tc2["mask"],
                json_path=tc2["json"],
                output_dir=tmpdir,
                case_label="TestCase2",
                show=False,
            )
            absent_svs = {p["stencil_value"] for p in rep["parts"] if p["status"] == "ABSENT"}
            present_svs = {p["stencil_value"] for p in rep["parts"] if p["status"] == "PRESENT"}
            self.assertEqual(absent_svs, {30, 31})
            self.assertEqual(present_svs, {2, 15, 19, 28, 29, 32})

    def test_coarse_to_fine_shifted_and_scaled_real(self) -> None:
        tc2 = discover_case_files(os.path.join(DATA_ROOT, "TestCase2"))
        bg = cv2.imread(tc2["reals"][0], cv2.IMREAD_COLOR)
        m_synth = np.float32([[0.90, 0.0, 180.0], [0.0, 0.90, -110.0]])
        bg_synth = cv2.warpAffine(
            bg, m_synth, (bg.shape[1], bg.shape[0]), borderMode=cv2.BORDER_REPLICATE
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            synth_path = os.path.join(tmpdir, "synth_real.png")
            cv2.imwrite(synth_path, bg_synth)
            rep = verify_cad_vs_real(
                cad_path=tc2["cad"],
                real_path=synth_path,
                mask_path=tc2["mask"],
                json_path=tc2["json"],
                output_dir=os.path.join(tmpdir, "out"),
                case_label="TestCase2_synth",
                show=False,
            )
            absent_svs = {p["stencil_value"] for p in rep["parts"] if p["status"] == "ABSENT"}
            present_svs = {p["stencil_value"] for p in rep["parts"] if p["status"] == "PRESENT"}
            self.assertEqual(absent_svs, {30, 31})
            self.assertEqual(present_svs, {2, 15, 19, 28, 29, 32})


if __name__ == "__main__":
    unittest.main()
