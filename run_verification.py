from __future__ import annotations

import argparse
import os
import sys

from src.pipeline import run_case_directory, verify_cad_vs_real


def print_report_table(report: dict) -> None:
    s = report["summary"]
    al = report["alignment"]
    print(f"\n======== {report['case_label']} ========")
    print(
        f"Alignment: {al['method']} (id_cc={al['identity_cc']:.3f} -> ecc_cc={al['ecc_cc']:.3f}) | "
        f"Runtime: {s['runtime_seconds']:.2f}s"
    )
    print(
        f"Verdict: {'ALL PRESENT' if s['all_visible_parts_present'] else 'MISSING PARTS DETECTED'} | "
        f"Present={s['present_count']}/{s['visible_parts_total']} | "
        f"Absent={s['absent_count']} | Occluded in CAD={s['occluded_in_cad_count']} "
        f"(filtered {s['aa_artifact_stencil_count']} AA border labels)"
    )
    for p in report["parts"]:
        if p["status"] == "NOT_VISIBLE_IN_CAD_VIEW":
            continue
        mark = "OK  " if p["status"] == "PRESENT" else "MISS"
        extra = f" | reasons={p['reasons']}" if p["reasons"] else ""
        print(
            f"  [{mark}] #{p['stencil_value']:02d} {p['name']:<40s} | "
            f"{p['status']:<7s} | conf={p['confidence']:.2f} | "
            f"shift={tuple(p['local_shift_px'])}{extra}"
        )
    print("Saved outputs:")
    for k, v in report["outputs"].items():
        print(f"  {k}: {v}")


def main() -> int:
    parser = argparse.ArgumentParser(description="CAD-to-Real Part Presence Verification (Problem Statement 1)")
    parser.add_argument("--data-root", default="data", help="Root folder containing test case subdirectories")
    parser.add_argument("--case-dir", default=None, help="Run a single test case directory")
    parser.add_argument("--cad", default=None, help="Explicit CAD image path")
    parser.add_argument("--real", default=None, help="Explicit Real image path")
    parser.add_argument("--mask", default=None, help="Explicit Mask image path")
    parser.add_argument("--json", default=None, help="Explicit PartNamesToPixelMap JSON path")
    parser.add_argument("--output-dir", default="outputs", help="Output directory for visuals and JSON reports")
    parser.add_argument("--show", action="store_true", help="Display output highlight windows interactively")
    args = parser.parse_args()

    if args.cad or args.real or args.mask or args.json:
        if not (args.cad and args.real and args.mask and args.json):
            parser.error("When specifying explicit file paths, --cad, --real, --mask, and --json are all required.")
        rep = verify_cad_vs_real(
            cad_path=args.cad,
            real_path=args.real,
            mask_path=args.mask,
            json_path=args.json,
            output_dir=args.output_dir,
            show=args.show,
        )
        print_report_table(rep)
        return 0

    if args.case_dir:
        for rep in run_case_directory(args.case_dir, args.output_dir, show=args.show):
            print_report_table(rep)
        return 0

    if not os.path.isdir(args.data_root):
        print(f"Data directory not found: {args.data_root}", file=sys.stderr)
        return 1

    subdirs = sorted(
        os.path.join(args.data_root, d)
        for d in os.listdir(args.data_root)
        if os.path.isdir(os.path.join(args.data_root, d))
    )
    if not subdirs:
        subdirs = [args.data_root]

    for cdir in subdirs:
        for rep in run_case_directory(cdir, args.output_dir, show=args.show):
            print_report_table(rep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
