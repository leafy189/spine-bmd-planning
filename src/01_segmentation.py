"""Week 1: Automated Lumbar Vertebra Segmentation & VerSe Dice Evaluation.

Runs TotalSegmentator on lumbar CT scans (L1-L5) and evaluates Dice Similarity
Coefficient (DSC) against VerSe ground-truth masks when available.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from totalsegmentator.python_api import totalsegmentator

# VerSe official label IDs for lumbar vertebrae L1-L5
VERSE_LUMBAR_LABELS: dict[str, int] = {
    "vertebrae_L1": 20,
    "vertebrae_L2": 21,
    "vertebrae_L3": 22,
    "vertebrae_L4": 23,
    "vertebrae_L5": 24,
}


def compute_dice(pred_bin: np.ndarray, gt_bin: np.ndarray) -> float:
    """Compute binary Dice Similarity Coefficient."""
    pred_sum = int(pred_bin.sum())
    gt_sum = int(gt_bin.sum())
    if pred_sum == 0 and gt_sum == 0:
        return float("nan")
    intersection = int(np.logical_and(pred_bin, gt_bin).sum())
    return (2.0 * intersection) / (pred_sum + gt_sum)


def resample_to_reference(
    moving_img: sitk.Image, reference_img: sitk.Image
) -> sitk.Image:
    """Resample a binary mask onto the reference image grid using nearest neighbor."""
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(reference_img)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetDefaultPixelValue(0)
    return resampler.Execute(moving_img)


def find_gt_mask(ct_path: Path) -> Path | None:
    """Locate matching VerSe ground-truth mask for a given CT file."""
    name = ct_path.name
    candidates = [
        ct_path.with_name(name.replace("_ct.nii.gz", "_seg-vert_msk.nii.gz")),
        ct_path.with_name(name.replace("_ct.nii", "_seg-vert_msk.nii")),
    ]
    for cand in candidates:
        if cand.exists() and cand != ct_path:
            return cand
    return None


def evaluate_case(pred_dir: Path, gt_path: Path) -> list[dict]:
    """Evaluate L1-L5 Dice scores for one case against VerSe ground truth."""
    gt_img = sitk.ReadImage(str(gt_path))
    gt_arr = sitk.GetArrayFromImage(gt_img)
    rows: list[dict] = []

    for roi_name, verse_id in VERSE_LUMBAR_LABELS.items():
        gt_bin = gt_arr == verse_id
        if not np.any(gt_bin):
            continue

        pred_path = pred_dir / f"{roi_name}.nii.gz"
        if not pred_path.exists():
            rows.append(
                {
                    "vertebra": roi_name.replace("vertebrae_", ""),
                    "gt_voxels": int(gt_bin.sum()),
                    "pred_voxels": 0,
                    "dice": 0.0,
                }
            )
            continue

        pred_img = sitk.ReadImage(str(pred_path))
        if (
            pred_img.GetSize() != gt_img.GetSize()
            or pred_img.GetSpacing() != gt_img.GetSpacing()
        ):
            pred_img = resample_to_reference(pred_img, gt_img)

        pred_bin = sitk.GetArrayFromImage(pred_img) > 0
        dice = compute_dice(pred_bin, gt_bin)
        rows.append(
            {
                "vertebra": roi_name.replace("vertebrae_", ""),
                "gt_voxels": int(gt_bin.sum()),
                "pred_voxels": int(pred_bin.sum()),
                "dice": round(dice, 4),
            }
        )
    return rows


def discover_ct_files(input_path: Path) -> list[Path]:
    """Find CT NIfTI files (excluding segmentation masks)."""
    if input_path.is_file():
        return [input_path]
    ct_files = sorted(
        p
        for p in input_path.rglob("*.nii*")
        if "seg" not in p.name.lower() and "msk" not in p.name.lower()
    )
    return ct_files


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run TotalSegmentator lumbar segmentation and VerSe Dice evaluation."
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=Path("data/raw"),
        help="Input CT file or directory containing VerSe CT NIfTI files.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory to store per-case segmentation outputs.",
    )
    parser.add_argument(
        "--report_csv",
        type=Path,
        default=Path("results/tables/week1_segmentation_metrics.csv"),
        help="Output CSV path for Dice metrics.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use 3mm fast model (recommended for quick tests or low VRAM).",
    )
    parser.add_argument(
        "--force_split",
        action="store_true",
        help="Split large volumes into chunks to save VRAM on 6GB GPUs.",
    )
    args = parser.parse_args()

    ct_files = discover_ct_files(args.input_dir)
    if not ct_files:
        print(f"[INFO] No CT files found in {args.input_dir.resolve()}")
        print("Place VerSe *_ct.nii.gz files into data/raw/ and run again.")
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report_csv.parent.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    roi_subset = list(VERSE_LUMBAR_LABELS.keys())

    for idx, ct_path in enumerate(ct_files, start=1):
        case_name = ct_path.name.replace(".nii.gz", "").replace(".nii", "")
        case_out_dir = args.output_dir / case_name
        case_out_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n[{idx}/{len(ct_files)}] Segmenting {case_name} ...")
        t0 = time.perf_counter()
        totalsegmentator(
            input=str(ct_path),
            output=str(case_out_dir),
            roi_subset=roi_subset,
            fast=args.fast,
            force_split=args.force_split,
            device="gpu",
        )
        elapsed = round(time.perf_counter() - t0, 2)
        print(f"Finished in {elapsed}s -> {case_out_dir}")

        gt_path = find_gt_mask(ct_path)
        if gt_path is not None:
            case_rows = evaluate_case(case_out_dir, gt_path)
            for row in case_rows:
                row["case"] = case_name
                row["runtime_sec"] = elapsed
                all_rows.append(row)
            if case_rows:
                mean_dice = np.mean([r["dice"] for r in case_rows])
                print(f"  Mean L1-L5 Dice vs VerSe GT: {mean_dice:.4f}")
        else:
            print("  No matching *_seg-vert_msk.nii.gz found; skipped Dice check.")

    if all_rows:
        df = pd.DataFrame(all_rows)[
            ["case", "vertebra", "dice", "gt_voxels", "pred_voxels", "runtime_sec"]
        ]
        df.to_csv(args.report_csv, index=False)
        print("\n=== Summary ===")
        print(df.groupby("vertebra")["dice"].agg(["count", "mean", "std"]).round(4))
        print(f"\nOverall Mean Dice: {df['dice'].mean():.4f}")
        print(f"Saved report -> {args.report_csv.resolve()}")


if __name__ == "__main__":
    main()
