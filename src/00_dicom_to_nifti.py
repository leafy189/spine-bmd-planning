"""Utility: Convert a DICOM CT series directory to a de-identified NIfTI (.nii.gz).

Uses SimpleITK ImageSeriesReader so spatial spacing, origin, and direction
cosines are preserved accurately while dropping patient DICOM header tags.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import SimpleITK as sitk


def convert_dicom_dir_to_nifti(dicom_dir: Path, out_nii: Path) -> None:
    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(str(dicom_dir))
    if not series_ids:
        raise RuntimeError(f"No DICOM series found in {dicom_dir}")

    # Pick the series with the most slices if multiple exist
    best_files: list[str] = []
    for sid in series_ids:
        files = list(reader.GetGDCMSeriesFileNames(str(dicom_dir), sid))
        if len(files) > len(best_files):
            best_files = files

    reader.SetFileNames(best_files)
    image = reader.Execute()

    out_nii.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(out_nii))

    print(f"[OK] Converted {len(best_files)} DICOM slices -> {out_nii.resolve()}")
    print(f"     Size (x,y,z):    {image.GetSize()}")
    print(f"     Spacing (mm):    {tuple(round(s, 3) for s in image.GetSpacing())}")
    print(f"     Pixel type:      {image.GetPixelIDTypeAsString()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert DICOM series to NIfTI.")
    parser.add_argument("--dicom_dir", type=Path, required=True)
    parser.add_argument("--out_nii", type=Path, required=True)
    args = parser.parse_args()
    convert_dicom_dir_to_nifti(args.dicom_dir, args.out_nii)


if __name__ == "__main__":
    main()
