"""Week 1: 3D Lumbar Vertebra Mesh Visualization using PyVista.

Loads segmented L1-L5 NIfTI masks, reconstructs smooth 3D surface meshes via
Marching Cubes, and exports a high-resolution PNG screenshot (plus optional
interactive 3D viewer).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyvista as pv
import SimpleITK as sitk
from skimage.measure import marching_cubes

LUMBAR_COLORS: dict[str, str] = {
    "vertebrae_L1": "#4E79A7",
    "vertebrae_L2": "#59A14F",
    "vertebrae_L3": "#F28E2B",
    "vertebrae_L4": "#E15759",
    "vertebrae_L5": "#B07AA1",
}


def mask_to_pyvista_mesh(mask_path: Path, smooth_iters: int = 20) -> pv.PolyData | None:
    """Convert a binary 3D NIfTI mask into a smoothed PyVista surface mesh in mm."""
    img = sitk.ReadImage(str(mask_path))
    arr = sitk.GetArrayFromImage(img)  # shape: (z, y, x)
    if not np.any(arr > 0):
        return None

    verts_zyx, faces, _, _ = marching_cubes((arr > 0).astype(np.float32), level=0.5)
    # Transform voxel indices (x, y, z) to physical LPS coordinates (mm)
    idx_xyz = verts_zyx[:, ::-1]
    direction = np.array(img.GetDirection(), dtype=np.float64).reshape(3, 3)
    spacing = np.array(img.GetSpacing(), dtype=np.float64)
    origin = np.array(img.GetOrigin(), dtype=np.float64)
    verts_xyz = (direction @ (idx_xyz * spacing).T).T + origin
    faces_pv = np.hstack([np.full((faces.shape[0], 1), 3, dtype=np.int64), faces]).ravel()

    mesh = pv.PolyData(verts_xyz, faces_pv)
    if smooth_iters > 0:
        mesh = mesh.smooth(n_iter=smooth_iters, relaxation_factor=0.1)
    return mesh


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render 3D lumbar vertebrae from TotalSegmentator output masks."
    )
    parser.add_argument(
        "--seg_dir",
        type=Path,
        required=True,
        help="Directory containing vertebrae_L1.nii.gz ... vertebrae_L5.nii.gz.",
    )
    parser.add_argument(
        "--out_png",
        type=Path,
        default=Path("results/figures/lumbar_3d_preview.png"),
        help="Output PNG screenshot path.",
    )
    parser.add_argument(
        "--export_stl_dir",
        type=Path,
        default=None,
        help="Optional directory to export individual smooth .stl meshes for 3D Slicer.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Open interactive 3D window in addition to saving PNG.",
    )
    args = parser.parse_args()

    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    if args.export_stl_dir is not None:
        args.export_stl_dir.mkdir(parents=True, exist_ok=True)
    plotter = pv.Plotter(off_screen=not args.interactive, window_size=(1400, 1000))
    plotter.set_background("white")

    loaded = 0
    for roi_name, color in LUMBAR_COLORS.items():
        mask_path = args.seg_dir / f"{roi_name}.nii.gz"
        if not mask_path.exists():
            continue
        mesh = mask_to_pyvista_mesh(mask_path)
        if mesh is None:
            continue
        label = roi_name.replace("vertebrae_", "")
        if args.export_stl_dir is not None:
            stl_path = args.export_stl_dir / f"{roi_name}.stl"
            mesh.save(str(stl_path))
            print(f"  Exported STL -> {stl_path.resolve()}")
        plotter.add_mesh(
            mesh,
            color=color,
            smooth_shading=True,
            specular=0.25,
            opacity=0.95,
            label=label,
        )
        loaded += 1

    if loaded == 0:
        print(f"[ERROR] No non-empty L1-L5 masks found in {args.seg_dir.resolve()}")
        return

    plotter.add_legend(bcolor="white", face="circle", size=(0.14, 0.22))
    plotter.add_axes()
    plotter.camera_position = "xz"
    plotter.camera.azimuth = 35
    plotter.camera.elevation = 15

    if args.interactive:
        plotter.show(screenshot=str(args.out_png))
    else:
        plotter.screenshot(str(args.out_png))
        plotter.close()

    print(f"[OK] Rendered {loaded} lumbar vertebrae -> {args.out_png.resolve()}")


if __name__ == "__main__":
    main()
