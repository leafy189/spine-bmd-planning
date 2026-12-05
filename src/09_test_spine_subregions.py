"""Test MICN-Lab/Spine_Subregions (7-class CT vertebra subregion segmentation).

1. Tightly crops sub-verse815 CT to the L1-L5 lumbar bounding box (+25 mm pad).
2. Runs single-fold (fold_0, no TTA, FP16) nnU-Net v1 inference on RTX 3060.
3. Intersects predicted 7-class subregions with L4 instance mask and renders a
   4-view 3D color-coded anatomical subregion figure for clinical QC.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
import SimpleITK as sitk
import torch
from skimage.measure import marching_cubes

# PyTorch 2.6 defaults torch.load(..., weights_only=True); nnU-Net v1 checkpoints need False
_orig_torch_load = torch.load


def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)


torch.load = _patched_torch_load

SUBREGION_INFO: dict[int, tuple[str, str]] = {
    1: ("Vertebral Body", "#CFD8DC"),
    2: ("Pedicles", "#2980B9"),
    3: ("Lamina", "#8E44AD"),
    4: ("Spinous Process", "#F39C12"),
    5: ("Transverse Process", "#16A085"),
    6: ("Superior Articular Process", "#E74C3C"),
    7: ("Inferior Articular Process", "#2ECC71"),
}


def crop_ct_to_lumbar(ct_path: Path, seg_dir: Path, out_ct: Path, pad_mm: float = 25.0) -> None:
    """Crop full-spine CT tightly around L1-L5 masks to accelerate subregion inference."""
    ct_img = sitk.ReadImage(str(ct_path))
    sp = np.array(ct_img.GetSpacing())
    sz = np.array(ct_img.GetSize())

    mins, maxs = [], []
    for i in range(1, 6):
        mp = seg_dir / f"vertebrae_L{i}.nii.gz"
        if mp.exists():
            arr = sitk.GetArrayFromImage(sitk.ReadImage(str(mp))) > 0
            coords = np.argwhere(arr)  # (z, y, x)
            if len(coords) > 0:
                mins.append(coords.min(axis=0)[::-1])  # (x, y, z)
                maxs.append(coords.max(axis=0)[::-1])

    pad_vox = np.ceil(pad_mm / sp).astype(int)
    idx_min = np.maximum(0, np.min(mins, axis=0) - pad_vox)
    idx_max = np.minimum(sz - 1, np.max(maxs, axis=0) + pad_vox)
    crop_size = (idx_max - idx_min + 1).tolist()

    cropped = sitk.RegionOfInterest(ct_img, size=crop_size, index=idx_min.tolist())
    out_ct.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(cropped, str(out_ct))
    print(f"[OK] Cropped CT {tuple(sz)} -> {tuple(crop_size)} -> {out_ct.name}", flush=True)


def label_to_mesh(mask_bin: np.ndarray, ref_img: sitk.Image) -> pv.PolyData | None:
    if int(mask_bin.sum()) < 30:
        return None
    verts_zyx, faces, _, _ = marching_cubes(mask_bin.astype(np.float32), level=0.5)
    idx_xyz = verts_zyx[:, ::-1]
    direction = np.array(ref_img.GetDirection(), dtype=np.float64).reshape(3, 3)
    spacing = np.array(ref_img.GetSpacing(), dtype=np.float64)
    origin = np.array(ref_img.GetOrigin(), dtype=np.float64)
    verts_xyz = (direction @ (idx_xyz * spacing).T).T + origin
    faces_pv = np.hstack([np.full((faces.shape[0], 1), 3, dtype=np.int64), faces]).ravel()
    return pv.PolyData(verts_xyz, faces_pv).smooth(n_iter=15, relaxation_factor=0.1)


def main() -> None:
    root = Path(r"C:\Users\15840_ldt2vh7\.gemini\antigravity\scratch\spine-bmd-planning")
    ct_path = root / "data/raw/verse/sub-verse815/sub-verse815_ct.nii.gz"
    seg_dir = root / "data/processed_verse/sub-verse815_ct"
    model_dir = root / "models/spine_subregions/extracted/nnUNetTrainerV2__nnUNetPlansv2.1"

    work_dir = root / "data/processed_subregions/sub-verse815"
    in_dir = work_dir / "in"
    out_dir = work_dir / "out"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # nnU-Net v1 expects *_0000.nii.gz suffix
    cropped_ct = in_dir / "verse815_lumbar_0000.nii.gz"
    if not cropped_ct.exists():
        crop_ct_to_lumbar(ct_path, seg_dir, cropped_ct, pad_mm=25.0)

    pred_path = out_dir / "verse815_lumbar.nii.gz"
    t0 = time.perf_counter()
    if not pred_path.exists():
        from nnunet.inference.segmentation_export import save_segmentation_nifti_from_softmax
        from nnunet.training.model_restore import load_model_and_checkpoint_files

        print("[INFO] Running Spine_Subregions single-fold (fold_0, no TTA, in-process) on RTX 3060 ...", flush=True)
        trainer, params = load_model_and_checkpoint_files(
            str(model_dir), folds=[0], mixed_precision=True, checkpoint_name="model_best"
        )
        trainer.load_checkpoint_ram(params[0], False)
        d, _, dct = trainer.preprocess_patient([str(cropped_ct)])
        softmax = trainer.predict_preprocessed_data_return_seg_and_softmax(
            d,
            do_mirroring=False,
            mirror_axes=trainer.data_aug_params["mirror_axes"],
            use_sliding_window=True,
            step_size=0.5,
            use_gaussian=True,
            all_in_gpu=False,
            mixed_precision=True,
        )[1]
        transpose_forward = trainer.plans.get("transpose_forward")
        if transpose_forward is not None:
            transpose_backward = trainer.plans.get("transpose_backward")
            softmax = softmax.transpose([0] + [i + 1 for i in transpose_backward])
        save_segmentation_nifti_from_softmax(
            softmax,
            str(pred_path),
            dct,
            1,
            None,
            None,
            None,
            None,
            None,
            None,
            0,
        )
    elapsed = time.perf_counter() - t0
    print(f"[OK] Spine_Subregions inference finished in {elapsed:.1f}s -> {pred_path}", flush=True)

    # Intersect 7-class subregion mask with L4 instance mask
    sub_img = sitk.ReadImage(str(pred_path))
    l4_raw = sitk.ReadImage(str(seg_dir / "vertebrae_L4.nii.gz"))
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(sub_img)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetDefaultPixelValue(0)
    l4_aligned = resampler.Execute(l4_raw)

    sub_arr = sitk.GetArrayFromImage(sub_img)
    l4_arr = sitk.GetArrayFromImage(l4_aligned) > 0
    l4_sub = np.where(l4_arr, sub_arr, 0)

    print("L4 Subregion voxel counts:")
    meshes = []
    for lbl, (name, color) in SUBREGION_INFO.items():
        cnt = int((l4_sub == lbl).sum())
        print(f"  Label {lbl} ({name:26s}): {cnt} voxels")
        m = label_to_mesh(l4_sub == lbl, sub_img)
        if m is not None:
            meshes.append((name, color, m))

    # Compute overall L4 center
    all_pts = np.vstack([np.asarray(m.points) for _, _, m in meshes])
    c = all_pts.mean(axis=0)
    views = [
        ("Oblique 3D", c + np.array([-105, 95, 65]), [0, 0, 1]),
        ("Posterior (PA)", c + np.array([0, 140, 10]), [0, 0, 1]),
        ("Lateral (Sagittal)", c + np.array([-140, 0, 0]), [0, 0, 1]),
        ("Axial (Superior)", c + np.array([0, 0, 140]), [0, -1, 0]),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(17.5, 5.1), dpi=220, facecolor="white")
    for ax, (title, cam_pos, view_up) in zip(axes, views):
        pl = pv.Plotter(off_screen=True, window_size=(640, 560))
        pl.set_background("white")
        for _, color, m in meshes:
            pl.add_mesh(m, color=color, smooth_shading=True, specular=0.25)
        pl.camera_position = [cam_pos.tolist(), c.tolist(), view_up]
        pl.reset_camera_clipping_range()
        pl.render()
        ax.imshow(pl.screenshot(return_img=True)[:, :, :3])
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.axis("off")
        pl.close()

    legs = [mpatches.Patch(color=col, label=name) for _, (name, col) in SUBREGION_INFO.items()]
    fig.legend(handles=legs, loc="lower center", ncol=4, frameon=False, fontsize=9.2)
    fig.suptitle(
        f"MICN-Lab/Spine_Subregions 7-Class Anatomical Segmentation — VerSe sub-verse815 L4 (GPU Inference: {elapsed:.1f}s)",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.11, 1, 0.93])
    out_png = root / "results/figures/verse815_L4_subregions_7classes.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    print(f"[OK] Saved 7-class subregion figure -> {out_png.resolve()}", flush=True)


if __name__ == "__main__":
    main()
