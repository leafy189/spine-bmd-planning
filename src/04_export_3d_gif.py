"""Week 4: Export a smooth 360-degree rotating 3D GIF of the V2 lumbar construct.

Renders translucent L1-L5 vertebrae + HU-heatmap optimal pedicle screws +
bilateral 5.5 mm virtual titanium rods rotating smoothly for GitHub README.
"""

from __future__ import annotations

import argparse
import importlib
import io
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
import SimpleITK as sitk
from PIL import Image
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parent))
v2 = importlib.import_module("02_pedicle_bmd_planning_v2")


def render_static_colorbar(height_px: int, width_px: int = 190) -> np.ndarray:
    """Render a rock-solid static vertical turbo colorbar (100-800 HU) as RGB array."""
    dpi = 120
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor="white")
    ax = fig.add_axes([0.18, 0.22, 0.22, 0.56])
    norm = mpl.colors.Normalize(vmin=100, vmax=800)
    cb = mpl.colorbar.ColorbarBase(
        ax, cmap=plt.get_cmap("turbo"), norm=norm, orientation="vertical"
    )
    cb.set_ticks([100, 275, 450, 625, 800])
    cb.ax.tick_params(labelsize=10)
    cb.set_label("Local BMD (HU)", fontsize=11, labelpad=8)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    img = Image.open(buf).convert("RGB").resize((width_px, height_px), Image.Resampling.LANCZOS)
    return np.asarray(img)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export 360-deg 3D GIF of V2 construct.")
    parser.add_argument("--ct_path", type=Path, required=True)
    parser.add_argument("--seg_dir", type=Path, required=True)
    parser.add_argument("--out_gif", type=Path, required=True)
    parser.add_argument("--n_frames", type=int, default=48)
    args = parser.parse_args()

    ct_img = sitk.ReadImage(str(args.ct_path))
    iso_spacing = 0.5
    pools = {}
    vert_meshes = []
    vertebrae = []

    for roi in v2.LUMBAR_ROIS:
        mp = args.seg_dir / f"{roi}.nii.gz"
        if not mp.exists():
            continue
        vn = roi.replace("vertebrae_", "")
        vertebrae.append(vn)
        raw_mask = sitk.ReadImage(str(mp))
        iso_mask = v2.resample_mask_isotropic(raw_mask, iso_spacing=iso_spacing)
        mask_zyx = sitk.GetArrayFromImage(iso_mask) > 0
        edt_zyx = distance_transform_edt(mask_zyx) * iso_spacing
        origin_xyz = np.array(iso_mask.GetOrigin(), dtype=np.float64)
        vert_meshes.append(v2.mask_to_mesh(mp))
        for side in ("Left", "Right"):
            pools[(vn, side)] = v2.generate_safe_pool(
                vn, side, mask_zyx, edt_zyx, origin_xyz, iso_spacing, ct_img
            )

    v2_plans = v2.solve_multilevel_clinical_plan(pools, vertebrae)
    screws = [
        v2.build_screw_mesh(v2_plans[(v, s)], ct_img=ct_img)
        for v in vertebrae
        for s in ("Left", "Right")
    ]
    combined_screws = screws[0].merge(screws[1:])
    rod_l = v2.build_virtual_rod_mesh(
        [v2_plans[(v, "Left")].entry_lps - 6.8 * v2_plans[(v, "Left")].direction_lps for v in vertebrae]
    )
    rod_r = v2.build_virtual_rod_mesh(
        [v2_plans[(v, "Right")].entry_lps - 6.8 * v2_plans[(v, "Right")].direction_lps for v in vertebrae]
    )
    combined_rods = rod_l.merge(rod_r)

    args.out_gif.parent.mkdir(parents=True, exist_ok=True)
    scene_w, scene_h = 760, 720
    cbar_img = render_static_colorbar(height_px=scene_h, width_px=190)

    plotter = pv.Plotter(off_screen=True, window_size=(scene_w, scene_h))
    plotter.set_background("white")
    for vm in vert_meshes:
        plotter.add_mesh(vm, color="#DCE3EA", opacity=0.35, smooth_shading=True, specular=0.15)
    plotter.add_mesh(
        combined_screws,
        scalars="Local_HU",
        cmap="turbo",
        clim=[100, 800],
        smooth_shading=True,
        show_scalar_bar=False,
    )
    plotter.add_mesh(
        combined_rods, color="#B0BEC5", metallic=0.75, roughness=0.25, smooth_shading=True
    )

    # Lock focal point & orbital radius so the spine rotates smoothly in-place
    center = np.asarray(combined_screws.center, dtype=np.float64)
    radius = 330.0
    elev_rad = np.deg2rad(14.0)

    frames: list[Image.Image] = []
    for k in range(args.n_frames):
        az = np.deg2rad(360.0 * k / args.n_frames)
        cam_pos = center + np.array(
            [
                radius * np.cos(elev_rad) * np.sin(az),
                radius * np.cos(elev_rad) * np.cos(az),
                radius * np.sin(elev_rad),
            ]
        )
        plotter.camera_position = [cam_pos.tolist(), center.tolist(), [0.0, 0.0, 1.0]]
        plotter.reset_camera_clipping_range()
        plotter.render()
        scene_rgb = plotter.screenshot(return_img=True)[:, :, :3]
        composed = np.concatenate([scene_rgb, cbar_img], axis=1)
        frames.append(Image.fromarray(composed))

    plotter.close()
    # Lock a single global 256-color palette across all frames so the static
    # colorbar has strictly 0 pixel/color-band shimmer across every frame.
    palette_ref = frames[0].quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    q_frames = [
        f.quantize(palette=palette_ref, dither=Image.Dither.NONE) for f in frames
    ]
    q_frames[0].save(
        str(args.out_gif),
        save_all=True,
        append_images=q_frames[1:],
        duration=85,
        loop=0,
        optimize=False,
    )
    print(f"[OK] Exported zero-shimmer global-palette 360-deg GIF -> {args.out_gif.resolve()}")


if __name__ == "__main__":
    main()
