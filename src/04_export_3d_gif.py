"""Export a smooth 360-degree rotating 3D GIF of the V4.0 Zero-FJV lumbar construct.

Renders translucent L1-L5 vertebrae + translucent red Superior Articular Processes (SAP)
+ V4.0 Zero-FJV HU-heatmap threaded polyaxial pedicle screws + ultra-straight bilateral
5.5 mm virtual titanium rods rotating smoothly with zero colorbar shimmer and full
unclipped framing at all 360 degrees.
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
v3 = importlib.import_module("05_pedicle_bmd_planning_v3")
v4 = importlib.import_module("10_pedicle_bmd_planning_v4_subregion")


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
    parser = argparse.ArgumentParser(description="Export 360-deg 3D GIF of V4.0 Zero-FJV construct.")
    parser.add_argument("--ct_path", type=Path, required=True)
    parser.add_argument("--seg_dir", type=Path, required=True)
    parser.add_argument("--subregion_path", type=Path, required=True)
    parser.add_argument("--out_gif", type=Path, required=True)
    parser.add_argument("--n_frames", type=int, default=48)
    args = parser.parse_args()

    ct_img = sitk.ReadImage(str(args.ct_path))
    ct_cache = v3.CTVolumeCache.from_sitk(ct_img)
    sub_full_img = sitk.ReadImage(str(args.subregion_path))
    iso_spacing = 0.5

    tt_pools_v4 = {}
    body_meshes = []
    sap_meshes = []
    vertebrae = []

    for roi in v4.LUMBAR_ROIS:
        mp = args.seg_dir / f"{roi}.nii.gz"
        if not mp.exists():
            continue
        vn = roi.replace("vertebrae_", "")
        vertebrae.append(vn)
        raw_mask = sitk.ReadImage(str(mp))
        iso_mask = v2.resample_mask_isotropic(raw_mask, iso_spacing=iso_spacing)
        full_zyx = sitk.GetArrayFromImage(iso_mask) > 0
        edt_zyx = distance_transform_edt(full_zyx) * iso_spacing
        origin_xyz = np.array(iso_mask.GetOrigin(), dtype=np.float64)

        sub_zyx = v4.resample_label_to_iso(sub_full_img, iso_mask)
        sub_zyx = np.where(full_zyx, sub_zyx, 0)
        sap_mask = sub_zyx == 6
        sap_dist_zyx = distance_transform_edt(~sap_mask) * iso_spacing

        bm = v4.mask_bin_to_mesh(full_zyx & (~sap_mask), iso_mask)
        sm = v4.mask_bin_to_mesh(sap_mask, iso_mask)
        if bm is not None:
            body_meshes.append(bm)
        if sm is not None:
            sap_meshes.append(sm)

        bc, en, ped_info = v4.localize_from_subregions(
            sub_zyx, full_zyx, edt_zyx, origin_xyz, iso_spacing
        )
        for side in ("Left", "Right"):
            ipt, irad = ped_info[side]
            tt_pools_v4[(vn, side)] = v4.generate_v4_pool(
                vn, side, "TT", sub_zyx, full_zyx, edt_zyx, sap_dist_zyx,
                origin_xyz, iso_spacing, bc, en, ipt, irad, ct_cache,
            )

    # Solve V4.0 multi-level Zero-FJV + ultra-straight virtual rod construct
    v4_plans = v3.solve_v3_multilevel(tt_pools_v4, vertebrae)
    fjv_cnt = sum(1 for p in v4_plans.values() if p.fjv_violated)
    mean_sap = float(np.mean([p.min_sap_dist_mm for p in v4_plans.values()]))
    print(f"[INFO] V4.0 Zero-FJV Construct: FJV={fjv_cnt}/{len(v4_plans)}, Mean SAP={mean_sap:.2f} mm")

    screws = [
        v2.build_screw_mesh(v4_plans[(v, s)], ct_img=ct_img)
        for v in vertebrae
        for s in ("Left", "Right")
    ]
    combined_screws = screws[0].merge(screws[1:])
    rod_l = v2.build_virtual_rod_mesh(
        [v4_plans[(v, "Left")].entry_lps - 6.8 * v4_plans[(v, "Left")].direction_lps for v in vertebrae]
    )
    rod_r = v2.build_virtual_rod_mesh(
        [v4_plans[(v, "Right")].entry_lps - 6.8 * v4_plans[(v, "Right")].direction_lps for v in vertebrae]
    )
    combined_rods = rod_l.merge(rod_r)

    args.out_gif.parent.mkdir(parents=True, exist_ok=True)
    scene_w, scene_h = 760, 720
    cbar_img = render_static_colorbar(height_px=scene_h, width_px=190)

    plotter = pv.Plotter(off_screen=True, window_size=(scene_w, scene_h))
    plotter.set_background("white")
    for bm in body_meshes:
        plotter.add_mesh(bm, color="#DCE3EA", opacity=0.33, smooth_shading=True, specular=0.15)
    for sm in sap_meshes:
        plotter.add_mesh(sm, color="#E74C3C", opacity=0.38, smooth_shading=True, specular=0.15)
    plotter.add_mesh(
        combined_screws,
        scalars="Local_HU",
        cmap="turbo",
        clim=[100, 800],
        smooth_shading=True,
        show_scalar_bar=False,
    )
    plotter.add_mesh(
        combined_rods, color="#90A4AE", metallic=0.75, roughness=0.25, smooth_shading=True
    )

    # Lock focal point to the full L1-L5 spine centroid & pull camera back so
    # every single vertebra (L1-L5) is 100% visible with generous margin at all 360 deg.
    all_verts_merged = body_meshes[0].merge(body_meshes[1:] + sap_meshes)
    center = np.asarray(all_verts_merged.center, dtype=np.float64)
    radius = 425.0
    elev_rad = np.deg2rad(12.0)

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
    print(f"[OK] Exported V4.0 Zero-FJV 360-deg GIF -> {args.out_gif.resolve()}")


if __name__ == "__main__":
    main()
