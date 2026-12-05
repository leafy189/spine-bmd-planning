"""Diagnostic QC: Visualize the exact anatomical landmarks computed geometrically.

Overlays on a single translucent vertebra (e.g., sub-verse815 L4):
  - Yellow sphere: Vertebral body center (global 3D EDT max)
  - Green disc + arrow: Fitted superior endplate plane & normal vector ez
  - Blue / Red spheres: Left & Right pedicle isthmus centers with exact inscribed radii
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
import SimpleITK as sitk
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parent))
v2 = importlib.import_module("02_pedicle_bmd_planning_v2")


def main() -> None:
    mask_path = Path(
        r"C:\Users\15840_ldt2vh7\.gemini\antigravity\scratch\spine-bmd-planning\data\processed_verse\sub-verse815_ct\vertebrae_L4.nii.gz"
    )
    out_png = Path(
        r"C:\Users\15840_ldt2vh7\.gemini\antigravity\scratch\spine-bmd-planning\results\figures\verse815_L4_anatomy_qc.png"
    )

    raw = sitk.ReadImage(str(mask_path))
    iso = v2.resample_mask_isotropic(raw, 0.5)
    mk = sitk.GetArrayFromImage(iso) > 0
    edt = distance_transform_edt(mk) * 0.5
    orig = np.array(iso.GetOrigin(), dtype=np.float64)

    pl_l, _, rl, bc = v2.find_pedicle_corridor(mk, edt, orig, 0.5, "Left")
    pl_r, _, rr, _ = v2.find_pedicle_corridor(mk, edt, orig, 0.5, "Right")
    en = v2.fit_superior_endplate_normal(mk, bc, orig, 0.5)

    mesh = v2.mask_to_mesh(mask_path)
    pts = np.asarray(mesh.points)
    bm = (pts[:, 1] - bc[1] < 12.0) & (np.abs(pts[:, 0] - bc[0]) < 12.0)
    ep_c = np.array([bc[0], bc[1], float(np.percentile(pts[bm, 2], 95))])

    print(
        f"BodyCenter={np.round(bc,1)}, L_isthmus={np.round(pl_l,1)} (r={rl:.2f}mm), "
        f"R_isthmus={np.round(pl_r,1)} (r={rr:.2f}mm), EndplateNormal={np.round(en,3)}"
    )

    c = np.asarray(mesh.center, dtype=np.float64)
    views = [
        ("Oblique 3D", c + np.array([-100, 95, 65]), [0, 0, 1]),
        ("Posterior (PA)", c + np.array([0, 135, 10]), [0, 0, 1]),
        ("Lateral (Sagittal)", c + np.array([-135, 0, 0]), [0, 0, 1]),
        ("Axial (Superior)", c + np.array([0, 0, 135]), [0, -1, 0]),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(17.0, 4.9), dpi=220, facecolor="white")
    for ax, (title, cam_pos, view_up) in zip(axes, views):
        pl = pv.Plotter(off_screen=True, window_size=(640, 560))
        pl.set_background("white")
        pl.add_mesh(mesh, color="#CFD8DC", opacity=0.42, smooth_shading=True)
        pl.add_mesh(pv.Sphere(radius=3.2, center=bc), color="#F1C40F", smooth_shading=True)
        pl.add_mesh(
            pv.Disc(center=ep_c, inner=0.0, outer=17.0, normal=en),
            color="#2ECC71",
            opacity=0.65,
        )
        pl.add_mesh(pv.Arrow(start=ep_c, direction=en, scale=18.0), color="#1E8449")
        pl.add_mesh(pv.Sphere(radius=rl, center=pl_l), color="#2980B9", opacity=0.85, smooth_shading=True)
        pl.add_mesh(pv.Sphere(radius=rr, center=pl_r), color="#E74C3C", opacity=0.85, smooth_shading=True)
        pl.camera_position = [cam_pos.tolist(), c.tolist(), view_up]
        pl.reset_camera_clipping_range()
        pl.render()
        ax.imshow(pl.screenshot(return_img=True)[:, :, :3])
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.axis("off")
        pl.close()

    legs = [
        mpatches.Patch(color="#F1C40F", label="Body Center (EDT Max)"),
        mpatches.Patch(color="#2ECC71", label="Fitted Superior Endplate + Normal ez"),
        mpatches.Patch(color="#2980B9", label=f"Left Pedicle Isthmus (r={rl:.1f}mm)"),
        mpatches.Patch(color="#E74C3C", label=f"Right Pedicle Isthmus (r={rr:.1f}mm)"),
    ]
    fig.legend(handles=legs, loc="lower center", ncol=4, frameon=False, fontsize=9.5)
    fig.suptitle(
        "Geometric Anatomy Localization QC — VerSe sub-verse815 L4 (No Template Registration)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.08, 1, 0.93])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    print(f"[OK] Saved -> {out_png.resolve()}")


if __name__ == "__main__":
    main()
