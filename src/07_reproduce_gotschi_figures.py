"""Reproduce Götschi et al. (Eur Spine J, 2026) Fig. 1 & Fig. 2 on a VerSe vertebra.

Generates two publication-grade figures on a single lumbar vertebra (e.g., sub-verse815 L4):
  1. Fig. 1 (8-Step Automated Workflow Schematic):
       Step 1: Segment vertebra (sagittal CT + red mask overlay)
       Step 2: Anatomical subregion zoning (endplate, body, pedicles, processes)
       Step 3: Identify entry & pedicle isthmus regions
       Step 4: Create trajectory control point set
       Step 5: Generate all possible candidate trajectories
       Step 6: Apply cortical safety constraints (Potential red vs Valid blue corridor)
       Step 7: Compute bone density scores (axial CT HU heatmap + optimal trajectory)
       Step 8: Identify best trajectory (final threaded screw in translucent vertebra)
  2. Fig. 2 (4-Column x 3-View Comparison Matrix):
       Columns: TT Clinical Standard (Blue) | TT BDO (Red) | CBT Clinical Standard (Blue) | CBT BDO (Red)
       Rows:    Posterior (PA) | Lateral (Sagittal) | Superior (Axial)
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
import SimpleITK as sitk
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parent))
v2 = importlib.import_module("02_pedicle_bmd_planning_v2")
v3 = importlib.import_module("05_pedicle_bmd_planning_v3")


def render_pv_offscreen(
    setup_fn, window_size: tuple[int, int] = (720, 560)
) -> np.ndarray:
    """Helper to render a PyVista scene cleanly to an RGB numpy array."""
    plotter = pv.Plotter(off_screen=True, window_size=window_size)
    plotter.set_background("white")
    setup_fn(plotter)
    plotter.reset_camera_clipping_range()
    plotter.render()
    img = plotter.screenshot(return_img=True)[:, :, :3]
    plotter.close()
    return img


def make_sagittal_seg_tile(ct_img: sitk.Image, mask_img: sitk.Image) -> np.ndarray:
    """Step 1 tile: Sagittal CT slice with highlighted red segmented vertebra."""
    ct_arr = sitk.GetArrayFromImage(ct_img)
    mk_arr = sitk.GetArrayFromImage(mask_img) > 0
    coords = np.argwhere(mk_arr)
    z_c, y_c, x_c = coords.mean(axis=0).astype(int)

    # Crop sagittal slice around the vertebra
    z0, z1 = max(0, z_c - 85), min(ct_arr.shape[0], z_c + 85)
    y0, y1 = max(0, y_c - 85), min(ct_arr.shape[1], y_c + 85)
    ct_sl = np.clip((ct_arr[z0:z1, y0:y1, x_c] + 200.0) / 1400.0, 0.0, 1.0)
    mk_sl = mk_arr[z0:z1, y0:y1, x_c]

    rgb = np.stack([ct_sl, ct_sl, ct_sl], axis=-1)
    # Highlight segmented vertebra in translucent red
    rgb[mk_sl, 0] = np.clip(rgb[mk_sl, 0] * 0.5 + 0.55, 0, 1)
    rgb[mk_sl, 1] *= 0.45
    rgb[mk_sl, 2] *= 0.45
    return (np.flipud(rgb) * 255).astype(np.uint8)


def make_axial_bmd_tile(
    ct_img: sitk.Image,
    mask_img: sitk.Image,
    opt_plan: v3.V3Candidate,
) -> np.ndarray:
    """Step 7 tile: Axial CT slice colored by bone HU heatmap + optimal screw path."""
    ct_arr = sitk.GetArrayFromImage(ct_img)
    mk_arr = sitk.GetArrayFromImage(mask_img) > 0

    # Find axial slice closest to screw midpoint
    mid_lps = 0.5 * (opt_plan.entry_lps + opt_plan.tip_lps)
    mid_idx = ct_img.TransformPhysicalPointToIndex(mid_lps.tolist())
    zi = int(np.clip(mid_idx[2], 0, ct_arr.shape[0] - 1))

    coords = np.argwhere(mk_arr)
    y0, y1 = max(0, coords[:, 1].min() - 12), min(ct_arr.shape[1], coords[:, 1].max() + 12)
    x0, x1 = max(0, coords[:, 2].min() - 12), min(ct_arr.shape[2], coords[:, 2].max() + 12)

    ct_sl = ct_arr[zi, y0:y1, x0:x1]
    mk_sl = mk_arr[zi, y0:y1, x0:x1]

    # Map HU inside vertebra to hot/plasma-like bone density colormap on white background
    cmap = plt.get_cmap("hot_r")
    norm_hu = np.clip(ct_sl / 900.0, 0.0, 1.0)
    colored = cmap(norm_hu)[:, :, :3]
    canvas = np.ones_like(colored)
    canvas[mk_sl] = colored[mk_sl]

    # Render with screw overlay using matplotlib into buffer
    e_idx = ct_img.TransformPhysicalPointToContinuousIndex(opt_plan.entry_lps.tolist())
    t_idx = ct_img.TransformPhysicalPointToContinuousIndex(opt_plan.tip_lps.tolist())

    fig, ax = plt.subplots(figsize=(4.2, 3.3), dpi=160, facecolor="white")
    ax.imshow(canvas, origin="upper")
    ax.plot(
        [e_idx[0] - x0, t_idx[0] - x0],
        [e_idx[1] - y0, t_idx[1] - y0],
        color="#2ECC71",
        linewidth=4.2,
        solid_capstyle="round",
    )
    ax.plot(
        [e_idx[0] - x0, t_idx[0] - x0],
        [e_idx[1] - y0, t_idx[1] - y0],
        color="#145A32",
        linewidth=1.2,
        linestyle="--",
    )
    ax.scatter([e_idx[0] - x0], [e_idx[1] - y0], s=65, color="#E74C3C", edgecolors="black", zorder=5)
    ax.axis("off")
    fig.tight_layout(pad=0.05)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return buf


def color_vertebra_subregions(
    mesh: pv.PolyData,
    body_center: np.ndarray,
    isthmus_l: np.ndarray,
    isthmus_r: np.ndarray,
    ez: np.ndarray,
) -> pv.PolyData:
    """Assign clean anatomical subregion IDs matching Götschi Fig. 1 Step 2."""
    colored = mesh.copy().compute_normals(point_normals=True, cell_normals=False)
    pts = np.asarray(colored.points)
    normals = np.asarray(colored.point_normals)
    rel = pts - body_center
    y_rel = rel[:, 1]
    z_rel = rel @ ez
    x_rel = rel[:, 0]
    nz_dot = normals @ ez

    # 1: Vertebral body (light gray)
    # 2: Superior endplate (solid bright green)
    # 3: Pedicles (blue)
    # 4: Superior articular processes (red)
    # 5: Lamina / inferior processes (purple)
    # 6: Transverse processes (cyan)
    # 7: Spinous process (white/ivory)
    labels = np.ones(len(pts), dtype=np.int32)

    body_mask = (y_rel < 14.0) & (np.abs(x_rel) < 22.0)
    z_top = np.percentile(z_rel[body_mask], 82)
    labels[body_mask & (z_rel >= z_top) & (nz_dot > 0.45)] = 2

    # Posterior arch base
    labels[y_rel >= 24.0] = 5
    # Superior articular processes (cranial posterior)
    labels[(y_rel >= 18.0) & (y_rel <= 34.0) & (z_rel > 4.0) & (np.abs(x_rel) >= 8.0) & (np.abs(x_rel) <= 22.0)] = 4
    # Pedicle bridges
    d_l = np.linalg.norm(pts - isthmus_l, axis=1)
    d_r = np.linalg.norm(pts - isthmus_r, axis=1)
    labels[(y_rel >= 12.0) & (y_rel < 26.0) & ((d_l < 11.5) | (d_r < 11.5))] = 3
    # Transverse processes (lateral wings)
    labels[(y_rel >= 14.0) & (np.abs(x_rel) > 21.0)] = 6
    # Spinous process (posterior midline)
    labels[(y_rel >= 33.0) & (np.abs(x_rel) <= 9.0)] = 7

    colored["subregion"] = labels
    return colored


def build_real_subregion_meshes(
    sub_path: Path, mask_path: Path
) -> list[tuple[pv.PolyData, str]]:
    """Extract real 7-class Spine_Subregions surface meshes masked to this vertebra."""
    from skimage.measure import marching_cubes

    sub_img = sitk.ReadImage(str(sub_path))
    mask_img = sitk.ReadImage(str(mask_path))
    mask_res = sitk.Resample(
        mask_img, sub_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8
    )
    sub_arr = sitk.GetArrayFromImage(sub_img)
    mk_arr = sitk.GetArrayFromImage(mask_res) > 0
    sub_arr = np.where(mk_arr, sub_arr, 0)

    spacing = sub_img.GetSpacing()
    origin = np.array(sub_img.GetOrigin(), dtype=np.float64)
    direction = np.array(sub_img.GetDirection(), dtype=np.float64).reshape(3, 3)

    # 1: Body, 2: Pedicles, 3: Lamina, 4: Spinous, 5: Transverse, 6: SAP, 7: IAP
    palette = {
        1: "#CFD8DC",  # Body
        2: "#2980B9",  # Pedicles
        3: "#8E44AD",  # Lamina
        4: "#F39C12",  # Spinous
        5: "#16A085",  # Transverse
        6: "#E74C3C",  # Superior Articular Process (SAP)
        7: "#2ECC71",  # Inferior Articular Process (IAP)
    }
    meshes: list[tuple[pv.PolyData, str]] = []
    for cls_id, color in palette.items():
        binary = (sub_arr == cls_id).astype(np.float32)
        if binary.sum() < 15:
            continue
        verts_zyx, faces, _, _ = marching_cubes(binary, level=0.5)
        verts_xyz = verts_zyx[:, ::-1] * np.array(spacing)
        pts_lps = (verts_xyz @ direction.T) + origin
        pv_faces = np.hstack([np.full((len(faces), 1), 3), faces]).ravel()
        m = pv.PolyData(pts_lps, pv_faces).smooth(n_iter=20, relaxation_factor=0.1)
        meshes.append((m, color))
    return meshes


def build_fig1_workflow(
    ct_img: sitk.Image,
    mask_img: sitk.Image,
    mask_path: Path,
    vert_mesh: pv.PolyData,
    body_center: np.ndarray,
    isthmus_l: np.ndarray,
    isthmus_r: np.ndarray,
    ez: np.ndarray,
    tt_pool_l: list[v3.V3Candidate],
    opt_tt_l: v3.V3Candidate,
    out_png: Path,
    subregion_path: Path | None = None,
) -> None:
    """Assemble Götschi-style 8-step workflow schematic (2 rows x 4 columns with arrows)."""
    center = np.asarray(vert_mesh.center, dtype=np.float64)

    def set_cam(
        pl: pv.Plotter,
        az: float = -65,
        el: float = 14,
        dist: float = 205.0,
        focal_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ):
        focal = center + np.array(focal_offset, dtype=np.float64)
        az_r, el_r = np.deg2rad(az), np.deg2rad(el)
        pos = focal + np.array(
            [dist * np.cos(el_r) * np.sin(az_r), dist * np.cos(el_r) * np.cos(az_r), dist * np.sin(el_r)]
        )
        pl.camera_position = [pos.tolist(), focal.tolist(), [0, 0, 1]]

    # Step 1: Sagittal CT segmentation
    t1 = make_sagittal_seg_tile(ct_img, mask_img)

    # Step 2: Real 7-class Spine_Subregions segmentation (or fallback to geometric zoning)
    if subregion_path is not None and subregion_path.exists():
        sub_meshes = build_real_subregion_meshes(subregion_path, mask_path)
        def draw_sub(pl):
            for sm, col in sub_meshes:
                pl.add_mesh(sm, color=col, smooth_shading=True, specular=0.15)
            set_cam(pl, az=-130, el=26, dist=205)
        t2 = render_pv_offscreen(draw_sub)
    else:
        sub_mesh = color_vertebra_subregions(vert_mesh, body_center, isthmus_l, isthmus_r, ez)
        from matplotlib.colors import ListedColormap
        sub_cmap = ListedColormap(["#CFD8DC", "#2ECC71", "#2980B9", "#E74C3C", "#8E44AD", "#00BCD4", "#F5F7F9"])
        t2 = render_pv_offscreen(
            lambda pl: (
                pl.add_mesh(sub_mesh, scalars="subregion", cmap=sub_cmap, clim=[1, 7],
                            smooth_shading=True, show_scalar_bar=False),
                set_cam(pl, az=-130, el=26, dist=205),
            )
        )

    # Step 3: Entry & pedicle regions (full vertebra visible, generous margin)
    entry_pts = np.array([c.entry_lps for c in tt_pool_l])
    entry_cloud = pv.PolyData(entry_pts)
    ped_disc = pv.Disc(center=isthmus_l, inner=0.0, outer=9.5, normal=(0, 1, 0))
    t3 = render_pv_offscreen(
        lambda pl: (
            pl.add_mesh(vert_mesh, color="#CFD8DC", opacity=0.72, smooth_shading=True),
            pl.add_mesh(entry_cloud, color="#2980B9", point_size=8, render_points_as_spheres=True),
            pl.add_mesh(ped_disc, color="#C0392B", opacity=0.80),
            set_cam(pl, az=-85, el=12, dist=200),
        )
    )

    # Step 4: Trajectory control point set (full vertebra including transverse processes)
    ped_pts = []
    for dx in np.linspace(-3, 3, 4):
        for dz in np.linspace(-4, 4, 5):
            ped_pts.append(isthmus_l + np.array([dx, 0.0, dz]))
    t4 = render_pv_offscreen(
        lambda pl: (
            pl.add_mesh(vert_mesh, color="#DCE3EA", opacity=0.38, smooth_shading=True),
            pl.add_mesh(pv.PolyData(entry_pts), color="#2C3E50", point_size=7, render_points_as_spheres=True),
            pl.add_mesh(pv.PolyData(np.array(ped_pts)), color="#C0392B", point_size=6, render_points_as_spheres=True),
            set_cam(pl, az=-25, el=12, dist=210),
        )
    )

    # Step 5: Generate all possible trajectories (bundle of screws/lines)
    sample_cands = tt_pool_l[:: max(1, len(tt_pool_l) // 18)]
    def draw_bundle(pl):
        pl.add_mesh(vert_mesh, color="#DCE3EA", opacity=0.42, smooth_shading=True)
        for c in sample_cands:
            line = pv.Line(c.entry_lps, c.tip_lps).tube(radius=1.3)
            pl.add_mesh(line, color="#34495E", opacity=0.45, smooth_shading=True)
        set_cam(pl, az=-85, el=10, dist=200)
    t5 = render_pv_offscreen(draw_bundle)

    # Step 6: Apply constraints (Potential red envelope vs Valid blue safe corridor)
    def draw_constraints(pl):
        pl.add_mesh(vert_mesh, color="#DCE3EA", opacity=0.45, smooth_shading=True)
        pot_cone = pv.Cylinder(
            center=0.5 * (opt_tt_l.entry_lps + opt_tt_l.tip_lps),
            direction=opt_tt_l.direction_lps,
            radius=opt_tt_l.diameter_mm * 0.95,
            height=opt_tt_l.length_mm,
        )
        pl.add_mesh(pot_cone, color="#E74C3C", opacity=0.30, smooth_shading=True)
        for c in sample_cands[:10]:
            pl.add_mesh(pv.Line(c.entry_lps, c.tip_lps).tube(radius=1.8), color="#5DADE2", opacity=0.55)
        # Shift focal point slightly downward (-4 mm Z) so vertebra sits cleanly above legend
        set_cam(pl, az=-85, el=10, dist=215, focal_offset=(0.0, 0.0, -5.0))
    t6 = render_pv_offscreen(draw_constraints)

    # Step 7: Compute bone density scores (axial CT HU heatmap)
    t7 = make_axial_bmd_tile(ct_img, mask_img, opt_tt_l)

    # Step 8: Identify best trajectory (final threaded screw)
    best_screw = v2.build_screw_mesh(opt_tt_l, ct_img=None)
    t8 = render_pv_offscreen(
        lambda pl: (
            pl.add_mesh(vert_mesh, color="#CFD8DC", opacity=0.48, smooth_shading=True),
            pl.add_mesh(best_screw, color="#2980B9", metallic=0.35, roughness=0.3, smooth_shading=True),
            set_cam(pl, az=-85, el=10, dist=200),
        )
    )

    # Assemble 2x4 schematic matching Götschi Fig. 1 layout (snake flow: 1->2->3->4, 4->5, 5<-6<-7<-8)
    # Row 0: [1, 2, 3, 4], Row 1: [8, 7, 6, 5]
    titles = [
        ("1. Segment vertebra", t1),
        ("2. Anatomical zoning", t2),
        ("3. Identify entry/pedicle", t3),
        ("4. Control point grid", t4),
        ("8. Identify best trajectory", t8),
        ("7. Compute BMD scores", t7),
        ("6. Apply safety constraints", t6),
        ("5. Generate candidate paths", t5),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.6), dpi=220, facecolor="white")
    plt.subplots_adjust(wspace=0.22, hspace=0.28, left=0.03, right=0.97, top=0.91, bottom=0.05)

    for idx, (title, img) in enumerate(titles):
        r, c = divmod(idx, 4)
        ax = axes[r, c]
        ax.imshow(img)
        ax.set_title(title, fontsize=10.5, fontweight="bold", loc="left", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#2C3E50")
            sp.set_linewidth(1.4)

    # Add explicit Potential (red) vs Valid (blue) legend inside Step 6 (axes[1, 2])
    leg_handles = [
        patches.Patch(facecolor="#E74C3C", edgecolor="#922B21", alpha=0.55, label="Potential (excluded)"),
        patches.Patch(facecolor="#5DADE2", edgecolor="#1F618D", alpha=0.75, label="Valid safe region"),
    ]
    axes[1, 2].legend(
        handles=leg_handles,
        loc="lower center",
        ncol=2,
        fontsize=7.2,
        frameon=True,
        facecolor="white",
        edgecolor="#BDC3C7",
        handlelength=1.1,
        columnspacing=0.8,
    )

    # Draw snake workflow arrows between boxes in figure coordinates
    def add_arrow(ax_from, ax_to, direction: str):
        b1, b2 = ax_from.get_position(), ax_to.get_position()
        if direction == "right":
            p1, p2 = (b1.x1 + 0.006, 0.5 * (b1.y0 + b1.y1)), (b2.x0 - 0.006, 0.5 * (b2.y0 + b2.y1))
        elif direction == "left":
            p1, p2 = (b1.x0 - 0.006, 0.5 * (b1.y0 + b1.y1)), (b2.x1 + 0.006, 0.5 * (b2.y0 + b2.y1))
        else:  # down
            p1, p2 = (0.5 * (b1.x0 + b1.x1), b1.y0 - 0.008), (0.5 * (b2.x0 + b2.x1), b2.y1 + 0.042)
        arr = patches.FancyArrowPatch(
            p1, p2, transform=fig.transFigure, arrowstyle="-|>",
            mutation_scale=18, linewidth=2.4, color="#1A1A1A"
        )
        fig.patches.append(arr)

    add_arrow(axes[0, 0], axes[0, 1], "right")
    add_arrow(axes[0, 1], axes[0, 2], "right")
    add_arrow(axes[0, 2], axes[0, 3], "right")
    add_arrow(axes[0, 3], axes[1, 3], "down")
    add_arrow(axes[1, 3], axes[1, 2], "left")
    add_arrow(axes[1, 2], axes[1, 1], "left")
    add_arrow(axes[1, 1], axes[1, 0], "left")

    fig.suptitle(
        "Fig. 1 Automated BMD-Aware Pedicle Screw Planning Workflow (Reproduced on VerSe sub-verse815 L4)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def build_fig2_matrix(
    vert_mesh: pv.PolyData,
    plans_4: list[tuple[str, str, v3.V3Candidate, str]],
    out_png: Path,
) -> None:
    """Assemble Götschi-style Fig. 2: 4 Columns (TT Std/BDO, CBT Std/BDO) x 3 Views (PA, Lat, Axial)."""
    center = np.asarray(vert_mesh.center, dtype=np.float64)
    views = [
        ("Posterior (PA)", lambda pl: _cam(pl, center, az=0, el=5, dist=185)),
        ("Lateral (Sagittal)", lambda pl: _cam(pl, center, az=-90, el=0, dist=185)),
        ("Axial (Superior)", lambda pl: _cam_axial(pl, center, dist=185)),
    ]

    fig, axes = plt.subplots(3, 4, figsize=(15.0, 10.6), dpi=220, facecolor="white")
    plt.subplots_adjust(wspace=0.05, hspace=0.06, left=0.05, right=0.98, top=0.87, bottom=0.07)

    for col, (group_title, sub_title, plan, color) in enumerate(plans_4):
        screw_mesh = v2.build_screw_mesh(plan, ct_img=None)
        for row, (v_label, cam_fn) in enumerate(views):
            img = render_pv_offscreen(
                lambda pl, sm=screw_mesh, c=color, cf=cam_fn: (
                    pl.add_mesh(vert_mesh, color="#C8D0D8", opacity=0.45, smooth_shading=True, specular=0.15),
                    pl.add_mesh(sm, color=c, metallic=0.25, roughness=0.35, smooth_shading=True),
                    cf(pl),
                ),
                window_size=(640, 520),
            )
            ax = axes[row, col]
            ax.imshow(img)
            ax.axis("off")
            if row == 0:
                ax.set_title(sub_title, fontsize=11, pad=6, fontweight="bold",
                             color="#1F618D" if color == "#2E86C1" else "#922B21")
            if col == 0:
                ax.text(-0.08, 0.5, v_label, transform=ax.transAxes, rotation=90,
                        va="center", ha="center", fontsize=10.5, fontweight="bold", color="#333333")
            if row == 2:
                ax.text(
                    0.5, -0.09,
                    f"Ø{plan.diameter_mm}×{int(plan.length_mm)}mm | Mean {plan.mean_hu:.0f} HU\nIntegral {plan.integral_hu:.0f} HU·mm",
                    transform=ax.transAxes, ha="center", va="top", fontsize=9, color="#222222",
                )

    # Group headers spanning columns (0,1) and (2,3)
    fig.text(0.28, 0.93, "Traditional Trajectory (TT)", ha="center", fontsize=13.5, fontweight="bold")
    fig.text(0.75, 0.93, "Cortical Bone Trajectory (CBT)", ha="center", fontsize=13.5, fontweight="bold")
    # Vertical separator line between TT and CBT
    line = plt.Line2D([0.515, 0.515], [0.06, 0.95], transform=fig.transFigure, color="#7F8C8D", linewidth=1.2)
    fig.add_artist(line)

    fig.suptitle(
        "Fig. 2 Clinical Standard (Blue) vs. Bone Density-Optimized (Red) Screw Plans — VerSe sub-verse815 L4",
        fontsize=12,
        y=0.98,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def _cam(pl: pv.Plotter, center: np.ndarray, az: float, el: float, dist: float):
    az_r, el_r = np.deg2rad(az), np.deg2rad(el)
    pos = center + np.array(
        [dist * np.cos(el_r) * np.sin(az_r), dist * np.cos(el_r) * np.cos(az_r), dist * np.sin(el_r)]
    )
    pl.camera_position = [pos.tolist(), center.tolist(), [0, 0, 1]]


def _cam_axial(pl: pv.Plotter, center: np.ndarray, dist: float):
    # Top-down superior view with posterior at bottom (classic radiological axial view)
    pos = center + np.array([0.0, 0.0, dist])
    pl.camera_position = [pos.tolist(), center.tolist(), [0, -1, 0]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Götschi 2026 Fig. 1 & Fig. 2.")
    parser.add_argument("--ct_path", type=Path, required=True)
    parser.add_argument("--mask_path", type=Path, required=True)
    parser.add_argument("--vertebra", type=str, default="L4")
    parser.add_argument("--out_fig1", type=Path, required=True)
    parser.add_argument("--out_fig2", type=Path, required=True)
    parser.add_argument("--subregion_path", type=Path, default=None)
    args = parser.parse_args()

    ct_img = sitk.ReadImage(str(args.ct_path))
    ct_cache = v3.CTVolumeCache.from_sitk(ct_img)
    mask_img = sitk.ReadImage(str(args.mask_path))
    iso_spacing = 0.5

    iso_mask = v2.resample_mask_isotropic(mask_img, iso_spacing=iso_spacing)
    mask_zyx = sitk.GetArrayFromImage(iso_mask) > 0
    edt_zyx = distance_transform_edt(mask_zyx) * iso_spacing
    origin_xyz = np.array(iso_mask.GetOrigin(), dtype=np.float64)

    isthmus_l, _, _, body_center = v2.find_pedicle_corridor(mask_zyx, edt_zyx, origin_xyz, iso_spacing, "Left")
    isthmus_r, _, _, _ = v2.find_pedicle_corridor(mask_zyx, edt_zyx, origin_xyz, iso_spacing, "Right")
    endplate_n = v2.fit_superior_endplate_normal(mask_zyx, body_center, origin_xyz, iso_spacing)
    _, _, ez = v3.build_canonical_frame(endplate_n)
    vert_mesh = v2.mask_to_mesh(args.mask_path)

    # Generate Left-side TT and CBT candidate pools
    tt_pool = v3.generate_v3_pool(args.vertebra, "Left", "TT", mask_zyx, edt_zyx, origin_xyz, iso_spacing, ct_cache)
    cbt_pool = v3.generate_v3_pool(args.vertebra, "Left", "CBT", mask_zyx, edt_zyx, origin_xyz, iso_spacing, ct_cache)

    # Clinical Standard vs Bone Density-Optimized for BOTH TT and CBT
    tt_std = max(tt_pool, key=lambda c: (c.min_clearance_mm, -c.endplate_tilt_deg))
    tt_bdo = max(tt_pool, key=lambda c: c.integral_hu)

    cbt_std = max(cbt_pool, key=lambda c: (c.min_clearance_mm, -abs(c.sag_deg - 20.0)))
    cbt_bdo = max(cbt_pool, key=lambda c: c.integral_hu)

    print(f"TT  Standard: len={tt_std.length_mm}mm, mean={tt_std.mean_hu:.1f} HU, int={tt_std.integral_hu:.0f}")
    print(f"TT  BDO     : len={tt_bdo.length_mm}mm, mean={tt_bdo.mean_hu:.1f} HU, int={tt_bdo.integral_hu:.0f} (+{(tt_bdo.integral_hu/tt_std.integral_hu-1)*100:.1f}%)")
    print(f"CBT Standard: len={cbt_std.length_mm}mm, mean={cbt_std.mean_hu:.1f} HU, int={cbt_std.integral_hu:.0f}")
    print(f"CBT BDO     : len={cbt_bdo.length_mm}mm, mean={cbt_bdo.mean_hu:.1f} HU, int={cbt_bdo.integral_hu:.0f} (+{(cbt_bdo.integral_hu/cbt_std.integral_hu-1)*100:.1f}%)")

    build_fig1_workflow(
        ct_img, mask_img, args.mask_path, vert_mesh, body_center, isthmus_l, isthmus_r, ez,
        tt_pool, tt_bdo, args.out_fig1, subregion_path=args.subregion_path,
    )
    print(f"[OK] Saved Fig. 1 workflow -> {args.out_fig1.resolve()}")

    plans_4 = [
        ("Traditional Trajectory", "Clinical Standard", tt_std, "#2E86C1"),
        ("Traditional Trajectory", "Bone density-optimized", tt_bdo, "#C0392B"),
        ("Cortical Bone Trajectory", "Clinical Standard", cbt_std, "#2E86C1"),
        ("Cortical Bone Trajectory", "Bone density-optimized", cbt_bdo, "#C0392B"),
    ]
    build_fig2_matrix(vert_mesh, plans_4, args.out_fig2)
    print(f"[OK] Saved Fig. 2 matrix -> {args.out_fig2.resolve()}")


if __name__ == "__main__":
    main()
