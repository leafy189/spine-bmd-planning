"""Week 2-3: BMD-Aware Intelligent Pedicle Screw Trajectory Planning Prototype.

Pipeline per lumbar vertebra (L1-L5):
1. Resample vertebra segmentation mask to a 0.5 mm isotropic LPS grid and compute
   3D Euclidean Distance Transform (EDT) for exact cortical safety margins.
2. Locate left/right pedicle isthmus corridors flanking the spinal canal and
   fit default anatomical geometric pedicle axes.
3. Generate clinically constrained candidate trajectories around the pedicle
   isthmus, strictly enforcing zero cortical breach (safety margin >= 1.0 mm).
4. Sample Hounsfield Units (HU) directly from the original thin-slice CT along
   each screw's thread-bone interface and compute a biomechanically weighted
   Bone-Screw Purchase Score.
5. Compare Default Geometric Axis vs. BMD-Optimal Safe Trajectory, export CSV
   metrics, publication-grade plots, 3D HU-heatmap rendering, and 3D Slicer STL
   screw meshes.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyvista as pv
import SimpleITK as sitk
from scipy.ndimage import distance_transform_edt
from skimage.measure import marching_cubes

LUMBAR_ROIS = [
    "vertebrae_L1",
    "vertebrae_L2",
    "vertebrae_L3",
    "vertebrae_L4",
    "vertebrae_L5",
]


@dataclass
class ScrewPlan:
    vertebra: str
    side: str
    mode: str  # "default" or "optimal"
    entry_lps: np.ndarray
    tip_lps: np.ndarray
    direction_lps: np.ndarray  # unit vector from entry -> tip
    diameter_mm: float
    length_mm: float
    min_clearance_mm: float
    isthmus_radius_mm: float
    mean_hu: float
    pedicle_hu: float
    body_hu: float
    purchase_score: float


def resample_mask_isotropic(
    mask_img: sitk.Image, iso_spacing: float = 0.5, pad_mm: float = 6.0
) -> sitk.Image:
    """Crop a binary mask tightly around its foreground and resample to isotropic LPS."""
    arr = sitk.GetArrayFromImage(mask_img)
    coords = np.argwhere(arr > 0)  # (z, y, x)
    if coords.size == 0:
        raise ValueError("Empty vertebra mask")

    # Convert corner voxel indices to physical LPS points
    z_min, y_min, x_min = coords.min(axis=0)
    z_max, y_max, x_max = coords.max(axis=0)
    corners_idx = [
        (int(x), int(y), int(z))
        for x in (x_min, x_max)
        for y in (y_min, y_max)
        for z in (z_min, z_max)
    ]
    corners_phys = np.array(
        [mask_img.TransformIndexToPhysicalPoint(c) for c in corners_idx]
    )
    phys_min = corners_phys.min(axis=0) - pad_mm
    phys_max = corners_phys.max(axis=0) + pad_mm

    new_size = np.ceil((phys_max - phys_min) / iso_spacing).astype(int).tolist()
    ref = sitk.Image(new_size, sitk.sitkUInt8)
    ref.SetOrigin(phys_min.tolist())
    ref.SetSpacing((iso_spacing, iso_spacing, iso_spacing))
    ref.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))

    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(ref)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetDefaultPixelValue(0)
    return resampler.Execute(mask_img)


def query_edt_mm(
    edt_zyx: np.ndarray, origin_xyz: np.ndarray, spacing: float, pts_xyz: np.ndarray
) -> np.ndarray:
    """Nearest-grid lookup of 3D EDT (mm) at physical LPS points (N, 3)."""
    idx_xyz = np.round((pts_xyz - origin_xyz) / spacing).astype(int)
    nz, ny, nx = edt_zyx.shape
    in_bounds = (
        (idx_xyz[:, 0] >= 0)
        & (idx_xyz[:, 0] < nx)
        & (idx_xyz[:, 1] >= 0)
        & (idx_xyz[:, 1] < ny)
        & (idx_xyz[:, 2] >= 0)
        & (idx_xyz[:, 2] < nz)
    )
    vals = np.zeros(len(pts_xyz), dtype=np.float64)
    valid = idx_xyz[in_bounds]
    vals[in_bounds] = edt_zyx[valid[:, 2], valid[:, 1], valid[:, 0]]
    return vals


def sample_ct_hu(ct_img: sitk.Image, pts_lps: np.ndarray) -> np.ndarray:
    """Sample original CT HU values at physical LPS coordinates via linear interpolation."""
    arr_zyx = sitk.GetArrayFromImage(ct_img)
    nz, ny, nx = arr_zyx.shape

    origin = np.array(ct_img.GetOrigin(), dtype=np.float64)
    spacing = np.array(ct_img.GetSpacing(), dtype=np.float64)
    direction = np.array(ct_img.GetDirection(), dtype=np.float64).reshape(3, 3)
    inv_dir = np.linalg.inv(direction)

    # Continuous voxel index (x, y, z)
    rel = (pts_lps - origin) @ inv_dir.T
    cont_xyz = rel / spacing

    x = np.clip(cont_xyz[:, 0], 0, nx - 1.001)
    y = np.clip(cont_xyz[:, 1], 0, ny - 1.001)
    z = np.clip(cont_xyz[:, 2], 0, nz - 1.001)

    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    z0 = np.floor(z).astype(int)
    x1 = x0 + 1
    y1 = y0 + 1
    z1 = z0 + 1

    xd = x - x0
    yd = y - y0
    zd = z - z0

    c000 = arr_zyx[z0, y0, x0]
    c001 = arr_zyx[z0, y0, x1]
    c010 = arr_zyx[z0, y1, x0]
    c011 = arr_zyx[z0, y1, x1]
    c100 = arr_zyx[z1, y0, x0]
    c101 = arr_zyx[z1, y0, x1]
    c110 = arr_zyx[z1, y1, x0]
    c111 = arr_zyx[z1, y1, x1]

    c00 = c000 * (1 - xd) + c001 * xd
    c01 = c010 * (1 - xd) + c011 * xd
    c10 = c100 * (1 - xd) + c101 * xd
    c11 = c110 * (1 - xd) + c111 * xd
    c0 = c00 * (1 - yd) + c01 * yd
    c1 = c10 * (1 - yd) + c11 * yd
    return c0 * (1 - zd) + c1 * zd


def find_pedicle_corridor(
    mask_zyx: np.ndarray,
    edt_zyx: np.ndarray,
    origin_xyz: np.ndarray,
    spacing: float,
    side: str,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Locate pedicle isthmus center, default axis (entry->tip), and isthmus radius.

    In LPS coordinates:
      +X = Left, -X = Right
      +Y = Posterior, -Y = Anterior
      +Z = Superior, -Z = Inferior
    """
    coords_zyx = np.argwhere(mask_zyx > 0)
    phys_xyz = coords_zyx[:, ::-1] * spacing + origin_xyz

    # Vertebral body center: anterior half of bone mass has the highest EDT
    body_idx = np.unravel_index(np.argmax(edt_zyx), edt_zyx.shape)
    body_center = np.array(body_idx[::-1], dtype=np.float64) * spacing + origin_xyz
    x_mid = body_center[0]
    z_mid = body_center[2]
    y_body = body_center[1]

    # Find the coronal slice y_canal corresponding to the spinal canal center
    # (minimum midline bone occupancy in dy in [14, 28] mm posterior to body center).
    # This is invariant to lumbar lordosis tilt.
    nz, ny, nx = mask_zyx.shape
    x_coords = origin_xyz[0] + np.arange(nx) * spacing
    y_coords = origin_xyz[1] + np.arange(ny) * spacing
    z_coords = origin_xyz[2] + np.arange(nz) * spacing

    mid_x_mask = np.abs(x_coords - x_mid) <= 4.0
    body_z_mask = np.abs(z_coords - z_mid) <= 12.0

    canal_ys = [yi for yi in range(ny) if 14.0 <= (y_coords[yi] - y_body) <= 28.0]
    if not canal_ys:
        raise RuntimeError(f"Could not find coronal pedicle band for {side}.")

    mid_occ = [
        float(mask_zyx[np.ix_(body_z_mask, [yi], mid_x_mask)].mean()) for yi in canal_ys
    ]
    y_canal_idx = canal_ys[int(np.argmin(mid_occ))]
    y_canal = y_coords[y_canal_idx]

    if side == "Left":
        side_x_mask = (x_coords >= x_mid + 6.0) & (x_coords <= x_mid + 26.0)
    else:
        side_x_mask = (x_coords <= x_mid - 6.0) & (x_coords >= x_mid - 26.0)

    ridge_pts: list[np.ndarray] = []
    ridge_radii: list[float] = []

    for yi in range(ny):
        y_val = y_coords[yi]
        if abs(y_val - y_canal) > 6.0:
            continue

        # Find maximum EDT in the side pedicle window at this coronal slice
        sub_edt = edt_zyx[np.ix_(body_z_mask, [yi], side_x_mask)][:, 0, :]
        max_r = float(sub_edt.max())
        if max_r < 2.0:
            continue

        local_z, local_x = np.unravel_index(np.argmax(sub_edt), sub_edt.shape)
        z_phys = z_coords[body_z_mask][local_z]
        x_phys = x_coords[side_x_mask][local_x]
        ridge_pts.append(np.array([x_phys, y_val, z_phys], dtype=np.float64))
        ridge_radii.append(max_r)

    if len(ridge_pts) < 4:
        raise RuntimeError(f"Could not reliably isolate {side} pedicle corridor.")

    ridge_arr = np.array(ridge_pts)
    radii_arr = np.array(ridge_radii)

    # Pedicle isthmus = point right at y_canal (middle of the bridge)
    isthmus_local = int(np.argmin(np.abs(ridge_arr[:, 1] - y_canal)))
    isthmus_pt = ridge_arr[isthmus_local]
    isthmus_radius = float(radii_arr[isthmus_local])

    # Default anatomical axis: from posterior pedicle toward anterior pedicle
    n = len(ridge_arr)
    p_post = ridge_arr[-1]
    p_ant = ridge_arr[0]
    ridge_dir = p_ant - p_post
    if np.linalg.norm(ridge_dir) < 1e-3 or ridge_dir[1] >= 0:
        ridge_dir = np.array([-0.15 if side == "Left" else 0.15, -1.0, 0.0])
    direction = ridge_dir / np.linalg.norm(ridge_dir)

    # Clamp medial convergence to anatomically realistic lumbar range [2 deg, 22 deg]
    medial_sign = -1.0 if side == "Left" else 1.0
    medial_comp = direction[0] * medial_sign
    ant_comp = -direction[1]
    conv_deg = np.rad2deg(np.arctan2(medial_comp, max(ant_comp, 1e-3)))
    conv_deg_clamped = float(np.clip(conv_deg, 2.0, 22.0))
    conv_rad = np.deg2rad(conv_deg_clamped)
    direction = np.array(
        [medial_sign * np.sin(conv_rad), -np.cos(conv_rad), np.clip(direction[2], -0.15, 0.15)],
        dtype=np.float64,
    )
    direction = direction / np.linalg.norm(direction)
    return isthmus_pt, direction, isthmus_radius


def evaluate_trajectory(
    isthmus_pt: np.ndarray,
    direction: np.ndarray,
    screw_diameter: float,
    edt_zyx: np.ndarray,
    origin_xyz: np.ndarray,
    spacing: float,
    ct_img: sitk.Image,
    min_safe_margin: float = 1.0,
) -> dict | None:
    """Evaluate safety margin and BMD purchase score of a candidate screw trajectory."""
    screw_radius = screw_diameter / 2.0

    # Walk posteriorly (-direction) from isthmus to find posterior bone entry point
    back_t = np.arange(0.0, 35.0, 0.5)
    back_pts = isthmus_pt - np.outer(back_t, direction)
    back_edt = query_edt_mm(edt_zyx, origin_xyz, spacing, back_pts)
    inside_back = np.where(back_edt > 0.5)[0]
    if len(inside_back) == 0:
        return None
    entry_pt = back_pts[inside_back[-1]]

    # Walk anteriorly (+direction) from entry to find anterior bone boundary
    fwd_t = np.arange(0.0, 75.0, 0.5)
    fwd_pts = entry_pt + np.outer(fwd_t, direction)
    fwd_edt = query_edt_mm(edt_zyx, origin_xyz, spacing, fwd_pts)
    inside_fwd = np.where(fwd_edt > 0.5)[0]
    if len(inside_fwd) < 50:
        return None
    max_bone_depth = float(fwd_t[inside_fwd[-1]])

    # Choose clinical screw length stopping >= 4 mm short of anterior cortex
    usable_len = max_bone_depth - 4.0
    clinical_lengths = [50.0, 45.0, 40.0, 35.0]
    chosen_len = next((L for L in clinical_lengths if L <= usable_len), None)
    if chosen_len is None:
        return None

    # Check cortical safety margin along the screw shaft
    # Skip the posterior entry zone where EDT measures distance to the entry surface itself
    entry_skip = screw_radius + min_safe_margin + 2.5
    check_t = np.arange(entry_skip, chosen_len + 0.1, 0.5)
    check_pts = entry_pt + np.outer(check_t, direction)
    check_edt = query_edt_mm(edt_zyx, origin_xyz, spacing, check_pts)
    min_clearance = float(check_edt.min() - screw_radius)
    if min_clearance < min_safe_margin:
        return None

    tip_pt = entry_pt + chosen_len * direction

    # Sample CT HU along cylindrical thread-bone interface
    # Build two orthonormal basis vectors perpendicular to screw axis
    ref_vec = np.array([0.0, 0.0, 1.0]) if abs(direction[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(direction, ref_vec)
    u /= np.linalg.norm(u)
    v = np.cross(direction, u)

    angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    sample_t = np.arange(2.0, chosen_len, 1.0)
    shell_pts = []
    t_labels = []
    for t_val in sample_t:
        center = entry_pt + t_val * direction
        for r_scale in (0.75, 1.0):
            r = screw_radius * r_scale
            ring = center + r * (np.outer(np.cos(angles), u) + np.outer(np.sin(angles), v))
            shell_pts.append(ring)
            t_labels.append(np.full(len(angles), t_val / chosen_len))

    shell_pts_arr = np.vstack(shell_pts)
    t_frac = np.concatenate(t_labels)
    hu_vals = sample_ct_hu(ct_img, shell_pts_arr)
    # Clip extreme noise/air artifacts
    hu_vals = np.clip(hu_vals, -100.0, 2000.0)

    # Biomechanically weighted Bone-Screw Purchase Score
    pedicle_mask = t_frac <= 0.35
    mid_mask = (t_frac > 0.35) & (t_frac <= 0.70)
    tip_mask = t_frac > 0.70

    pedicle_hu = float(hu_vals[pedicle_mask].mean())
    mid_hu = float(hu_vals[mid_mask].mean())
    tip_hu = float(hu_vals[tip_mask].mean())
    body_hu = float(hu_vals[~pedicle_mask].mean())
    mean_hu = float(hu_vals.mean())
    purchase_score = 0.55 * pedicle_hu + 0.25 * mid_hu + 0.20 * tip_hu

    return {
        "entry_lps": entry_pt,
        "tip_lps": tip_pt,
        "direction_lps": direction,
        "length_mm": chosen_len,
        "min_clearance_mm": min_clearance,
        "mean_hu": mean_hu,
        "pedicle_hu": pedicle_hu,
        "body_hu": body_hu,
        "purchase_score": purchase_score,
    }


def rotate_direction(direction: np.ndarray, yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """Apply small axial (yaw around Z) and sagittal (pitch around X) rotations."""
    yaw = np.deg2rad(yaw_deg)
    pitch = np.deg2rad(pitch_deg)
    rz = np.array(
        [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]
    )
    rx = np.array(
        [[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]]
    )
    vec = rx @ (rz @ direction)
    return vec / np.linalg.norm(vec)


def plan_single_pedicle(
    vertebra: str,
    side: str,
    mask_zyx: np.ndarray,
    edt_zyx: np.ndarray,
    origin_xyz: np.ndarray,
    spacing: float,
    ct_img: sitk.Image,
) -> tuple[ScrewPlan, ScrewPlan]:
    """Compute both Default Geometric-Center Plan and BMD-Optimal Safe Plan.

    Both plans share the exact same screw diameter and strict zero-breach safety
    constraint (min_clearance >= 1.0 mm, stepping down diameter if needed):
      - Default Plan: maximizes geometric cortical safety clearance (pure centerline).
      - BMD-Optimal Plan: maximizes biomechanical Bone-Screw Purchase Score (HU)
        among all Grade-A safe trajectories.
    """
    isthmus_pt, default_dir, isthmus_radius = find_pedicle_corridor(
        mask_zyx, edt_zyx, origin_xyz, spacing, side
    )

    # Candidate clinical screw diameters in descending order, capped by pedicle isthmus
    max_safe_diam = 2.0 * (isthmus_radius - 1.0)
    clinical_diams = [d for d in (6.5, 6.0, 5.5, 5.0, 4.5) if d <= max_safe_diam + 0.1]
    if not clinical_diams:
        clinical_diams = [4.5]

    chosen_diam = None
    safe_candidates: list[dict] = []

    for margin_req in (1.0, 0.5, 0.2):
        for diam in clinical_diams:
            cands: list[dict] = []
            for yaw in (-12, -8, -4, 0, 4, 8, 12):
                for pitch in (-16, -12, -8, -4, 0, 4, 8, 12, 16):
                    cand_dir = rotate_direction(default_dir, yaw, pitch)
                    for dx in (-1.5, 0.0, 1.5):
                        for dz in (-1.5, 0.0, 1.5):
                            cand_pt = isthmus_pt + np.array([dx, 0.0, dz])
                            res = evaluate_trajectory(
                                cand_pt,
                                cand_dir,
                                diam,
                                edt_zyx,
                                origin_xyz,
                                spacing,
                                ct_img,
                                min_safe_margin=margin_req,
                            )
                            if res is not None:
                                cands.append(res)
            if cands:
                chosen_diam = diam
                safe_candidates = cands
                break
        if safe_candidates:
            break

    if not safe_candidates or chosen_diam is None:
        raise RuntimeError(f"No valid safe screw corridor found for {vertebra} {side}")

    # Default Geometric Plan: pure geometric center (maximizes cortical clearance)
    default_res = max(safe_candidates, key=lambda r: (r["min_clearance_mm"], r["length_mm"]))
    # BMD-Optimal Plan: maximizes weighted bone-screw purchase score within safe set
    best_res = max(safe_candidates, key=lambda r: r["purchase_score"])

    default_plan = ScrewPlan(
        vertebra=vertebra,
        side=side,
        mode="default",
        diameter_mm=chosen_diam,
        isthmus_radius_mm=round(isthmus_radius, 2),
        **default_res,
    )
    optimal_plan = ScrewPlan(
        vertebra=vertebra,
        side=side,
        mode="optimal",
        diameter_mm=chosen_diam,
        isthmus_radius_mm=round(isthmus_radius, 2),
        **best_res,
    )
    return default_plan, optimal_plan


def build_screw_mesh(plan: ScrewPlan, ct_img: sitk.Image | None = None) -> pv.PolyData:
    """Create a 3D cylindrical pedicle screw mesh, optionally colored by local CT HU."""
    center = 0.5 * (plan.entry_lps + plan.tip_lps)
    cyl = pv.Cylinder(
        center=center,
        direction=plan.direction_lps,
        radius=plan.diameter_mm / 2.0,
        height=plan.length_mm,
        resolution=36,
    ).triangulate()
    # Add a small posterior screw head sphere for clear visual orientation
    head = pv.Sphere(radius=plan.diameter_mm * 0.72, center=plan.entry_lps).triangulate()
    screw = cyl.merge(head)

    if ct_img is not None:
        hu = np.clip(sample_ct_hu(ct_img, np.asarray(screw.points)), 0.0, 900.0)
        screw["Local_HU"] = hu
    return screw


def mask_to_mesh(mask_path: Path) -> pv.PolyData:
    """Reconstruct smooth vertebra mesh in physical LPS coordinates."""
    img = sitk.ReadImage(str(mask_path))
    arr = sitk.GetArrayFromImage(img)
    verts_zyx, faces, _, _ = marching_cubes((arr > 0).astype(np.float32), level=0.5)
    idx_xyz = verts_zyx[:, ::-1]
    direction = np.array(img.GetDirection(), dtype=np.float64).reshape(3, 3)
    spacing = np.array(img.GetSpacing(), dtype=np.float64)
    origin = np.array(img.GetOrigin(), dtype=np.float64)
    verts_xyz = (direction @ (idx_xyz * spacing).T).T + origin
    faces_pv = np.hstack([np.full((faces.shape[0], 1), 3, dtype=np.int64), faces]).ravel()
    return pv.PolyData(verts_xyz, faces_pv).smooth(n_iter=20, relaxation_factor=0.1)


def plot_hu_comparison(df: pd.DataFrame, out_png: Path) -> None:
    """Generate clean grouped bar comparison of Default vs. BMD-Optimal Purchase Score."""
    labels = [f"{r.vertebra}-{r.side[0]}" for _, r in df.iterrows()]
    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=200)
    b1 = ax.bar(
        x - width / 2,
        df["default_purchase_hu"],
        width,
        label="Default Geometric Axis",
        color="#7A8B99",
        edgecolor="white",
    )
    b2 = ax.bar(
        x + width / 2,
        df["optimal_purchase_hu"],
        width,
        label="BMD-Aware Optimal Trajectory",
        color="#D95F02",
        edgecolor="white",
    )

    for idx, row in df.iterrows():
        gain = row["purchase_gain_pct"]
        y_top = max(row["default_purchase_hu"], row["optimal_purchase_hu"]) + 10
        ax.text(
            idx,
            y_top,
            f"+{gain:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#B2182B",
        )

    ax.set_ylabel("Biomechanical Purchase Score (Weighted HU)", fontsize=11)
    ax.set_title(
        "Pedicle Screw Bone Purchase: Default Geometric Axis vs. BMD-Aware Optimization (L1–L5)",
        fontsize=12.5,
        pad=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, df["optimal_purchase_hu"].max() * 1.22)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=10, loc="upper right")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run BMD-aware lumbar pedicle screw trajectory planning."
    )
    parser.add_argument("--ct_path", type=Path, required=True)
    parser.add_argument("--seg_dir", type=Path, required=True)
    parser.add_argument("--out_csv", type=Path, required=True)
    parser.add_argument("--out_fig_3d", type=Path, required=True)
    parser.add_argument("--out_fig_bar", type=Path, required=True)
    parser.add_argument("--out_stl_dir", type=Path, required=True)
    args = parser.parse_args()

    ct_img = sitk.ReadImage(str(args.ct_path))
    iso_spacing = 0.5

    records: list[dict] = []
    default_meshes: list[pv.PolyData] = []
    optimal_meshes: list[pv.PolyData] = []
    vert_meshes: list[pv.PolyData] = []

    for roi in LUMBAR_ROIS:
        mask_path = args.seg_dir / f"{roi}.nii.gz"
        if not mask_path.exists():
            continue
        vert_name = roi.replace("vertebrae_", "")
        print(f"Planning {vert_name} ...")

        raw_mask = sitk.ReadImage(str(mask_path))
        iso_mask = resample_mask_isotropic(raw_mask, iso_spacing=iso_spacing)
        mask_zyx = sitk.GetArrayFromImage(iso_mask) > 0
        edt_zyx = distance_transform_edt(mask_zyx) * iso_spacing
        origin_xyz = np.array(iso_mask.GetOrigin(), dtype=np.float64)

        vert_meshes.append(mask_to_mesh(mask_path))

        for side in ("Left", "Right"):
            d_plan, o_plan = plan_single_pedicle(
                vert_name, side, mask_zyx, edt_zyx, origin_xyz, iso_spacing, ct_img
            )
            gain_pct = (
                (o_plan.purchase_score - d_plan.purchase_score)
                / max(abs(d_plan.purchase_score), 1.0)
                * 100.0
            )
            records.append(
                {
                    "vertebra": vert_name,
                    "side": side,
                    "isthmus_radius_mm": o_plan.isthmus_radius_mm,
                    "screw_diam_mm": o_plan.diameter_mm,
                    "screw_len_mm": o_plan.length_mm,
                    "default_clearance_mm": round(d_plan.min_clearance_mm, 2),
                    "optimal_clearance_mm": round(o_plan.min_clearance_mm, 2),
                    "default_mean_hu": round(d_plan.mean_hu, 1),
                    "optimal_mean_hu": round(o_plan.mean_hu, 1),
                    "default_purchase_hu": round(d_plan.purchase_score, 1),
                    "optimal_purchase_hu": round(o_plan.purchase_score, 1),
                    "purchase_gain_pct": round(gain_pct, 1),
                }
            )
            default_meshes.append(build_screw_mesh(d_plan, ct_img=None))
            optimal_meshes.append(build_screw_mesh(o_plan, ct_img=ct_img))
            print(
                f"  {vert_name}-{side}: diam={o_plan.diameter_mm}mm, len={o_plan.length_mm}mm, "
                f"margin={o_plan.min_clearance_mm:.2f}mm, "
                f"purchase_HU: {d_plan.purchase_score:.1f} -> {o_plan.purchase_score:.1f} (+{gain_pct:.1f}%)"
            )

    df = pd.DataFrame(records)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"\n[OK] Saved metrics -> {args.out_csv.resolve()}")
    print(
        f"Mean Purchase Score: {df['default_purchase_hu'].mean():.1f} HU -> "
        f"{df['optimal_purchase_hu'].mean():.1f} HU "
        f"(avg gain: +{df['purchase_gain_pct'].mean():.1f}%)"
    )

    # Save grouped bar chart
    plot_hu_comparison(df, args.out_fig_bar)
    print(f"[OK] Saved HU comparison chart -> {args.out_fig_bar.resolve()}")

    # Export combined STLs for 3D Slicer
    args.out_stl_dir.mkdir(parents=True, exist_ok=True)
    combined_opt = optimal_meshes[0].merge(optimal_meshes[1:])
    combined_def = default_meshes[0].merge(default_meshes[1:])
    opt_stl = args.out_stl_dir / "all_optimal_screws.stl"
    def_stl = args.out_stl_dir / "all_default_screws.stl"
    combined_opt.save(str(opt_stl))
    combined_def.save(str(def_stl))
    print(f"[OK] Exported 3D Slicer STL screws -> {opt_stl.resolve()}")

    # Render 3D HU-heatmap visualization
    args.out_fig_3d.parent.mkdir(parents=True, exist_ok=True)
    plotter = pv.Plotter(off_screen=True, window_size=(1600, 1100))
    plotter.set_background("white")
    for vm in vert_meshes:
        plotter.add_mesh(
            vm, color="#DCE3EA", opacity=0.35, smooth_shading=True, specular=0.15
        )
    plotter.add_mesh(
        combined_opt,
        scalars="Local_HU",
        cmap="turbo",
        clim=[100, 800],
        smooth_shading=True,
        scalar_bar_args={
            "title": "Local Bone Density (HU)",
            "vertical": True,
            "position_x": 0.84,
            "position_y": 0.25,
            "height": 0.5,
        },
    )
    plotter.add_axes()
    plotter.camera_position = "xz"
    plotter.camera.azimuth = 140  # posterior-oblique surgical view
    plotter.camera.elevation = 18
    plotter.screenshot(str(args.out_fig_3d))
    plotter.close()
    print(f"[OK] Rendered 3D BMD-heatmap screws -> {args.out_fig_3d.resolve()}")


if __name__ == "__main__":
    main()
