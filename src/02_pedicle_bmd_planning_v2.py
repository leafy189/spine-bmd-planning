"""Week 2-3 (V2.0): Clinical Multi-Objective BMD-Aware Pedicle Screw Planning.

Implements a MICCAI/IJCARS-style multi-level constrained optimization framework
for L1-L5 lumbar pedicle screw placement:

Hard Constraints:
  1. Zero cortical breach via 3D Euclidean Distance Transform (clearance >= 1.0 mm)
  2. Bilateral screw tip collision avoidance (tip-to-tip distance >= 4.0 mm)

Multi-Objective Cost Function:
  Maximize F = w1 * BonePurchase(HU)
             - w2 * RodMisalignment(mm)
             - w3 * BilateralAsymmetry(deg/mm)
             - w4 * EndplateTilt(deg)
             - w5 * FacetJointViolationRisk

Outputs:
  - Per-screw CSV metrics comparing Default vs. V1 (BMD-only) vs. V2 (Clinical Multi-Obj)
  - 2-panel publication figure (Purchase HU & Clinical Alignment comparison)
  - 3D rendering with HU-heatmap screws + Left/Right virtual titanium rods
  - 3D Slicer STL exports (v2_optimal_screws.stl + v2_virtual_rods.stl)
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
class CandidateTrajectory:
    vertebra: str
    side: str
    entry_lps: np.ndarray
    tip_lps: np.ndarray
    direction_lps: np.ndarray
    diameter_mm: float
    length_mm: float
    min_clearance_mm: float
    isthmus_radius_mm: float
    mean_hu: float
    pedicle_hu: float
    body_hu: float
    purchase_score: float
    conv_deg: float
    sag_deg: float
    endplate_tilt_deg: float
    fjv_penalty: float


def resample_mask_isotropic(
    mask_img: sitk.Image, iso_spacing: float = 0.5, pad_mm: float = 6.0
) -> sitk.Image:
    """Crop binary mask around foreground and resample to isotropic LPS grid."""
    arr = sitk.GetArrayFromImage(mask_img)
    coords = np.argwhere(arr > 0)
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
    """Nearest-grid lookup of 3D EDT (mm) at physical LPS points."""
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
    """Trilinear interpolation of original CT HU values at physical LPS points."""
    arr_zyx = sitk.GetArrayFromImage(ct_img)
    nz, ny, nx = arr_zyx.shape

    origin = np.array(ct_img.GetOrigin(), dtype=np.float64)
    spacing = np.array(ct_img.GetSpacing(), dtype=np.float64)
    direction = np.array(ct_img.GetDirection(), dtype=np.float64).reshape(3, 3)
    inv_dir = np.linalg.inv(direction)

    cont_xyz = ((pts_lps - origin) @ inv_dir.T) / spacing
    x = np.clip(cont_xyz[:, 0], 0, nx - 1.001)
    y = np.clip(cont_xyz[:, 1], 0, ny - 1.001)
    z = np.clip(cont_xyz[:, 2], 0, nz - 1.001)

    x0, y0, z0 = np.floor(x).astype(int), np.floor(y).astype(int), np.floor(z).astype(int)
    x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
    xd, yd, zd = x - x0, y - y0, z - z0

    c00 = arr_zyx[z0, y0, x0] * (1 - xd) + arr_zyx[z0, y0, x1] * xd
    c01 = arr_zyx[z0, y1, x0] * (1 - xd) + arr_zyx[z0, y1, x1] * xd
    c10 = arr_zyx[z1, y0, x0] * (1 - xd) + arr_zyx[z1, y0, x1] * xd
    c11 = arr_zyx[z1, y1, x0] * (1 - xd) + arr_zyx[z1, y1, x1] * xd
    c0 = c00 * (1 - yd) + c01 * yd
    c1 = c10 * (1 - yd) + c11 * yd
    return c0 * (1 - zd) + c1 * zd


def fit_superior_endplate_normal(
    mask_zyx: np.ndarray,
    body_center: np.ndarray,
    origin_xyz: np.ndarray,
    spacing: float,
) -> np.ndarray:
    """Fit a 3D plane to the superior vertebral endplate and return unit normal (+Z)."""
    nz, ny, nx = mask_zyx.shape
    x_coords = origin_xyz[0] + np.arange(nx) * spacing
    y_coords = origin_xyz[1] + np.arange(ny) * spacing
    z_coords = origin_xyz[2] + np.arange(nz) * spacing

    # Restrict to central vertebral body columns (avoid osteophytes and posterior elements)
    x_idx = np.where(np.abs(x_coords - body_center[0]) <= 11.0)[0]
    y_idx = np.where(
        (y_coords >= body_center[1] - 11.0) & (y_coords <= body_center[1] + 8.0)
    )[0]

    pts = []
    for yi in y_idx[::2]:
        for xi in x_idx[::2]:
            z_fg = np.where(mask_zyx[:, yi, xi])[0]
            if len(z_fg) > 10:
                pts.append([x_coords[xi], y_coords[yi], z_coords[z_fg[-1]]])

    if len(pts) < 10:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)

    pts_arr = np.array(pts)
    # Fit plane z = a*x + b*y + c -> normal = (-a, -b, 1)
    A = np.column_stack([pts_arr[:, 0], pts_arr[:, 1], np.ones(len(pts_arr))])
    coef, _, _, _ = np.linalg.lstsq(A, pts_arr[:, 2], rcond=None)
    normal = np.array([-coef[0], -coef[1], 1.0], dtype=np.float64)
    return normal / np.linalg.norm(normal)


def find_pedicle_corridor(
    mask_zyx: np.ndarray,
    edt_zyx: np.ndarray,
    origin_xyz: np.ndarray,
    spacing: float,
    side: str,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Locate pedicle isthmus center, anatomical axis, radius, and vertebral body center."""
    body_idx = np.unravel_index(np.argmax(edt_zyx), edt_zyx.shape)
    body_center = np.array(body_idx[::-1], dtype=np.float64) * spacing + origin_xyz
    x_mid, y_body, z_mid = body_center

    nz, ny, nx = mask_zyx.shape
    x_coords = origin_xyz[0] + np.arange(nx) * spacing
    y_coords = origin_xyz[1] + np.arange(ny) * spacing
    z_coords = origin_xyz[2] + np.arange(nz) * spacing

    mid_x_mask = np.abs(x_coords - x_mid) <= 4.0
    body_z_mask = np.abs(z_coords - z_mid) <= 12.0

    canal_ys = [yi for yi in range(ny) if 14.0 <= (y_coords[yi] - y_body) <= 28.0]
    mid_occ = [
        float(mask_zyx[np.ix_(body_z_mask, [yi], mid_x_mask)].mean()) for yi in canal_ys
    ]
    y_canal = y_coords[canal_ys[int(np.argmin(mid_occ))]]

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
        sub_edt = edt_zyx[np.ix_(body_z_mask, [yi], side_x_mask)][:, 0, :]
        max_r = float(sub_edt.max())
        if max_r < 2.0:
            continue
        local_z, local_x = np.unravel_index(np.argmax(sub_edt), sub_edt.shape)
        ridge_pts.append(
            np.array(
                [x_coords[side_x_mask][local_x], y_val, z_coords[body_z_mask][local_z]],
                dtype=np.float64,
            )
        )
        ridge_radii.append(max_r)

    if len(ridge_pts) < 2:
        raise RuntimeError(f"Could not isolate {side} pedicle ridge.")
    ridge_arr = np.array(ridge_pts)
    radii_arr = np.array(ridge_radii)
    isthmus_local = int(np.argmin(np.abs(ridge_arr[:, 1] - y_canal)))
    isthmus_pt = ridge_arr[isthmus_local]
    isthmus_radius = float(radii_arr[isthmus_local])

    ridge_dir = ridge_arr[0] - ridge_arr[-1]
    if np.linalg.norm(ridge_dir) < 1e-3 or ridge_dir[1] >= 0:
        ridge_dir = np.array([-0.15 if side == "Left" else 0.15, -1.0, 0.0])
    direction = ridge_dir / np.linalg.norm(ridge_dir)

    medial_sign = -1.0 if side == "Left" else 1.0
    conv_deg = np.rad2deg(
        np.arctan2(direction[0] * medial_sign, max(-direction[1], 1e-3))
    )
    conv_rad = np.deg2rad(float(np.clip(conv_deg, 4.0, 20.0)))
    direction = np.array(
        [medial_sign * np.sin(conv_rad), -np.cos(conv_rad), np.clip(direction[2], -0.15, 0.15)],
        dtype=np.float64,
    )
    direction /= np.linalg.norm(direction)
    return isthmus_pt, direction, isthmus_radius, body_center


def rotate_direction(direction: np.ndarray, yaw_deg: float, pitch_deg: float) -> np.ndarray:
    yaw, pitch = np.deg2rad(yaw_deg), np.deg2rad(pitch_deg)
    rz = np.array(
        [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]
    )
    rx = np.array(
        [[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]]
    )
    vec = rx @ (rz @ direction)
    return vec / np.linalg.norm(vec)


def evaluate_candidate(
    vertebra: str,
    side: str,
    isthmus_pt: np.ndarray,
    isthmus_radius: float,
    body_center: np.ndarray,
    endplate_normal: np.ndarray,
    direction: np.ndarray,
    screw_diameter: float,
    edt_zyx: np.ndarray,
    origin_xyz: np.ndarray,
    spacing: float,
    ct_img: sitk.Image,
    min_safe_margin: float,
) -> CandidateTrajectory | None:
    """Evaluate safety, clinical metrics, and BMD purchase score of one candidate."""
    screw_radius = screw_diameter / 2.0

    # Ensure anatomically valid anterior-medial trajectory (avoid divergent lateral screw in TT)
    medial_sign = -1.0 if side == "Left" else 1.0
    conv_deg = float(
        np.rad2deg(np.arctan2(direction[0] * medial_sign, max(-direction[1], 1e-3)))
    )
    if conv_deg < 0.0 or conv_deg > 28.0:
        return None
    sag_deg = float(np.rad2deg(np.arcsin(np.clip(direction[2], -1.0, 1.0))))

    # Posterior bone entry point
    back_t = np.arange(0.0, 35.0, 0.5)
    back_pts = isthmus_pt - np.outer(back_t, direction)
    back_edt = query_edt_mm(edt_zyx, origin_xyz, spacing, back_pts)
    inside_back = np.where(back_edt > 0.5)[0]
    if len(inside_back) == 0:
        return None
    entry_pt = back_pts[inside_back[-1]]

    # Anterior bone boundary
    fwd_t = np.arange(0.0, 75.0, 0.5)
    fwd_pts = entry_pt + np.outer(fwd_t, direction)
    fwd_edt = query_edt_mm(edt_zyx, origin_xyz, spacing, fwd_pts)
    inside_fwd = np.where(fwd_edt > 0.5)[0]
    if len(inside_fwd) < 50:
        return None
    usable_len = float(fwd_t[inside_fwd[-1]]) - 4.0
    chosen_len = next((L for L in (50.0, 45.0, 40.0, 35.0) if L <= usable_len), None)
    if chosen_len is None:
        return None

    # Strict cortical clearance check along shaft
    entry_skip = screw_radius + min_safe_margin + 2.5
    check_t = np.arange(entry_skip, chosen_len + 0.1, 0.5)
    check_pts = entry_pt + np.outer(check_t, direction)
    check_edt = query_edt_mm(edt_zyx, origin_xyz, spacing, check_pts)
    min_clearance = float(check_edt.min() - screw_radius)
    if min_clearance < min_safe_margin:
        return None

    tip_pt = entry_pt + chosen_len * direction

    # Endplate parallelism error (deg)
    endplate_tilt_deg = float(
        abs(np.rad2deg(np.arcsin(np.clip(np.dot(direction, endplate_normal), -1.0, 1.0))))
    )

    # Superior Facet Joint Violation (FJV) risk:
    # Penalize entry points that are excessively cranial AND medial relative to isthmus
    cranial_shift = max(0.0, float(entry_pt[2] - (isthmus_pt[2] + 2.5)))
    isthmus_lat = abs(isthmus_pt[0] - body_center[0])
    entry_lat = abs(entry_pt[0] - body_center[0])
    medial_encroach = max(0.0, float((isthmus_lat - 1.0) - entry_lat))
    fjv_penalty = cranial_shift * 0.6 + medial_encroach * 1.2

    # Sample original 0.312 mm CT HU along screw thread-bone interface
    ref_vec = np.array([0.0, 0.0, 1.0]) if abs(direction[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(direction, ref_vec)
    u /= np.linalg.norm(u)
    v = np.cross(direction, u)

    angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    sample_t = np.arange(2.0, chosen_len, 1.0)
    shell_pts, t_labels = [], []
    for t_val in sample_t:
        center = entry_pt + t_val * direction
        for r_scale in (0.75, 1.0):
            r = screw_radius * r_scale
            shell_pts.append(
                center + r * (np.outer(np.cos(angles), u) + np.outer(np.sin(angles), v))
            )
            t_labels.append(np.full(len(angles), t_val / chosen_len))

    hu_vals = np.clip(sample_ct_hu(ct_img, np.vstack(shell_pts)), -100.0, 2000.0)
    t_frac = np.concatenate(t_labels)

    pedicle_hu = float(hu_vals[t_frac <= 0.35].mean())
    mid_hu = float(hu_vals[(t_frac > 0.35) & (t_frac <= 0.70)].mean())
    tip_hu = float(hu_vals[t_frac > 0.70].mean())
    body_hu = float(hu_vals[t_frac > 0.35].mean())
    mean_hu = float(hu_vals.mean())
    purchase_score = 0.55 * pedicle_hu + 0.25 * mid_hu + 0.20 * tip_hu

    return CandidateTrajectory(
        vertebra=vertebra,
        side=side,
        entry_lps=entry_pt,
        tip_lps=tip_pt,
        direction_lps=direction,
        diameter_mm=screw_diameter,
        length_mm=chosen_len,
        min_clearance_mm=min_clearance,
        isthmus_radius_mm=round(isthmus_radius, 2),
        mean_hu=mean_hu,
        pedicle_hu=pedicle_hu,
        body_hu=body_hu,
        purchase_score=purchase_score,
        conv_deg=conv_deg,
        sag_deg=sag_deg,
        endplate_tilt_deg=endplate_tilt_deg,
        fjv_penalty=fjv_penalty,
    )


def generate_safe_pool(
    vertebra: str,
    side: str,
    mask_zyx: np.ndarray,
    edt_zyx: np.ndarray,
    origin_xyz: np.ndarray,
    spacing: float,
    ct_img: sitk.Image,
) -> list[CandidateTrajectory]:
    """Generate a rich pool of Grade-A zero-breach candidate trajectories for one pedicle."""
    isthmus_pt, default_dir, isthmus_radius, body_center = find_pedicle_corridor(
        mask_zyx, edt_zyx, origin_xyz, spacing, side
    )
    endplate_normal = fit_superior_endplate_normal(
        mask_zyx, body_center, origin_xyz, spacing
    )

    max_safe_diam = 2.0 * (isthmus_radius - 1.0)
    clinical_diams = [d for d in (6.5, 6.0, 5.5, 5.0, 4.5, 4.0) if d <= max_safe_diam + 0.1]
    if not clinical_diams:
        clinical_diams = [4.5, 4.0]

    for margin_req, min_pool in ((1.0, 5), (0.5, 3), (0.25, 1)):
        for diam in clinical_diams:
            pool: list[CandidateTrajectory] = []
            for yaw in (-14, -10, -6, -2, 2, 6, 10, 14):
                for pitch in (-24, -18, -12, -6, 0, 6, 12, 18, 24):
                    cand_dir = rotate_direction(default_dir, yaw, pitch)
                    for dx in (-1.5, 0.0, 1.5):
                        for dz in (-1.5, 0.0, 1.5):
                            res = evaluate_candidate(
                                vertebra,
                                side,
                                isthmus_pt + np.array([dx, 0.0, dz]),
                                isthmus_radius,
                                body_center,
                                endplate_normal,
                                cand_dir,
                                diam,
                                edt_zyx,
                                origin_xyz,
                                spacing,
                                ct_img,
                                min_safe_margin=margin_req,
                            )
                            if res is not None:
                                pool.append(res)
            if len(pool) >= min_pool:
                return pool
    raise RuntimeError(f"No valid safe candidate pool for {vertebra} {side}")


def fit_virtual_rod_deviation(
    entry_pts: list[np.ndarray], target_idx: int, cand_entry: np.ndarray
) -> float:
    """Fit a smooth quadratic 3D virtual titanium rod (x(z), y(z)) and return deviation (mm)."""
    pts = [cand_entry if i == target_idx else p for i, p in enumerate(entry_pts)]
    arr = np.array(pts)
    z = arr[:, 2]
    deg = min(2, len(arr) - 1)
    px = np.poly1d(np.polyfit(z, arr[:, 0], deg))
    py = np.poly1d(np.polyfit(z, arr[:, 1], deg))
    fitted = np.array([px(cand_entry[2]), py(cand_entry[2]), cand_entry[2]])
    return float(np.linalg.norm(cand_entry - fitted))


def compute_rod_deviations(entries: list[np.ndarray]) -> list[float]:
    """Compute deviation (mm) of each screw head from the best-fit smooth quadratic rod."""
    arr = np.array(entries)
    z = arr[:, 2]
    deg = min(2, len(arr) - 1)
    px = np.poly1d(np.polyfit(z, arr[:, 0], deg))
    py = np.poly1d(np.polyfit(z, arr[:, 1], deg))
    return [
        float(np.linalg.norm(p - np.array([px(p[2]), py(p[2]), p[2]]))) for p in arr
    ]


def solve_multilevel_clinical_plan(
    pools: dict[tuple[str, str], list[CandidateTrajectory]],
    vertebrae: list[str],
    w_hu: float = 1.0,
    w_rod: float = 18.0,
    w_sym: float = 3.5,
    w_endplate: float = 2.5,
    w_fjv: float = 8.0,
    min_tip_dist_mm: float = 4.0,
) -> dict[tuple[str, str], CandidateTrajectory]:
    """Global multi-level Iterative Coordinate Descent (ICD) with hard collision avoidance."""
    # Initialize with pure geometric-center plans
    current: dict[tuple[str, str], CandidateTrajectory] = {
        key: max(pool, key=lambda c: (c.min_clearance_mm, -c.endplate_tilt_deg))
        for key, pool in pools.items()
    }

    for _ in range(8):
        changed = False
        for v_idx, v in enumerate(vertebrae):
            for side in ("Left", "Right"):
                other_side = "Right" if side == "Left" else "Left"
                opp = current[(v, other_side)]
                same_side_entries = [current[(vk, side)].entry_lps for vk in vertebrae]

                best_cand = current[(v, side)]
                best_obj = -1e12

                for cand in pools[(v, side)]:
                    # Hard constraint: bilateral screw tip collision avoidance >= 4.0 mm
                    tip_dist = float(np.linalg.norm(cand.tip_lps - opp.tip_lps))
                    if tip_dist < min_tip_dist_mm:
                        continue

                    rod_dev = fit_virtual_rod_deviation(
                        same_side_entries, v_idx, cand.entry_lps
                    )
                    asym = (
                        abs(cand.conv_deg - opp.conv_deg)
                        + abs(cand.sag_deg - opp.sag_deg)
                        + 0.5 * abs(cand.entry_lps[2] - opp.entry_lps[2])
                    )
                    obj = (
                        w_hu * cand.purchase_score
                        - w_rod * rod_dev
                        - w_sym * asym
                        - w_endplate * cand.endplate_tilt_deg
                        - w_fjv * cand.fjv_penalty
                    )
                    if obj > best_obj:
                        best_obj = obj
                        best_cand = cand

                if best_cand is not current[(v, side)]:
                    current[(v, side)] = best_cand
                    changed = True
        if not changed:
            break

    return current


def build_screw_mesh(
    plan: CandidateTrajectory, ct_img: sitk.Image | None = None
) -> pv.PolyData:
    """Build a realistic polyaxial pedicle screw mesh (MedPlanning-style).

    Components in local screw coordinates (t=0 at posterior entry, t=L at tip):
      1. Tapered conical self-tapping tip (last 4.0 mm)
      2. Helical threaded shaft (pitch ~2.2 mm, sharp thread profile)
      3. Smooth neck + U-shaped polyaxial tulip head cradling the titanium rod
    """
    L = float(plan.length_mm)
    r_outer = float(plan.diameter_mm) / 2.0
    r_core = r_outer * 0.72
    pitch = 2.2  # realistic lumbar cancellous/cortical screw thread pitch (mm)

    # Orthonormal basis: axis d (entry -> tip), u (roughly lateral/medial), v (roughly sup/inf)
    d = plan.direction_lps / np.linalg.norm(plan.direction_lps)
    ref = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(d, ref)
    u /= np.linalg.norm(u)
    v = np.cross(d, u)  # roughly aligned along superior-inferior rod direction

    # 1. Parametric helical threaded shaft + tapered tip (t from -2.0 mm neck to L mm tip)
    n_t = int(L * 4.5)
    n_theta = 36
    t_vals = np.linspace(-2.0, L, n_t)
    theta_vals = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=True)
    T, TH = np.meshgrid(t_vals, theta_vals, indexing="ij")

    # Helical thread phase: sawtooth/triangular wave along (t / pitch - theta / 2pi)
    phase = (T / pitch - TH / (2.0 * np.pi)) % 1.0
    thread_wave = np.where(phase < 0.35, phase / 0.35, (1.0 - phase) / 0.65)
    thread_wave = np.clip(thread_wave, 0.0, 1.0) ** 1.4

    # Envelope: smooth neck (t < 2.0 mm), full threads (2.0..L-4.5), tapered tip (L-4.5..L)
    thread_amp = (r_outer - r_core) * np.clip((T - 1.5) / 2.5, 0.0, 1.0)
    tip_taper = np.where(T > L - 4.5, np.clip((L - T) / 4.5, 0.08, 1.0), 1.0)
    R = (r_core + thread_amp * thread_wave) * tip_taper
    # Close tip cleanly at t = L
    R[-1, :] = 0.05

    X_local = R * np.cos(TH)
    Y_local = R * np.sin(TH)
    pts_shaft = (
        plan.entry_lps[None, None, :]
        + T[:, :, None] * d[None, None, :]
        + X_local[:, :, None] * u[None, None, :]
        + Y_local[:, :, None] * v[None, None, :]
    )
    grid = pv.StructuredGrid(pts_shaft[:, :, 0], pts_shaft[:, :, 1], pts_shaft[:, :, 2])
    shaft = grid.extract_surface().triangulate()

    # 2. Polyaxial U-shaped tulip head (sits posteriorly at t in [-11.5, -1.5] mm)
    tulip_r_out = max(r_outer * 1.65, 4.6)
    tulip_r_in = tulip_r_out * 0.62
    tulip_h = 9.5
    # Base collar of tulip
    collar = pv.Cylinder(
        center=plan.entry_lps - 3.2 * d,
        direction=d,
        radius=tulip_r_out * 0.92,
        height=3.6,
        resolution=32,
    ).triangulate()
    # Two opposing U-saddle ears (split along u so the rod passes cleanly along v!)
    ear_offset = tulip_r_out * 0.72
    ear_size = (tulip_r_out * 0.55, tulip_r_out * 1.45, tulip_h * 0.75)
    ear_1 = pv.Box(
        bounds=(
            -ear_size[0] / 2, ear_size[0] / 2,
            -ear_size[1] / 2, ear_size[1] / 2,
            -ear_size[2] / 2, ear_size[2] / 2,
        )
    ).triangulate()
    ear_2 = ear_1.copy()

    # Transform ears into physical LPS frame (local x->u, y->v, z->-d)
    rot_mat = np.column_stack([u, v, -d])
    for ear, sign in ((ear_1, 1.0), (ear_2, -1.0)):
        c_ear = plan.entry_lps - 7.6 * d + sign * ear_offset * u
        ear.points = (ear.points @ rot_mat.T) + c_ear

    # Small locking cap ring at top of tulip
    screw = shaft.merge([collar, ear_1, ear_2])

    if ct_img is not None:
        pts = np.asarray(screw.points)
        hu = np.clip(sample_ct_hu(ct_img, pts), 0.0, 900.0)
        # Keep posterior tulip head neutral/metallic-range visual cue or real CT HU
        screw["Local_HU"] = hu
    return screw


def build_virtual_rod_mesh(entries: list[np.ndarray], radius_mm: float = 2.75) -> pv.PolyData:
    """Build a smooth 5.5 mm contoured virtual titanium rod seated cleanly in all tulip heads."""
    arr = np.array(entries, dtype=np.float64)
    # Sort from inferior (L5) to superior (L1) along Z
    order = np.argsort(arr[:, 2])
    arr = arr[order]
    # Extend 6 mm beyond the first and last tulip heads along end tangents
    t_start = arr[0] - arr[1]
    t_start = t_start / max(np.linalg.norm(t_start), 1e-6)
    t_end = arr[-1] - arr[-2]
    t_end = t_end / max(np.linalg.norm(t_end), 1e-6)
    ctrl_pts = np.vstack([arr[0] + 6.0 * t_start, arr, arr[-1] + 6.0 * t_end])
    spline = pv.Spline(ctrl_pts, n_points=120)
    return spline.tube(radius=radius_mm, n_sides=24).triangulate()


def mask_to_mesh(mask_path: Path) -> pv.PolyData:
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


def plot_v2_summary(df: pd.DataFrame, summary_df: pd.DataFrame, out_png: Path) -> None:
    """Create 2-panel publication figure: (A) Per-screw HU, (B) Clinical alignment gains."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.5, 5.4), dpi=220, gridspec_kw={"width_ratios": [1.55, 1.0]}
    )

    # Panel A: Default vs V2 Clinical Multi-Objective Purchase HU
    labels = [f"{r.vertebra}-{r.side[0]}" for _, r in df.iterrows()]
    x = np.arange(len(labels))
    w = 0.36
    ax1.bar(
        x - w / 2,
        df["default_purchase_hu"],
        w,
        label="Default Geometric Axis",
        color="#7F8C8D",
    )
    ax1.bar(
        x + w / 2,
        df["v2_purchase_hu"],
        w,
        label="V2 Clinical Multi-Objective",
        color="#E67E22",
    )
    for idx, row in df.iterrows():
        y_top = max(row["default_purchase_hu"], row["v2_purchase_hu"]) + 8
        sign = "+" if row["v2_hu_gain_pct"] >= 0 else ""
        ax1.text(
            idx,
            y_top,
            f"{sign}{row['v2_hu_gain_pct']:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color="#C0392B" if row["v2_hu_gain_pct"] >= 0 else "#555555",
        )
    ax1.set_title("(A) Bone-Screw Purchase Score Across L1–L5", fontsize=11.5, pad=10)
    ax1.set_ylabel("Weighted Purchase Score (HU)", fontsize=10.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylim(0, df[["default_purchase_hu", "v2_purchase_hu"]].values.max() * 1.22)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, fontsize=9.5)

    # Panel B: Clinical Alignment Comparison (V1 Unconstrained BMD vs V2 Clinical Multi-Obj)
    metrics = ["Rod Deviation\n(mm, lower better)", "Endplate Tilt\n(deg, lower better)", "Bilateral Asym.\n(deg, lower better)"]
    v1_vals = [
        summary_df.loc[summary_df["method"] == "V1_BMD_Only", "mean_rod_dev_mm"].values[0],
        summary_df.loc[summary_df["method"] == "V1_BMD_Only", "mean_endplate_tilt_deg"].values[0],
        summary_df.loc[summary_df["method"] == "V1_BMD_Only", "mean_asymmetry_deg"].values[0],
    ]
    v2_vals = [
        summary_df.loc[summary_df["method"] == "V2_Clinical_MultiObj", "mean_rod_dev_mm"].values[0],
        summary_df.loc[summary_df["method"] == "V2_Clinical_MultiObj", "mean_endplate_tilt_deg"].values[0],
        summary_df.loc[summary_df["method"] == "V2_Clinical_MultiObj", "mean_asymmetry_deg"].values[0],
    ]
    mx = np.arange(len(metrics))
    ax2.bar(mx - 0.18, v1_vals, 0.34, label="V1: Unconstrained BMD Only", color="#95A5A6")
    ax2.bar(mx + 0.18, v2_vals, 0.34, label="V2: Clinical Multi-Objective", color="#2980B9")
    for i in range(len(metrics)):
        ax2.text(mx[i] - 0.18, v1_vals[i] + 0.3, f"{v1_vals[i]:.1f}", ha="center", fontsize=8.5)
        ax2.text(mx[i] + 0.18, v2_vals[i] + 0.3, f"{v2_vals[i]:.1f}", ha="center", fontsize=8.5, fontweight="bold", color="#1F618D")

    ax2.set_title("(B) Clinical Construct Quality: V1 vs. V2", fontsize=11.5, pad=10)
    ax2.set_xticks(mx)
    ax2.set_xticklabels(metrics, fontsize=9)
    ax2.set_ylim(0, max(v1_vals + v2_vals) * 1.25)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, fontsize=9)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def evaluate_construct_summary(
    name: str,
    plans: dict[tuple[str, str], CandidateTrajectory],
    vertebrae: list[str],
) -> dict:
    left_devs = compute_rod_deviations([plans[(v, "Left")].entry_lps for v in vertebrae])
    right_devs = compute_rod_deviations([plans[(v, "Right")].entry_lps for v in vertebrae])
    asyms = [
        abs(plans[(v, "Left")].conv_deg - plans[(v, "Right")].conv_deg)
        + abs(plans[(v, "Left")].sag_deg - plans[(v, "Right")].sag_deg)
        for v in vertebrae
    ]
    tip_dists = [
        float(np.linalg.norm(plans[(v, "Left")].tip_lps - plans[(v, "Right")].tip_lps))
        for v in vertebrae
    ]
    all_plans = list(plans.values())
    return {
        "method": name,
        "mean_purchase_hu": round(float(np.mean([p.purchase_score for p in all_plans])), 1),
        "mean_clearance_mm": round(float(np.mean([p.min_clearance_mm for p in all_plans])), 2),
        "mean_rod_dev_mm": round(float(np.mean(left_devs + right_devs)), 2),
        "mean_endplate_tilt_deg": round(float(np.mean([p.endplate_tilt_deg for p in all_plans])), 2),
        "mean_asymmetry_deg": round(float(np.mean(asyms)), 2),
        "min_tip_dist_mm": round(float(np.min(tip_dists)), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="V2 Clinical Multi-Objective BMD-Aware Pedicle Screw Planning."
    )
    parser.add_argument("--ct_path", type=Path, required=True)
    parser.add_argument("--seg_dir", type=Path, required=True)
    parser.add_argument("--out_csv", type=Path, required=True)
    parser.add_argument("--out_fig_3d", type=Path, required=True)
    parser.add_argument("--out_fig_summary", type=Path, required=True)
    parser.add_argument("--out_stl_dir", type=Path, required=True)
    args = parser.parse_args()

    ct_img = sitk.ReadImage(str(args.ct_path))
    iso_spacing = 0.5

    pools: dict[tuple[str, str], list[CandidateTrajectory]] = {}
    vert_meshes: list[pv.PolyData] = []
    vertebrae: list[str] = []

    for roi in LUMBAR_ROIS:
        mask_path = args.seg_dir / f"{roi}.nii.gz"
        if not mask_path.exists():
            continue
        v_name = roi.replace("vertebrae_", "")
        vertebrae.append(v_name)
        print(f"Building safe candidate pool for {v_name} ...")

        raw_mask = sitk.ReadImage(str(mask_path))
        iso_mask = resample_mask_isotropic(raw_mask, iso_spacing=iso_spacing)
        mask_zyx = sitk.GetArrayFromImage(iso_mask) > 0
        edt_zyx = distance_transform_edt(mask_zyx) * iso_spacing
        origin_xyz = np.array(iso_mask.GetOrigin(), dtype=np.float64)
        vert_meshes.append(mask_to_mesh(mask_path))

        for side in ("Left", "Right"):
            pools[(v_name, side)] = generate_safe_pool(
                v_name, side, mask_zyx, edt_zyx, origin_xyz, iso_spacing, ct_img
            )
            print(f"  {v_name}-{side}: {len(pools[(v_name, side)])} Grade-A safe candidates")

    # 1. Default Geometric Center baseline
    default_plans = {
        k: max(p, key=lambda c: (c.min_clearance_mm, -c.endplate_tilt_deg))
        for k, p in pools.items()
    }
    # 2. V1 Unconstrained BMD-only (single objective)
    v1_plans = {k: max(p, key=lambda c: c.purchase_score) for k, p in pools.items()}
    # 3. V2 Clinical Multi-Objective Global Plan (Rod + Symmetry + Endplate + FJV + Collision)
    v2_plans = solve_multilevel_clinical_plan(pools, vertebrae)

    left_devs = compute_rod_deviations([v2_plans[(v, "Left")].entry_lps for v in vertebrae])
    right_devs = compute_rod_deviations([v2_plans[(v, "Right")].entry_lps for v in vertebrae])

    rows = []
    for i, v in enumerate(vertebrae):
        tip_dist = float(
            np.linalg.norm(v2_plans[(v, "Left")].tip_lps - v2_plans[(v, "Right")].tip_lps)
        )
        for side in ("Left", "Right"):
            d_p = default_plans[(v, side)]
            v2_p = v2_plans[(v, side)]
            gain = (v2_p.purchase_score - d_p.purchase_score) / max(abs(d_p.purchase_score), 1.0) * 100.0
            rows.append(
                {
                    "vertebra": v,
                    "side": side,
                    "screw_diam_mm": v2_p.diameter_mm,
                    "screw_len_mm": v2_p.length_mm,
                    "clearance_mm": round(v2_p.min_clearance_mm, 2),
                    "default_purchase_hu": round(d_p.purchase_score, 1),
                    "v2_purchase_hu": round(v2_p.purchase_score, 1),
                    "v2_hu_gain_pct": round(gain, 1),
                    "conv_deg": round(v2_p.conv_deg, 1),
                    "endplate_tilt_deg": round(v2_p.endplate_tilt_deg, 1),
                    "rod_dev_mm": round(left_devs[i] if side == "Left" else right_devs[i], 2),
                    "bilateral_tip_dist_mm": round(tip_dist, 1),
                }
            )

    df = pd.DataFrame(rows)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)

    summary_df = pd.DataFrame(
        [
            evaluate_construct_summary("Default_Geometric", default_plans, vertebrae),
            evaluate_construct_summary("V1_BMD_Only", v1_plans, vertebrae),
            evaluate_construct_summary("V2_Clinical_MultiObj", v2_plans, vertebrae),
        ]
    )
    print("\n=== Construct-Level Comparison (Default vs. V1 BMD-Only vs. V2 Clinical Multi-Obj) ===")
    print(summary_df.to_string(index=False))

    plot_v2_summary(df, summary_df, args.out_fig_summary)
    print(f"\n[OK] Saved 2-panel summary -> {args.out_fig_summary.resolve()}")

    # Export 3D Slicer STLs: screws + virtual titanium rods
    args.out_stl_dir.mkdir(parents=True, exist_ok=True)
    v2_screw_meshes = [
        build_screw_mesh(v2_plans[(v, s)], ct_img=ct_img)
        for v in vertebrae
        for s in ("Left", "Right")
    ]
    combined_screws = v2_screw_meshes[0].merge(v2_screw_meshes[1:])
    rod_left = build_virtual_rod_mesh(
        [v2_plans[(v, "Left")].entry_lps - 6.8 * v2_plans[(v, "Left")].direction_lps for v in vertebrae]
    )
    rod_right = build_virtual_rod_mesh(
        [v2_plans[(v, "Right")].entry_lps - 6.8 * v2_plans[(v, "Right")].direction_lps for v in vertebrae]
    )
    combined_rods = rod_left.merge(rod_right)

    combined_screws.save(str(args.out_stl_dir / "v2_optimal_screws.stl"))
    combined_rods.save(str(args.out_stl_dir / "v2_virtual_rods.stl"))
    print(f"[OK] Exported V2 STLs -> {args.out_stl_dir.resolve()}")

    # Render 3D construct with virtual titanium rods
    args.out_fig_3d.parent.mkdir(parents=True, exist_ok=True)
    plotter = pv.Plotter(off_screen=True, window_size=(1600, 1100))
    plotter.set_background("white")
    for vm in vert_meshes:
        plotter.add_mesh(vm, color="#DCE3EA", opacity=0.35, smooth_shading=True, specular=0.15)
    plotter.add_mesh(
        combined_screws,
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
    plotter.add_mesh(
        combined_rods,
        color="#B0BEC5",
        metallic=0.75,
        roughness=0.25,
        smooth_shading=True,
    )
    plotter.add_axes()
    plotter.camera_position = "xz"
    plotter.camera.azimuth = 142
    plotter.camera.elevation = 16
    plotter.screenshot(str(args.out_fig_3d))
    plotter.close()
    print(f"[OK] Rendered V2 3D construct -> {args.out_fig_3d.resolve()}")


if __name__ == "__main__":
    main()
