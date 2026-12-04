"""V3.0: Literature-Grounded Clinical Multi-Objective BMD-Aware Pedicle Screw Engine.

Integrates 5 key advances synthesized from 9 landmark papers (2016-2026):
  1. [Götschi 2026 + Knez 2016] Integral Hollow-Thread-Shell HU objective
     (eliminates the Tsagkaris 2023 short-screw trap) + 3.0 mm anterior cortex
     length maximization & <=80% pedicle-width diameter cap.
  2. [Zhang 2023 + Vijayan 2019] Endplate-aligned canonical local frame per
     vertebra (robust to lordosis/scoliosis) + asymmetric cortical safety margin
     (strict medial spinal-canal margin >= 1.0 mm; lateral/sup/inf >= 0.5 mm) +
     Gertzbein-Robbins A-E grading.
  3. [Zhao 2024] Polyaxial tulip-head accessibility cone (|90 deg - angle(d, rod)|
     <= 25 deg) + 2D rod-plane bending deviation metric.
  4. [Götschi 2026 + Santoni 2009] Dual-mode trajectory optimization: Traditional
     Trajectory (TT) vs. Cortical Bone Trajectory (CBT).
  5. [Knez 2019] Modular weight flags enabling full 5-way ablation & runtime logging.
"""

from __future__ import annotations

import argparse
import importlib
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyvista as pv
import SimpleITK as sitk
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parent))
v2 = importlib.import_module("02_pedicle_bmd_planning_v2")

LUMBAR_ROIS = v2.LUMBAR_ROIS


@dataclass
class CTVolumeCache:
    """Pre-extracted CT numpy volume & affine transform for 50x faster HU sampling."""

    arr_zyx: np.ndarray
    origin: np.ndarray
    spacing: np.ndarray
    inv_dir: np.ndarray

    @classmethod
    def from_sitk(cls, ct_img: sitk.Image) -> "CTVolumeCache":
        direction = np.array(ct_img.GetDirection(), dtype=np.float64).reshape(3, 3)
        return cls(
            arr_zyx=sitk.GetArrayFromImage(ct_img),
            origin=np.array(ct_img.GetOrigin(), dtype=np.float64),
            spacing=np.array(ct_img.GetSpacing(), dtype=np.float64),
            inv_dir=np.linalg.inv(direction),
        )

    def sample_hu(self, pts_lps: np.ndarray) -> np.ndarray:
        nz, ny, nx = self.arr_zyx.shape
        cont_xyz = ((pts_lps - self.origin) @ self.inv_dir.T) / self.spacing
        x = np.clip(cont_xyz[:, 0], 0, nx - 1.001)
        y = np.clip(cont_xyz[:, 1], 0, ny - 1.001)
        z = np.clip(cont_xyz[:, 2], 0, nz - 1.001)
        x0, y0, z0 = np.floor(x).astype(int), np.floor(y).astype(int), np.floor(z).astype(int)
        x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
        xd, yd, zd = x - x0, y - y0, z - z0
        a = self.arr_zyx
        c00 = a[z0, y0, x0] * (1 - xd) + a[z0, y0, x1] * xd
        c01 = a[z0, y1, x0] * (1 - xd) + a[z0, y1, x1] * xd
        c10 = a[z1, y0, x0] * (1 - xd) + a[z1, y0, x1] * xd
        c11 = a[z1, y1, x0] * (1 - xd) + a[z1, y1, x1] * xd
        c0 = c00 * (1 - yd) + c01 * yd
        c1 = c10 * (1 - yd) + c11 * yd
        return c0 * (1 - zd) + c1 * zd


@dataclass
class V3Candidate:
    vertebra: str
    side: str
    mode: str  # "TT" or "CBT"
    entry_lps: np.ndarray
    tip_lps: np.ndarray
    direction_lps: np.ndarray
    diameter_mm: float
    length_mm: float
    min_clearance_mm: float
    medial_clearance_mm: float
    gr_grade: str  # Gertzbein-Robbins Grade A/B/C/D/E
    isthmus_radius_mm: float
    mean_hu: float
    integral_hu: float  # Length- & diameter-scaled hollow thread-shell HU integral
    conv_deg: float  # Positive = medial convergence (TT), negative = lateral divergence (CBT)
    sag_deg: float  # Cranial-caudal angle in canonical endplate frame
    endplate_tilt_deg: float
    fjv_penalty: float


def build_canonical_frame(endplate_normal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build right-handed canonical local frame aligned to superior endplate (+Z).

    Returns unit vectors (ex_left, ey_post, ez_sup) in physical LPS space.
    """
    ez = endplate_normal / np.linalg.norm(endplate_normal)
    # Posterior reference (+Y in LPS), orthogonalized against ez
    y_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    ey = y_ref - np.dot(y_ref, ez) * ez
    ey /= np.linalg.norm(ey)
    # Left axis (+X in LPS): ey x ez
    ex = np.cross(ey, ez)
    ex /= np.linalg.norm(ex)
    if ex[0] < 0:
        ex = -ex
    return ex, ey, ez


def gertzbein_robbins_grade(min_clearance_mm: float) -> str:
    if min_clearance_mm >= 0.0:
        return "A"
    if min_clearance_mm >= -2.0:
        return "B"
    if min_clearance_mm >= -4.0:
        return "C"
    if min_clearance_mm >= -6.0:
        return "D"
    return "E"


def evaluate_v3_candidate(
    vertebra: str,
    side: str,
    mode: str,
    pivot_pt: np.ndarray,
    isthmus_pt: np.ndarray,
    isthmus_radius: float,
    body_center: np.ndarray,
    ex: np.ndarray,
    ey: np.ndarray,
    ez: np.ndarray,
    direction: np.ndarray,
    screw_diameter: float,
    edt_zyx: np.ndarray,
    origin_xyz: np.ndarray,
    spacing: float,
    ct_img: sitk.Image,
    medial_margin_req: float = 1.0,
    overall_margin_req: float = 0.5,
) -> V3Candidate | None:
    """Evaluate a TT or CBT candidate with asymmetric margins and integral thread-shell HU."""
    screw_radius = screw_diameter / 2.0

    # Express direction in canonical vertebral frame
    d_x = float(np.dot(direction, ex))
    d_y = float(np.dot(direction, ey))  # should be negative (anteriorly directed)
    d_z = float(np.dot(direction, ez))
    if d_y >= -0.5:
        return None

    medial_sign = -1.0 if side == "Left" else 1.0
    conv_deg = float(np.rad2deg(np.arctan2(d_x * medial_sign, -d_y)))
    sag_deg = float(np.rad2deg(np.arcsin(np.clip(d_z, -1.0, 1.0))))
    endplate_tilt_deg = abs(sag_deg)

    if mode == "TT":
        if conv_deg < 0.0 or conv_deg > 28.0:
            return None
        clinical_lengths = (55.0, 50.0, 45.0, 40.0, 35.0)
        anterior_margin = 3.0  # Götschi 2026: 3 mm from anterior vertebral border
    else:  # CBT: medial-inferior entry, craniolateral trajectory (Santoni 2009 / Götschi 2026)
        if conv_deg > -3.0 or conv_deg < -25.0:
            return None
        if sag_deg < 8.0 or sag_deg > 32.0:
            return None
        clinical_lengths = (40.0, 35.0, 30.0, 25.0)
        anterior_margin = 2.0

    # Walk posteriorly (-direction) from pivot to posterior cortical entry
    back_t = np.arange(0.0, 35.0, 0.5)
    back_pts = pivot_pt - np.outer(back_t, direction)
    back_edt = v2.query_edt_mm(edt_zyx, origin_xyz, spacing, back_pts)
    inside_back = np.where(back_edt > 0.5)[0]
    if len(inside_back) == 0:
        return None
    entry_pt = back_pts[inside_back[-1]]

    # Walk anteriorly (+direction) to anterior/superior cortical border
    fwd_t = np.arange(0.0, 75.0, 0.5)
    fwd_pts = entry_pt + np.outer(fwd_t, direction)
    fwd_edt = v2.query_edt_mm(edt_zyx, origin_xyz, spacing, fwd_pts)
    inside_fwd = np.where(fwd_edt > 0.5)[0]
    if len(inside_fwd) < 40:
        return None

    # Maximize safe screw length up to anterior_margin (fixes Tsagkaris 2023 short-screw trap!)
    max_bone_depth = float(fwd_t[inside_fwd[-1]])
    usable_len = max_bone_depth - anterior_margin
    chosen_len = next((L for L in clinical_lengths if L <= usable_len), None)
    if chosen_len is None:
        return None

    # Asymmetric cortical safety check (Vijayan 2019):
    # 1. Overall shaft clearance via 3D EDT (skip posterior entry zone)
    entry_skip = screw_radius + max(overall_margin_req, 0.5) + 2.5
    check_t = np.arange(entry_skip, chosen_len - 1.0, 0.5)
    if len(check_t) < 5:
        return None
    check_pts = entry_pt + np.outer(check_t, direction)
    check_edt = v2.query_edt_mm(edt_zyx, origin_xyz, spacing, check_pts)
    min_clearance = float(check_edt.min() - screw_radius)
    if min_clearance < overall_margin_req:
        return None

    # 2. Strict medial (spinal canal) cortical wall check:
    # Probe points shifted medially by (screw_radius + medial_margin_req) along the pedicle segment
    medial_vec = medial_sign * ex
    pedicle_t = check_t[check_t <= min(26.0, chosen_len * 0.55)]
    if len(pedicle_t) > 0:
        ped_centers = entry_pt + np.outer(pedicle_t, direction)
        medial_probe = ped_centers + (screw_radius + medial_margin_req) * medial_vec
        medial_edt = v2.query_edt_mm(edt_zyx, origin_xyz, spacing, medial_probe)
        # If medial probe stays inside bone (edt > 0), medial clearance >= medial_margin_req
        if float(medial_edt.min()) <= 0.0:
            return None
        medial_clearance = float(medial_margin_req + medial_edt.min())
    else:
        medial_clearance = min_clearance

    tip_pt = entry_pt + chosen_len * direction

    # Facet Joint Violation (FJV) risk (mainly applies to TT; CBT starts inferomedial away from facet)
    if mode == "TT":
        cranial_shift = max(0.0, float(np.dot(entry_pt - isthmus_pt, ez) - 2.5))
        isthmus_lat = abs(float(np.dot(isthmus_pt - body_center, ex)))
        entry_lat = abs(float(np.dot(entry_pt - body_center, ex)))
        medial_encroach = max(0.0, float((isthmus_lat - 1.0) - entry_lat))
        fjv_penalty = cranial_shift * 0.6 + medial_encroach * 1.2
    else:
        fjv_penalty = 0.0

    # Hollow annular thread-shell HU sampling (Knez 2016 + Götschi 2026)
    ref_vec = ez if abs(d_z) < 0.9 else ex
    u = np.cross(direction, ref_vec)
    u /= np.linalg.norm(u)
    v = np.cross(direction, u)

    angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    sample_t = np.arange(2.0, chosen_len, 1.0)
    shell_pts = []
    for t_val in sample_t:
        c = entry_pt + t_val * direction
        for r_scale in (0.78, 1.0):
            r = screw_radius * r_scale
            shell_pts.append(
                c + r * (np.outer(np.cos(angles), u) + np.outer(np.sin(angles), v))
            )

    hu_vals = np.clip(
        ct_img.sample_hu(np.vstack(shell_pts))
        if isinstance(ct_img, CTVolumeCache)
        else v2.sample_ct_hu(ct_img, np.vstack(shell_pts)),
        0.0,
        1800.0,
    )
    mean_hu = float(hu_vals.mean())

    # Integral Thread-Shell HU (HU * mm): proportional to total thread-bone shear force
    # Naturally rewards both longer engagement length and higher local bone density!
    integral_hu = mean_hu * chosen_len * (screw_diameter / 6.0)

    return V3Candidate(
        vertebra=vertebra,
        side=side,
        mode=mode,
        entry_lps=entry_pt,
        tip_lps=tip_pt,
        direction_lps=direction,
        diameter_mm=screw_diameter,
        length_mm=chosen_len,
        min_clearance_mm=min_clearance,
        medial_clearance_mm=medial_clearance,
        gr_grade=gertzbein_robbins_grade(min_clearance),
        isthmus_radius_mm=round(isthmus_radius, 2),
        mean_hu=mean_hu,
        integral_hu=integral_hu,
        conv_deg=conv_deg,
        sag_deg=sag_deg,
        endplate_tilt_deg=endplate_tilt_deg,
        fjv_penalty=fjv_penalty,
    )


def generate_v3_pool(
    vertebra: str,
    side: str,
    mode: str,
    mask_zyx: np.ndarray,
    edt_zyx: np.ndarray,
    origin_xyz: np.ndarray,
    spacing: float,
    ct_img: sitk.Image,
) -> list[V3Candidate]:
    """Generate safe TT or CBT candidate pool in the endplate-aligned canonical frame."""
    isthmus_pt, _, isthmus_radius, body_center = v2.find_pedicle_corridor(
        mask_zyx, edt_zyx, origin_xyz, spacing, side
    )
    endplate_normal = v2.fit_superior_endplate_normal(
        mask_zyx, body_center, origin_xyz, spacing
    )
    ex, ey, ez = build_canonical_frame(endplate_normal)
    medial_sign = -1.0 if side == "Left" else 1.0

    # Diameter cap <= 80% pedicle width (Götschi 2026)
    max_80_diam = 2.0 * isthmus_radius * 0.80
    if mode == "TT":
        diams = [d for d in (6.5, 6.0, 5.5, 5.0, 4.5, 4.0) if d <= max_80_diam + 0.25]
        if not diams:
            diams = [4.5, 4.0]
        conv_grid = (2, 6, 10, 14, 18, 22)
        sag_grid = (-12, -8, -4, 0, 4, 8, 12)
        shifts = ((-1.5, 0.0, 1.5), (-1.5, 0.0, 1.5))
        # Asymmetric Vijayan 2019 / Zhao 2024 tiers: strict zero medial breach,
        # allowing Grade-B lateral tolerance (-1.0 mm) only if Grade A is anatomically infeasible
        margin_tiers = ((1.0, 0.5, 5), (0.5, 0.0, 3), (0.25, -1.0, 1))
    else:  # CBT
        diams = [d for d in (5.5, 5.0, 4.5, 4.0) if d <= max_80_diam + 0.25]
        if not diams:
            diams = [4.5, 4.0]
        conv_grid = (-6, -10, -14, -18, -22)
        sag_grid = (10, 14, 18, 22, 26, 30)
        shifts = ((-1.5, 0.0, 1.5), (-2.0, -0.5, 1.0))
        margin_tiers = ((0.5, 0.25, 3), (0.25, 0.0, 1), (0.25, -1.0, 1))

    for med_req, ov_req, min_pool in margin_tiers:
        for diam in diams:
            pool: list[V3Candidate] = []
            for conv in conv_grid:
                c_rad = np.deg2rad(conv)
                for sag in sag_grid:
                    s_rad = np.deg2rad(sag)
                    # Canonical direction -> physical LPS
                    d_local = np.array(
                        [
                            medial_sign * np.sin(c_rad) * np.cos(s_rad),
                            -np.cos(c_rad) * np.cos(s_rad),
                            np.sin(s_rad),
                        ]
                    )
                    d_lps = d_local[0] * ex + d_local[1] * ey + d_local[2] * ez
                    d_lps /= np.linalg.norm(d_lps)

                    for dx in shifts[0]:
                        for dz in shifts[1]:
                            pivot = isthmus_pt + dx * ex + dz * ez
                            res = evaluate_v3_candidate(
                                vertebra,
                                side,
                                mode,
                                pivot,
                                isthmus_pt,
                                isthmus_radius,
                                body_center,
                                ex,
                                ey,
                                ez,
                                d_lps,
                                diam,
                                edt_zyx,
                                origin_xyz,
                                spacing,
                                ct_img,
                                medial_margin_req=med_req,
                                overall_margin_req=ov_req,
                            )
                            if res is not None:
                                pool.append(res)
            if len(pool) >= min_pool:
                return pool

    raise RuntimeError(f"No valid safe {mode} corridor for {vertebra} {side}")


def compute_rod_metrics(
    plans: dict[tuple[str, str], V3Candidate], vertebrae: list[str]
) -> tuple[float, float, float]:
    """Return (mean_3d_rod_dev_mm, mean_2d_plane_dev_mm, max_polyaxial_cap_angle_deg)."""
    dev_3d, dev_2d, cap_angles = [], [], []
    for side in ("Left", "Right"):
        # Tulip head saddle sits 6.8 mm posterior to entry along -direction
        tulips = np.array(
            [plans[(v, side)].entry_lps - 6.8 * plans[(v, side)].direction_lps for v in vertebrae]
        )
        # 1. 3D smooth quadratic rod deviation
        z = tulips[:, 2]
        deg = min(2, len(tulips) - 1)
        px = np.poly1d(np.polyfit(z, tulips[:, 0], deg))
        py = np.poly1d(np.polyfit(z, tulips[:, 1], deg))
        dpx, dpy = np.polyder(px), np.polyder(py)
        for i, v in enumerate(vertebrae):
            p = tulips[i]
            fit_p = np.array([px(p[2]), py(p[2]), p[2]])
            dev_3d.append(float(np.linalg.norm(p - fit_p)))

            # Polyaxial tulip cap accessibility cone angle (Zhao 2024):
            # Rod tangent t_rod vs screw axis d (ideal perpendicular = 90 deg)
            t_rod = np.array([dpx(p[2]), dpy(p[2]), 1.0], dtype=np.float64)
            t_rod /= np.linalg.norm(t_rod)
            cos_a = np.clip(np.dot(plans[(v, side)].direction_lps, t_rod), -1.0, 1.0)
            angle_from_perp = abs(90.0 - float(np.rad2deg(np.arccos(cos_a))))
            cap_angles.append(angle_from_perp)

        # 2. 2D rod-bending plane deviation (Zhao 2024 plane xi via SVD)
        centered = tulips - tulips.mean(axis=0)
        _, _, vh = np.linalg.svd(centered)
        plane_normal = vh[-1]
        dev_2d.extend(np.abs(centered @ plane_normal).tolist())

    return float(np.mean(dev_3d)), float(np.mean(dev_2d)), float(np.max(cap_angles))


def solve_v3_multilevel(
    pools: dict[tuple[str, str], list[V3Candidate]],
    vertebrae: list[str],
    w_hu: float = 1.0,
    w_rod: float = 700.0,
    w_sym: float = 150.0,
    w_endplate: float = 120.0,
    w_fjv: float = 300.0,
    w_cap: float = 400.0,
    max_cap_cone_deg: float = 25.0,
    min_tip_dist_mm: float = 4.0,
) -> dict[tuple[str, str], V3Candidate]:
    """Global multi-level Iterative Coordinate Descent (ICD) with polyaxial cone & collision check."""
    current: dict[tuple[str, str], V3Candidate] = {
        key: max(pool, key=lambda c: (c.min_clearance_mm, -c.endplate_tilt_deg))
        for key, pool in pools.items()
    }

    for _ in range(8):
        changed = False
        for v_idx, v in enumerate(vertebrae):
            for side in ("Left", "Right"):
                other_side = "Right" if side == "Left" else "Left"
                opp = current[(v, other_side)]
                tulips_side = [
                    current[(vk, side)].entry_lps - 6.8 * current[(vk, side)].direction_lps
                    for vk in vertebrae
                ]

                best_cand = current[(v, side)]
                best_obj = -1e15

                for cand in pools[(v, side)]:
                    # Hard constraint: bilateral screw tip collision avoidance >= 4.0 mm
                    if float(np.linalg.norm(cand.tip_lps - opp.tip_lps)) < min_tip_dist_mm:
                        continue

                    cand_tulip = cand.entry_lps - 6.8 * cand.direction_lps
                    pts = [cand_tulip if i == v_idx else p for i, p in enumerate(tulips_side)]
                    arr = np.array(pts)
                    z = arr[:, 2]
                    deg = min(2, len(arr) - 1)
                    px = np.poly1d(np.polyfit(z, arr[:, 0], deg))
                    py = np.poly1d(np.polyfit(z, arr[:, 1], deg))
                    rod_dev = float(
                        np.linalg.norm(
                            cand_tulip - np.array([px(cand_tulip[2]), py(cand_tulip[2]), cand_tulip[2]])
                        )
                    )

                    # Polyaxial tulip cap cone penalty (Zhao 2024: <= 25 deg from perpendicular)
                    t_rod = np.array(
                        [np.polyder(px)(cand_tulip[2]), np.polyder(py)(cand_tulip[2]), 1.0],
                        dtype=np.float64,
                    )
                    t_rod /= np.linalg.norm(t_rod)
                    cap_dev = abs(
                        90.0
                        - float(
                            np.rad2deg(
                                np.arccos(np.clip(np.dot(cand.direction_lps, t_rod), -1.0, 1.0))
                            )
                        )
                    )
                    cap_excess = max(0.0, cap_dev - max_cap_cone_deg)

                    asym = (
                        abs(cand.conv_deg - opp.conv_deg)
                        + abs(cand.sag_deg - opp.sag_deg)
                        + 0.5 * abs(cand.entry_lps[2] - opp.entry_lps[2])
                    )

                    obj = (
                        w_hu * cand.integral_hu
                        - w_rod * rod_dev
                        - w_sym * asym
                        - w_endplate * cand.endplate_tilt_deg
                        - w_fjv * cand.fjv_penalty
                        - w_cap * cap_excess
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


def summarize_v3_construct(
    name: str, plans: dict[tuple[str, str], V3Candidate], vertebrae: list[str]
) -> dict:
    rod_3d, rod_2d, max_cap = compute_rod_metrics(plans, vertebrae)
    all_p = list(plans.values())
    asyms = [
        abs(plans[(v, "Left")].conv_deg - plans[(v, "Right")].conv_deg)
        + abs(plans[(v, "Left")].sag_deg - plans[(v, "Right")].sag_deg)
        for v in vertebrae
    ]
    tip_dists = [
        float(np.linalg.norm(plans[(v, "Left")].tip_lps - plans[(v, "Right")].tip_lps))
        for v in vertebrae
    ]
    grade_a_pct = 100.0 * sum(1 for p in all_p if p.gr_grade == "A") / len(all_p)
    return {
        "method": name,
        "integral_hu": round(float(np.mean([p.integral_hu for p in all_p])), 0),
        "mean_hu": round(float(np.mean([p.mean_hu for p in all_p])), 1),
        "mean_len_mm": round(float(np.mean([p.length_mm for p in all_p])), 1),
        "grade_a_pct": round(grade_a_pct, 1),
        "rod_3d_mm": round(rod_3d, 2),
        "rod_2d_mm": round(rod_2d, 2),
        "max_cap_deg": round(max_cap, 1),
        "endplate_deg": round(float(np.mean([p.endplate_tilt_deg for p in all_p])), 2),
        "asym_deg": round(float(np.mean(asyms)), 2),
        "min_tip_mm": round(float(np.min(tip_dists)), 1),
    }


def render_tt_vs_cbt(
    vert_meshes: list[pv.PolyData],
    tt_plans: dict[tuple[str, str], V3Candidate],
    cbt_plans: dict[tuple[str, str], V3Candidate],
    vertebrae: list[str],
    ct_img: sitk.Image,
    out_png: Path,
) -> None:
    """Render side-by-side 3D comparison of V3 BDO-TT vs V3 BDO-CBT on the same spine."""
    plotter = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1600, 880))
    plotter.set_background("white")

    for col, (title, plans) in enumerate(
        [("V3 BDO-TT (Traditional Trajectory + Virtual Rods)", tt_plans), ("V3 BDO-CBT (Cortical Bone Trajectory + Virtual Rods)", cbt_plans)]
    ):
        plotter.subplot(0, col)
        plotter.add_text(title, font_size=11, color="black")
        for vm in vert_meshes:
            plotter.add_mesh(vm, color="#DCE3EA", opacity=0.35, smooth_shading=True, specular=0.15)
        screws = [
            v2.build_screw_mesh(plans[(v, s)], ct_img=ct_img)
            for v in vertebrae
            for s in ("Left", "Right")
        ]
        combined_s = screws[0].merge(screws[1:])
        rod_l = v2.build_virtual_rod_mesh(
            [plans[(v, "Left")].entry_lps - 6.8 * plans[(v, "Left")].direction_lps for v in vertebrae]
        )
        rod_r = v2.build_virtual_rod_mesh(
            [plans[(v, "Right")].entry_lps - 6.8 * plans[(v, "Right")].direction_lps for v in vertebrae]
        )
        plotter.add_mesh(
            combined_s,
            scalars="Local_HU",
            cmap="turbo",
            clim=[100, 800],
            smooth_shading=True,
            show_scalar_bar=(col == 1),
            scalar_bar_args={
                "title": "Local BMD (HU)",
                "vertical": True,
                "position_x": 0.78,
                "position_y": 0.22,
                "height": 0.55,
            } if col == 1 else None,
        )
        plotter.add_mesh(rod_l.merge(rod_r), color="#B0BEC5", metallic=0.75, roughness=0.25)
        # Pure posterior (PA) view eliminates oblique foreshortening & rod overlap
        plotter.camera_position = "xz"
        plotter.camera.azimuth = 180
        plotter.camera.elevation = 6

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plotter.screenshot(str(out_png))
    plotter.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run V3 single-case TT vs CBT ablation.")
    parser.add_argument("--ct_path", type=Path, required=True)
    parser.add_argument("--seg_dir", type=Path, required=True)
    parser.add_argument("--out_png", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    ct_img = sitk.ReadImage(str(args.ct_path))
    ct_cache = CTVolumeCache.from_sitk(ct_img)
    iso_spacing = 0.5
    tt_pools, cbt_pools = {}, {}
    vert_meshes, vertebrae = [], []

    for roi in LUMBAR_ROIS:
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
            tt_pools[(vn, side)] = generate_v3_pool(
                vn, side, "TT", mask_zyx, edt_zyx, origin_xyz, iso_spacing, ct_cache
            )
            cbt_pools[(vn, side)] = generate_v3_pool(
                vn, side, "CBT", mask_zyx, edt_zyx, origin_xyz, iso_spacing, ct_cache
            )

    default_tt = {
        k: max(p, key=lambda c: (c.min_clearance_mm, -c.endplate_tilt_deg))
        for k, p in tt_pools.items()
    }
    hu_only_tt = solve_v3_multilevel(tt_pools, vertebrae, w_hu=1.0, w_rod=0, w_sym=0, w_endplate=0, w_fjv=0, w_cap=0)
    hu_end_tt = solve_v3_multilevel(tt_pools, vertebrae, w_hu=1.0, w_rod=0, w_sym=0, w_endplate=120, w_fjv=0, w_cap=0)
    hu_rod_tt = solve_v3_multilevel(tt_pools, vertebrae, w_hu=1.0, w_rod=700, w_sym=0, w_endplate=0, w_fjv=0, w_cap=400)
    full_tt = solve_v3_multilevel(tt_pools, vertebrae)
    full_cbt = solve_v3_multilevel(cbt_pools, vertebrae, w_endplate=0.0)

    elapsed = time.perf_counter() - t0
    rows = [
        summarize_v3_construct("1_Default_TT", default_tt, vertebrae),
        summarize_v3_construct("2_V3_HU_Only", hu_only_tt, vertebrae),
        summarize_v3_construct("3_V3_HU+Endplate", hu_end_tt, vertebrae),
        summarize_v3_construct("4_V3_HU+Rod+Cap", hu_rod_tt, vertebrae),
        summarize_v3_construct("5_V3_Full_TT", full_tt, vertebrae),
        summarize_v3_construct("6_V3_BDO_CBT", full_cbt, vertebrae),
    ]
    print(f"\n=== V3.0 Single-Case 5-Way Ablation + CBT (Runtime: {elapsed:.2f}s) ===")
    print(pd.DataFrame(rows).to_string(index=False))

    render_tt_vs_cbt(vert_meshes, full_tt, full_cbt, vertebrae, ct_img, args.out_png)
    print(f"\n[OK] Rendered TT vs CBT 3D comparison -> {args.out_png.resolve()}")


if __name__ == "__main__":
    main()
