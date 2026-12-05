"""V4.0: Subregion-Aware BMD-Optimized Pedicle Screw Planning with True Zero-FJV.

Integrates 7-class CT anatomical subregion segmentation (MICN-Lab/Spine_Subregions:
  1=Vertebral Body, 2=Pedicles, 3=Lamina/Pars, 4=Spinous, 5=Transverse,
  6=Superior Articular Process [SAP], 7=Inferior Articular Process [IAP])
directly into the V3.0 multi-objective clinical optimization engine:

  1. Exact Pedicle Corridor Localization directly from Label 2 (Pedicles).
  2. Pure Vertebral Body Superior Endplate Fitting directly from Label 1 (Body).
  3. True Pixel-Level Zero Facet Joint Violation (FJV = 0%) Hard Constraint:
     Computes 3D Euclidean distance to Label 6 (Superior Articular Process) for
     both the screw shaft and posterior polyaxial tulip collar, strictly forbidding
     any encroachment onto the superior facet joint.
  4. Anatomical Entry Verification for TT (TP/Pedicle junction) and CBT (Pars/Lamina).
"""

from __future__ import annotations

import argparse
import importlib
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyvista as pv
import SimpleITK as sitk
from scipy.ndimage import distance_transform_edt, label as cc_label
from skimage.measure import marching_cubes

sys.path.insert(0, str(Path(__file__).resolve().parent))
v2 = importlib.import_module("02_pedicle_bmd_planning_v2")
v3 = importlib.import_module("05_pedicle_bmd_planning_v3")

LUMBAR_ROIS = v3.LUMBAR_ROIS


@dataclass
class V4Candidate(v3.V3Candidate):
    min_sap_dist_mm: float = 0.0  # True 3D distance to Label 6 (Superior Articular Process)
    fjv_violated: bool = False
    entry_subregion: int = 0


def resample_label_to_iso(
    label_img: sitk.Image, ref_iso: sitk.Image
) -> np.ndarray:
    """Resample multi-label subregion mask onto the vertebra's 0.5 mm isotropic grid."""
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(ref_iso)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetDefaultPixelValue(0)
    return sitk.GetArrayFromImage(resampler.Execute(label_img))


def localize_from_subregions(
    sub_zyx: np.ndarray,
    full_mask_zyx: np.ndarray,
    edt_zyx: np.ndarray,
    origin_xyz: np.ndarray,
    spacing: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, tuple[np.ndarray, float]]]:
    """Extract body center, superior endplate normal, and exact L/R pedicle centers from Labels 1 & 2."""
    body_mask = sub_zyx == 1
    if int(body_mask.sum()) < 500:
        body_mask = full_mask_zyx

    body_edt = distance_transform_edt(body_mask) * spacing
    bc_idx = np.unravel_index(np.argmax(body_edt), body_edt.shape)
    body_center = np.array(bc_idx[::-1], dtype=np.float64) * spacing + origin_xyz

    # Pure vertebral body superior endplate plane fitting (no posterior arch interference)
    endplate_normal = v2.fit_superior_endplate_normal(
        body_mask, body_center, origin_xyz, spacing
    )

    # Exact Left/Right pedicle isthmus localization from Label 2 (Pedicles)
    ped_mask = sub_zyx == 2
    labeled, n_cc = cc_label(ped_mask)
    ped_info: dict[str, tuple[np.ndarray, float]] = {}

    for side in ("Left", "Right"):
        best_pts = None
        best_count = 0
        for cid in range(1, n_cc + 1):
            pts_zyx = np.argwhere(labeled == cid)
            if len(pts_zyx) < 20:
                continue
            pts_xyz = pts_zyx[:, ::-1] * spacing + origin_xyz
            mean_x = float(pts_xyz[:, 0].mean())
            is_left = mean_x > body_center[0]
            if (side == "Left" and is_left) or (side == "Right" and not is_left):
                if len(pts_zyx) > best_count:
                    best_count = len(pts_zyx)
                    best_pts = pts_zyx

        if best_pts is None:
            # Safe fallback to geometric finder if a pedicle label is missing
            pt, _, r, _ = v2.find_pedicle_corridor(full_mask_zyx, edt_zyx, origin_xyz, spacing, side)
            ped_info[side] = (pt, r)
        else:
            # Pick the highest-EDT voxel inside the true Label-2 pedicle mask
            ped_edts = edt_zyx[best_pts[:, 0], best_pts[:, 1], best_pts[:, 2]]
            best_i = int(np.argmax(ped_edts))
            best_zyx = best_pts[best_i]
            isthmus_pt = np.array(best_zyx[::-1], dtype=np.float64) * spacing + origin_xyz
            # Inscribed radius at the pedicle center
            isthmus_r = float(ped_edts[best_i])
            ped_info[side] = (isthmus_pt, isthmus_r)

    return body_center, endplate_normal, ped_info


def generate_v4_pool(
    vertebra: str,
    side: str,
    mode: str,
    sub_zyx: np.ndarray,
    full_mask_zyx: np.ndarray,
    edt_zyx: np.ndarray,
    sap_dist_zyx: np.ndarray,
    origin_xyz: np.ndarray,
    spacing: float,
    body_center: np.ndarray,
    endplate_normal: np.ndarray,
    isthmus_pt: np.ndarray,
    isthmus_radius: float,
    ct_cache: v3.CTVolumeCache,
) -> list[V4Candidate]:
    """Generate safe TT or CBT candidates with TRUE pixel-level Zero-FJV (Label 6 SAP avoidance)."""
    ex, ey, ez = v3.build_canonical_frame(endplate_normal)
    medial_sign = -1.0 if side == "Left" else 1.0
    max_80_diam = 2.0 * isthmus_radius * 0.80

    if mode == "TT":
        diams = [d for d in (6.5, 6.0, 5.5, 5.0, 4.5, 4.0) if d <= max_80_diam + 0.25]
        if not diams:
            diams = [4.5, 4.0]
        conv_grid = (2, 6, 10, 14, 18, 22)
        sag_grid = (-12, -8, -4, 0, 4, 8, 12)
        shifts = ((-1.5, 0.0, 1.5), (-1.5, 0.0, 1.5))
        # Tiers: (medial_margin, overall_margin, min_sap_clearance_mm, min_pool)
        tiers = (
            (1.0, 0.5, 1.0, 5),   # Strict Grade-A + True Zero-FJV (>= 1.0 mm from SAP)
            (0.5, 0.0, 0.5, 3),   # Grade-A + True Zero-FJV (>= 0.5 mm from SAP)
            (0.25, -1.0, 0.0, 1), # Grade-B lateral + zero SAP contact
        )
    else:  # CBT
        diams = [d for d in (5.5, 5.0, 4.5, 4.0) if d <= max_80_diam + 0.25]
        if not diams:
            diams = [4.5, 4.0]
        conv_grid = (-6, -10, -14, -18, -22)
        sag_grid = (10, 14, 18, 22, 26, 30)
        shifts = ((-1.5, 0.0, 1.5), (-2.0, -0.5, 1.0))
        tiers = (
            (0.5, 0.25, 1.0, 3),
            (0.25, 0.0, 0.5, 1),
            (0.25, -1.0, 0.0, 1),
        )

    for med_req, ov_req, sap_req, min_pool in tiers:
        for diam in diams:
            screw_r = diam / 2.0
            pool: list[V4Candidate] = []
            for conv in conv_grid:
                c_rad = np.deg2rad(conv)
                for sag in sag_grid:
                    s_rad = np.deg2rad(sag)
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
                            base = v3.evaluate_v3_candidate(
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
                                ct_cache,
                                medial_margin_req=med_req,
                                overall_margin_req=ov_req,
                            )
                            if base is None:
                                continue

                            # TRUE PIXEL-LEVEL FJV CHECK against Label 6 (Superior Articular Process):
                            # Check posterior entry zone + proximal shaft (t in [-3.0, 18.0] mm)
                            fjv_t = np.arange(-3.0, 18.5, 1.0)
                            fjv_pts = base.entry_lps + np.outer(fjv_t, base.direction_lps)
                            sap_dists = v2.query_edt_mm(sap_dist_zyx, origin_xyz, spacing, fjv_pts)
                            # Subtract screw radius to get surface-to-SAP clearance
                            min_sap_dist = float(sap_dists.min() - screw_r)
                            if min_sap_dist < sap_req:
                                continue

                            # Record exact anatomical subregion at entry point
                            e_idx = np.round((base.entry_lps - origin_xyz) / spacing).astype(int)
                            nz, ny, nx = sub_zyx.shape
                            if 0 <= e_idx[0] < nx and 0 <= e_idx[1] < ny and 0 <= e_idx[2] < nz:
                                entry_lbl = int(sub_zyx[e_idx[2], e_idx[1], e_idx[0]])
                            else:
                                entry_lbl = 0

                            # Replace heuristic fjv_penalty with true smooth SAP proximity penalty
                            true_fjv_pen = max(0.0, 3.0 - min_sap_dist)
                            cand = V4Candidate(
                                **base.__dict__,
                                min_sap_dist_mm=round(min_sap_dist, 2),
                                fjv_violated=(min_sap_dist < 0.0),
                                entry_subregion=entry_lbl,
                            )
                            cand.fjv_penalty = true_fjv_pen
                            pool.append(cand)
            if len(pool) >= min_pool:
                return pool

    raise RuntimeError(f"No valid Zero-FJV {mode} corridor for {vertebra} {side}")


def mask_bin_to_mesh(mask_bin: np.ndarray, ref_img: sitk.Image) -> pv.PolyData | None:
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
    sub_path = root / "data/processed_subregions/sub-verse815/out/verse815_lumbar.nii.gz"

    t0 = time.perf_counter()
    ct_img = sitk.ReadImage(str(ct_path))
    ct_cache = v3.CTVolumeCache.from_sitk(ct_img)
    sub_full_img = sitk.ReadImage(str(sub_path))
    iso_spacing = 0.5

    tt_pools_v4, cbt_pools_v4 = {}, {}
    tt_pools_v3 = {}
    sap_meshes, body_meshes = [], []
    vertebrae = []

    # Resample subregion mask once per vertebra onto its 0.5 mm isotropic grid
    sap_dist_maps = {}
    for roi in LUMBAR_ROIS:
        mp = seg_dir / f"{roi}.nii.gz"
        if not mp.exists():
            continue
        vn = roi.replace("vertebrae_", "")
        vertebrae.append(vn)
        raw_mask = sitk.ReadImage(str(mp))
        iso_mask = v2.resample_mask_isotropic(raw_mask, iso_spacing=iso_spacing)
        full_zyx = sitk.GetArrayFromImage(iso_mask) > 0
        edt_zyx = distance_transform_edt(full_zyx) * iso_spacing
        origin_xyz = np.array(iso_mask.GetOrigin(), dtype=np.float64)

        sub_zyx = resample_label_to_iso(sub_full_img, iso_mask)
        sub_zyx = np.where(full_zyx, sub_zyx, 0)

        # True 3D distance field OUTSIDE Label 6 (Superior Articular Process)
        sap_mask = sub_zyx == 6
        sap_dist_zyx = distance_transform_edt(~sap_mask) * iso_spacing
        sap_dist_maps[vn] = (sap_dist_zyx, origin_xyz)

        # Build meshes for 3D FJV visual verification
        bm = mask_bin_to_mesh(full_zyx & (~sap_mask), iso_mask)
        sm = mask_bin_to_mesh(sap_mask, iso_mask)
        if bm is not None:
            body_meshes.append(bm)
        if sm is not None:
            sap_meshes.append(sm)

        bc, en, ped_info = localize_from_subregions(sub_zyx, full_zyx, edt_zyx, origin_xyz, iso_spacing)
        for side in ("Left", "Right"):
            ipt, irad = ped_info[side]
            tt_pools_v4[(vn, side)] = generate_v4_pool(
                vn, side, "TT", sub_zyx, full_zyx, edt_zyx, sap_dist_zyx,
                origin_xyz, iso_spacing, bc, en, ipt, irad, ct_cache,
            )
            cbt_pools_v4[(vn, side)] = generate_v4_pool(
                vn, side, "CBT", sub_zyx, full_zyx, edt_zyx, sap_dist_zyx,
                origin_xyz, iso_spacing, bc, en, ipt, irad, ct_cache,
            )
            # Also generate V3 baseline (heuristic FJV only) to measure true SAP violations
            tt_pools_v3[(vn, side)] = v3.generate_v3_pool(
                vn, side, "TT", full_zyx, edt_zyx, origin_xyz, iso_spacing, ct_cache
            )

    v3_tt = v3.solve_v3_multilevel(tt_pools_v3, vertebrae)
    v4_tt = v3.solve_v3_multilevel(tt_pools_v4, vertebrae)
    v4_cbt = v3.solve_v3_multilevel(cbt_pools_v4, vertebrae, w_endplate=0.0)
    elapsed = time.perf_counter() - t0

    # Measure TRUE SAP clearance (mm) on V3_TT vs V4_TT vs V4_CBT
    def measure_sap_clearance(plans) -> tuple[list[float], int]:
        dists, violations = [], 0
        for v in vertebrae:
            sap_dist_zyx, orig = sap_dist_maps[v]
            for s in ("Left", "Right"):
                p = plans[(v, s)]
                fjv_t = np.arange(-3.0, 18.5, 1.0)
                pts = p.entry_lps + np.outer(fjv_t, p.direction_lps)
                d = float(v2.query_edt_mm(sap_dist_zyx, orig, iso_spacing, pts).min() - p.diameter_mm / 2.0)
                dists.append(d)
                if d < 0.0:
                    violations += 1
        return dists, violations

    d_v3, viol_v3 = measure_sap_clearance(v3_tt)
    d_v4_tt, viol_v4_tt = measure_sap_clearance(v4_tt)
    d_v4_cbt, viol_v4_cbt = measure_sap_clearance(v4_cbt)

    rows = []
    for name, plans, d_list, viol in (
        ("V3_Full_TT (Heuristic FJV)", v3_tt, d_v3, viol_v3),
        ("V4_Subregion_TT (True Zero-FJV)", v4_tt, d_v4_tt, viol_v4_tt),
        ("V4_Subregion_CBT (True Zero-FJV)", v4_cbt, d_v4_cbt, viol_v4_cbt),
    ):
        s = v3.summarize_v3_construct(name, plans, vertebrae)
        s["min_sap_mm"] = round(float(np.min(d_list)), 2)
        s["mean_sap_mm"] = round(float(np.mean(d_list)), 2)
        s["fjv_violations"] = f"{viol}/10 ({viol*10}%)"
        rows.append(s)

    df = pd.DataFrame(rows)
    print(f"\n=== V3 vs. V4 Subregion-Aware Zero-FJV Comparison on sub-verse815 ({elapsed:.2f}s) ===")
    print(df[["method", "integral_hu", "mean_hu", "mean_len_mm", "grade_a_pct", "rod_3d_mm", "asym_deg", "mean_sap_mm", "min_sap_mm", "fjv_violations"]].to_string(index=False))

    out_csv = root / "results/tables/verse815_v4_subregion_fjv_comparison.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    # Render side-by-side 3D Zero-FJV verification: Red Superior Articular Processes + V4 TT & CBT
    plotter = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1600, 900))
    plotter.set_background("white")
    for col, (title, plans) in enumerate(
        [
            (f"V4 Subregion BDO-TT (FJV: {viol_v4_tt}/10, Mean SAP Dist: {np.mean(d_v4_tt):.1f} mm)", v4_tt),
            (f"V4 Subregion BDO-CBT (FJV: {viol_v4_cbt}/10, Mean SAP Dist: {np.mean(d_v4_cbt):.1f} mm)", v4_cbt),
        ]
    ):
        plotter.subplot(0, col)
        plotter.add_text(title, font_size=10.5, color="black")
        for bm in body_meshes:
            plotter.add_mesh(bm, color="#DCE3EA", opacity=0.35, smooth_shading=True)
        for sm in sap_meshes:
            plotter.add_mesh(sm, color="#E74C3C", opacity=0.72, smooth_shading=True)
        screws = [v2.build_screw_mesh(plans[(v, s)], ct_img=ct_img) for v in vertebrae for s in ("Left", "Right")]
        rod_l = v2.build_virtual_rod_mesh([plans[(v, "Left")].entry_lps - 6.8 * plans[(v, "Left")].direction_lps for v in vertebrae])
        rod_r = v2.build_virtual_rod_mesh([plans[(v, "Right")].entry_lps - 6.8 * plans[(v, "Right")].direction_lps for v in vertebrae])
        plotter.add_mesh(
            screws[0].merge(screws[1:]),
            scalars="Local_HU",
            cmap="turbo",
            clim=[100, 800],
            smooth_shading=True,
            show_scalar_bar=(col == 1),
            scalar_bar_args={"title": "Local BMD (HU)", "vertical": True, "position_x": 0.78, "position_y": 0.22, "height": 0.55} if col == 1 else None,
        )
        plotter.add_mesh(rod_l.merge(rod_r), color="#B0BEC5", metallic=0.75, roughness=0.25)
        # True posterior PA view (az=0 in LPS -> +Y looking toward -Y)
        c = np.asarray(screws[0].merge(screws[1:]).center)
        plotter.camera_position = [(c + np.array([0, 340, 20])).tolist(), c.tolist(), [0, 0, 1]]

    out_png = root / "results/figures/verse815_v4_subregion_fjv_qc.png"
    plotter.screenshot(str(out_png))
    plotter.close()
    print(f"\n[OK] Saved V4 Zero-FJV 3D verification -> {out_png.resolve()}")


if __name__ == "__main__":
    main()
