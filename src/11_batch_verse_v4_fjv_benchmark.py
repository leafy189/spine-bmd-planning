"""V4.0 40-Case VerSe 2020 Batch Benchmark: V3 (Heuristic FJV) vs. V4 (Subregion True Zero-FJV).

Runs across all 40 complete L1-L5 VerSe 2020 lumbar spines:
  1. Loads MICN-Lab/Spine_Subregions (fold_0, FP16, no TTA) ONCE on RTX 3060 and
     caches 7-class anatomical subregion segmentations per lumbar ROI (~15-20s/case).
  2. Compares on identical spines:
       - V3_Full_TT (Heuristic FJV only)
       - V4_Subregion_TT (True Pixel-Level Zero-FJV via Label 6 SAP distance field)
       - V4_Subregion_CBT (True Pixel-Level Zero-FJV Cortical Bone Trajectory)
  3. Reports exact screw-level FJV violation rate (%), SAP clearance (mm),
     Integral HU, Mean HU, Rod Deviation, Asymmetry, and Wilcoxon p-values.
"""

from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
from scipy.ndimage import distance_transform_edt
from scipy.stats import wilcoxon

# PyTorch 2.6 compatibility for nnU-Net v1 checkpoints
_orig_torch_load = torch.load


def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)


torch.load = _patched_torch_load

sys.path.insert(0, str(Path(__file__).resolve().parent))
v2 = importlib.import_module("02_pedicle_bmd_planning_v2")
v3 = importlib.import_module("05_pedicle_bmd_planning_v3")
sub_mod = importlib.import_module("09_test_spine_subregions")
v4 = importlib.import_module("10_pedicle_bmd_planning_v4_subregion")

LUMBAR_ROIS = v3.LUMBAR_ROIS


def fmt_p(p: float) -> str:
    if p < 0.0001:
        return "p < 0.0001"
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.4f}"


def plot_v4_benchmark(
    c_df: pd.DataFrame, s_df: pd.DataFrame, out_png: Path
) -> None:
    """4-panel V3 vs V4 FJV benchmark across 40 VerSe lumbar spines."""
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 5.0), dpi=220)
    n_cases = c_df[c_df["method"] == "V4_Subregion_TT"]["case"].nunique()
    n_cbt = c_df[c_df["method"] == "V4_Subregion_CBT"]["case"].nunique()

    # Panel A: True FJV Violation Rate (%) bar comparison
    ax = axes[0]
    fjv_rates = [
        100.0 * s_df["v3_tt_fjv"].mean(),
        100.0 * s_df["v4_tt_fjv"].mean(),
        100.0 * s_df["v4_cbt_fjv"].dropna().mean(),
    ]
    bars = ax.bar(
        [0, 1, 2],
        fjv_rates,
        width=0.52,
        color=["#E74C3C", "#2980B9", "#27AE60"],
        alpha=0.85,
    )
    for i, val in enumerate(fjv_rates):
        ax.text(i, val + 1.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_title(f"(A) True Facet Joint Violation Rate\n(n={len(s_df)} TT, {int(s_df['v4_cbt_fjv'].notna().sum())} CBT)", fontsize=10.5)
    ax.set_ylabel("FJV Violation Rate (%)", fontsize=9.5)
    ax.set_ylim(0, max(fjv_rates) * 1.25 + 5)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["V3 TT\n(Heuristic)", "V4 TT\n(Subregion)", "V4 CBT\n(Subregion)"], fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Surface-to-SAP Distance (mm) per screw
    ax = axes[1]
    d_v3 = s_df["v3_tt_sap_mm"].values
    d_v4_tt = s_df["v4_tt_sap_mm"].values
    d_v4_cbt = s_df["v4_cbt_sap_mm"].dropna().values
    bp = ax.boxplot(
        [d_v3, d_v4_tt, d_v4_cbt],
        positions=[0, 1, 2],
        widths=0.5,
        patch_artist=True,
        medianprops=dict(color="black", linewidth=1.8),
        showfliers=False,
    )
    for patch, col in zip(bp["boxes"], ["#E74C3C", "#2980B9", "#27AE60"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.72)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.1, label="SAP Breach Threshold (0 mm)")
    _, p_sap = wilcoxon(d_v3, d_v4_tt)
    ax.set_title(f"(B) Clearance to Superior Facet\n(V4 vs V3 TT: {fmt_p(p_sap)})", fontsize=10.5)
    ax.set_ylabel("Min Distance to SAP (mm)", fontsize=9.5)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["V3 TT\n(Heuristic)", "V4 TT\n(Subregion)", "V4 CBT\n(Subregion)"], fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel C: Mean Interface HU (V4 TT vs V4 CBT)
    ax = axes[2]
    cbt_cases = set(c_df[c_df["method"] == "V4_Subregion_CBT"]["case"])
    v4_tt_hu = c_df[(c_df["method"] == "V4_Subregion_TT") & (c_df["case"].isin(cbt_cases))].sort_values("case")["mean_hu"].values
    v4_cbt_hu = c_df[c_df["method"] == "V4_Subregion_CBT"].sort_values("case")["mean_hu"].values
    bp = ax.boxplot(
        [v4_tt_hu, v4_cbt_hu],
        positions=[0, 1],
        widths=0.48,
        patch_artist=True,
        medianprops=dict(color="black", linewidth=1.8),
        showfliers=False,
    )
    for patch, col in zip(bp["boxes"], ["#2980B9", "#27AE60"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.78)
    for a, b in zip(v4_tt_hu, v4_cbt_hu):
        ax.plot([0, 1], [a, b], color="#7F8C8D", alpha=0.3, linewidth=0.8)
    _, p_hu = wilcoxon(v4_tt_hu, v4_cbt_hu)
    ax.set_title(f"(C) Mean Interface HU (Zero-FJV)\n(CBT vs TT, n={n_cbt}: {fmt_p(p_hu)})", fontsize=10.5)
    ax.set_ylabel("Mean Thread-Interface HU", fontsize=9.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["V4 Zero-FJV\nBDO-TT", "V4 Zero-FJV\nBDO-CBT"], fontsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel D: Bilateral Asymmetry (V3 TT vs V4 TT vs V4 CBT)
    ax = axes[3]
    a_v3 = c_df[c_df["method"] == "V3_Full_TT"]["asym_deg"].values
    a_v4_tt = c_df[c_df["method"] == "V4_Subregion_TT"]["asym_deg"].values
    a_v4_cbt = c_df[c_df["method"] == "V4_Subregion_CBT"]["asym_deg"].values
    bp = ax.boxplot(
        [a_v3, a_v4_tt, a_v4_cbt],
        positions=[0, 1, 2],
        widths=0.5,
        patch_artist=True,
        medianprops=dict(color="black", linewidth=1.8),
        showfliers=False,
    )
    for patch, col in zip(bp["boxes"], ["#95A5A6", "#2980B9", "#27AE60"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.78)
    ax.set_title(f"(D) Bilateral Symmetry Error\n(N={n_cases} Spines)", fontsize=10.5)
    ax.set_ylabel("Mean Asymmetry (deg)", fontsize=9.5)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["V3 TT\n(Heuristic)", "V4 TT\n(Subregion)", "V4 CBT\n(Subregion)"], fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        f"V4.0 Subregion-Aware Zero-FJV Benchmark on VerSe 2020 (N={n_cases} Spines, {len(s_df)} TT + {int(s_df['v4_cbt_fjv'].notna().sum())} CBT Screws)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path(r"C:\Users\15840_ldt2vh7\.gemini\antigravity\scratch\spine-bmd-planning")
    verse_dir = root / "data/raw/verse"
    seg_root = root / "data/processed_verse"
    sub_root = root / "data/processed_subregions"
    model_dir = root / "models/spine_subregions/extracted/nnUNetTrainerV2__nnUNetPlansv2.1"

    v3_df = pd.read_csv(root / "results/tables/verse_v3_ablation_constructs.csv")
    case_names = sorted(v3_df["case"].unique().tolist())
    print(f"Loaded {len(case_names)} complete L1-L5 VerSe cases from V3 cohort.", flush=True)

    # Map case_name -> raw CT path
    ct_map = {p.name.replace(".nii.gz", ""): p for p in verse_dir.rglob("*_ct.nii.gz")}

    # Load Spine_Subregions fold_0 ONCE onto GPU (only if any case is uncached)
    trainer = None

    def ensure_subregions(case_name: str, ct_path: Path, seg_dir: Path) -> Path:
        nonlocal trainer
        case_sub_dir = sub_root / case_name
        pred_path = case_sub_dir / "out" / f"{case_name}_lumbar.nii.gz"
        # Also reuse earlier sub-verse815 file if present
        alt_pred = case_sub_dir / "out" / "verse815_lumbar.nii.gz"
        if pred_path.exists():
            return pred_path
        if alt_pred.exists():
            return alt_pred

        in_dir = case_sub_dir / "in"
        out_dir = case_sub_dir / "out"
        in_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        cropped_ct = in_dir / f"{case_name}_lumbar_0000.nii.gz"
        if not cropped_ct.exists():
            sub_mod.crop_ct_to_lumbar(ct_path, seg_dir, cropped_ct, pad_mm=25.0)

        if trainer is None:
            from nnunet.training.model_restore import load_model_and_checkpoint_files

            print("[INFO] Loading Spine_Subregions fold_0 onto RTX 3060 (once) ...", flush=True)
            trainer, params = load_model_and_checkpoint_files(
                str(model_dir), folds=[0], mixed_precision=True, checkpoint_name="model_best"
            )
            trainer.load_checkpoint_ram(params[0], False)

        from nnunet.inference.segmentation_export import save_segmentation_nifti_from_softmax

        t_s = time.perf_counter()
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
        tf = trainer.plans.get("transpose_forward")
        if tf is not None:
            softmax = softmax.transpose([0] + [i + 1 for i in trainer.plans.get("transpose_backward")])
        save_segmentation_nifti_from_softmax(
            softmax, str(pred_path), dct, 1, None, None, None, None, None, None, 0
        )
        print(f"    Subregion GPU inference: {time.perf_counter() - t_s:.1f}s", flush=True)
        return pred_path

    construct_rows: list[dict] = []
    screw_rows: list[dict] = []
    fail_rows: list[dict] = []
    n_ok = 0

    for idx, case_name in enumerate(case_names, start=1):
        ct_path = ct_map.get(case_name)
        seg_dir = seg_root / case_name
        if ct_path is None:
            continue

        print(f"\n[{idx}/{len(case_names)}] Processing {case_name} ...", flush=True)
        try:
            sub_path = ensure_subregions(case_name, ct_path, seg_dir)
            t0 = time.perf_counter()
            ct_cache = v3.CTVolumeCache.from_sitk(sitk.ReadImage(str(ct_path)))
            sub_full_img = sitk.ReadImage(str(sub_path))
            iso_spacing = 0.5

            tt_v3_pools, tt_v4_pools, cbt_v4_pools = {}, {}, {}
            sap_dist_maps = {}
            vertebrae = []

            for roi in LUMBAR_ROIS:
                vn = roi.replace("vertebrae_", "")
                vertebrae.append(vn)
                raw_mask = sitk.ReadImage(str(seg_dir / f"{roi}.nii.gz"))
                iso_mask = v2.resample_mask_isotropic(raw_mask, iso_spacing=iso_spacing)
                full_zyx = sitk.GetArrayFromImage(iso_mask) > 0
                edt_zyx = distance_transform_edt(full_zyx) * iso_spacing
                origin_xyz = np.array(iso_mask.GetOrigin(), dtype=np.float64)

                sub_zyx = v4.resample_label_to_iso(sub_full_img, iso_mask)
                sub_zyx = np.where(full_zyx, sub_zyx, 0)
                sap_mask = sub_zyx == 6
                sap_dist_zyx = distance_transform_edt(~sap_mask) * iso_spacing
                sap_dist_maps[vn] = (sap_dist_zyx, origin_xyz)

                bc, en, ped_info = v4.localize_from_subregions(
                    sub_zyx, full_zyx, edt_zyx, origin_xyz, iso_spacing
                )

                for side in ("Left", "Right"):
                    ipt, irad = ped_info[side]
                    tt_v3_pools[(vn, side)] = v3.generate_v3_pool(
                        vn, side, "TT", full_zyx, edt_zyx, origin_xyz, iso_spacing, ct_cache
                    )
                    tt_v4_pools[(vn, side)] = v4.generate_v4_pool(
                        vn, side, "TT", sub_zyx, full_zyx, edt_zyx, sap_dist_zyx,
                        origin_xyz, iso_spacing, bc, en, ipt, irad, ct_cache,
                    )
                    try:
                        cbt_v4_pools[(vn, side)] = v4.generate_v4_pool(
                            vn, side, "CBT", sub_zyx, full_zyx, edt_zyx, sap_dist_zyx,
                            origin_xyz, iso_spacing, bc, en, ipt, irad, ct_cache,
                        )
                    except Exception:
                        pass

            v3_tt = v3.solve_v3_multilevel(tt_v3_pools, vertebrae)
            v4_tt = v3.solve_v3_multilevel(tt_v4_pools, vertebrae)
            cbt_ok = len(cbt_v4_pools) == len(vertebrae) * 2
            v4_cbt = v3.solve_v3_multilevel(cbt_v4_pools, vertebrae, w_endplate=0.0) if cbt_ok else None
            dt = time.perf_counter() - t0

            def eval_sap(plan, vn: str) -> float:
                sap_dist_zyx, orig = sap_dist_maps[vn]
                fjv_t = np.arange(-3.0, 18.5, 1.0)
                pts = plan.entry_lps + np.outer(fjv_t, plan.direction_lps)
                return float(v2.query_edt_mm(sap_dist_zyx, orig, iso_spacing, pts).min() - plan.diameter_mm / 2.0)

            v3_saps, v4_tt_saps, v4_cbt_saps = [], [], []
            for vn in vertebrae:
                for side in ("Left", "Right"):
                    p3 = v3_tt[(vn, side)]
                    p4t = v4_tt[(vn, side)]
                    p4c = v4_cbt[(vn, side)] if v4_cbt else None
                    d3 = eval_sap(p3, vn)
                    d4t = eval_sap(p4t, vn)
                    d4c = eval_sap(p4c, vn) if p4c else np.nan
                    v3_saps.append(d3)
                    v4_tt_saps.append(d4t)
                    if p4c:
                        v4_cbt_saps.append(d4c)

                    screw_rows.append(
                        {
                            "case": case_name,
                            "vertebra": vn,
                            "side": side,
                            "v3_tt_sap_mm": round(d3, 2),
                            "v3_tt_fjv": int(d3 < 0.0),
                            "v4_tt_sap_mm": round(d4t, 2),
                            "v4_tt_fjv": int(d4t < 0.0),
                            "v4_cbt_sap_mm": round(d4c, 2) if p4c else np.nan,
                            "v4_cbt_fjv": int(d4c < 0.0) if p4c else np.nan,
                            "v3_tt_int_hu": round(p3.integral_hu, 0),
                            "v4_tt_int_hu": round(p4t.integral_hu, 0),
                            "v4_cbt_int_hu": round(p4c.integral_hu, 0) if p4c else np.nan,
                            "v4_tt_mean_hu": round(p4t.mean_hu, 1),
                            "v4_cbt_mean_hu": round(p4c.mean_hu, 1) if p4c else np.nan,
                            "v4_tt_gr": p4t.gr_grade,
                            "v4_cbt_gr": p4c.gr_grade if p4c else "",
                        }
                    )

            for m_name, plans, saps in (
                ("V3_Full_TT", v3_tt, v3_saps),
                ("V4_Subregion_TT", v4_tt, v4_tt_saps),
            ):
                s = v3.summarize_v3_construct(m_name, plans, vertebrae)
                s["case"] = case_name
                s["mean_sap_mm"] = round(float(np.mean(saps)), 2)
                s["min_sap_mm"] = round(float(np.min(saps)), 2)
                s["fjv_rate_pct"] = round(100.0 * sum(1 for x in saps if x < 0.0) / len(saps), 1)
                s["plan_sec"] = round(dt, 2)
                construct_rows.append(s)

            if v4_cbt is not None:
                s = v3.summarize_v3_construct("V4_Subregion_CBT", v4_cbt, vertebrae)
                s["case"] = case_name
                s["mean_sap_mm"] = round(float(np.mean(v4_cbt_saps)), 2)
                s["min_sap_mm"] = round(float(np.min(v4_cbt_saps)), 2)
                s["fjv_rate_pct"] = round(100.0 * sum(1 for x in v4_cbt_saps if x < 0.0) / len(v4_cbt_saps), 1)
                s["plan_sec"] = round(dt, 2)
                construct_rows.append(s)

            n_ok += 1
            v3_f = sum(1 for x in v3_saps if x < 0.0)
            v4_f = sum(1 for x in v4_tt_saps if x < 0.0)
            cbt_str = f"CBT FJV={sum(1 for x in v4_cbt_saps if x < 0.0)}/10" if v4_cbt else "CBT N/A"
            print(
                f"    [OK {n_ok}/{len(case_names)}] ({dt:.1f}s) "
                f"FJV: V3={v3_f}/10 -> V4_TT={v4_f}/10 ({cbt_str}) | "
                f"Mean SAP: {np.mean(v3_saps):.2f} -> {np.mean(v4_tt_saps):.2f} mm",
                flush=True,
            )
        except Exception as exc:
            print(f"    [FAIL] {case_name}: {exc}", flush=True)
            fail_rows.append({"case": case_name, "reason": str(exc)})

    tables_dir = root / "results/tables"
    figs_dir = root / "results/figures"
    c_df = pd.DataFrame(construct_rows)
    s_df = pd.DataFrame(screw_rows)
    f_df = pd.DataFrame(fail_rows)
    c_df.to_csv(tables_dir / "verse_v4_40cases_constructs.csv", index=False)
    s_df.to_csv(tables_dir / "verse_v4_40cases_screws.csv", index=False)
    f_df.to_csv(tables_dir / "verse_v4_40cases_failures.csv", index=False)

    print(f"\n================ V4.0 SUBREGION ZERO-FJV BENCHMARK (N={n_ok} Spines, {len(s_df)} TT + {int(s_df['v4_cbt_fjv'].notna().sum())} CBT Screws) ================")
    agg = c_df.groupby("method")[
        ["integral_hu", "mean_hu", "mean_len_mm", "grade_a_pct", "rod_3d_mm", "asym_deg", "mean_sap_mm", "min_sap_mm", "fjv_rate_pct"]
    ].mean().round(2)
    print(agg.to_string())

    _, p_sap = wilcoxon(s_df["v3_tt_sap_mm"], s_df["v4_tt_sap_mm"])
    cbt_s = s_df.dropna(subset=["v4_cbt_mean_hu"])
    _, p_hu = wilcoxon(cbt_s["v4_tt_mean_hu"], cbt_s["v4_cbt_mean_hu"])
    print(f"\nScrew-level True FJV Rate: V3 TT = {100*s_df['v3_tt_fjv'].mean():.1f}% -> V4 TT = {100*s_df['v4_tt_fjv'].mean():.1f}% | V4 CBT = {100*cbt_s['v4_cbt_fjv'].mean():.1f}%")
    print(f"Screw-level SAP Clearance: V3 TT {s_df['v3_tt_sap_mm'].mean():.2f} mm -> V4 TT {s_df['v4_tt_sap_mm'].mean():.2f} mm ({fmt_p(p_sap)})")
    print(f"Zero-FJV Mean Interface HU: V4 TT {cbt_s['v4_tt_mean_hu'].mean():.1f} -> V4 CBT {cbt_s['v4_cbt_mean_hu'].mean():.1f} HU (+{(cbt_s['v4_cbt_mean_hu'].mean()/cbt_s['v4_tt_mean_hu'].mean()-1)*100:.1f}%, {fmt_p(p_hu)})")

    plot_v4_benchmark(c_df, s_df, figs_dir / "verse_v4_40cases_fjv_benchmark.png")
    print(f"[OK] Saved V4 40-case FJV benchmark plot -> {(figs_dir / 'verse_v4_40cases_fjv_benchmark.png').resolve()}")


if __name__ == "__main__":
    main()
