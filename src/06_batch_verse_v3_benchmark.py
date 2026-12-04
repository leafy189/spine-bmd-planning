"""V3.0 Batch Benchmark on VerSe 2020: 5-Way Clinical Ablation + TT vs. CBT + Runtime.

Evaluates all cached complete L1-L5 VerSe 2020 spines across:
  1. Default_TT        (pure geometric center baseline)
  2. V3_HU_Only        (Integral hollow-thread-shell HU only — Götschi 2026 single-screw BDO)
  3. V3_HU+Endplate    (Integral HU + superior endplate parallelism)
  4. V3_HU+Rod+Cap     (Integral HU + virtual rod alignment + <=25 deg polyaxial cone)
  5. V3_Full_TT        (Full clinical multi-objective TT)
  6. V3_BDO_CBT        (BMD-optimized Cortical Bone Trajectory)
"""

from __future__ import annotations

import argparse
import importlib
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.ndimage import distance_transform_edt
from scipy.stats import wilcoxon
from totalsegmentator.python_api import totalsegmentator

sys.path.insert(0, str(Path(__file__).resolve().parent))
v2 = importlib.import_module("02_pedicle_bmd_planning_v2")
v3 = importlib.import_module("05_pedicle_bmd_planning_v3")
batch_helper = importlib.import_module("03_batch_verse_benchmark")

LUMBAR_ROIS = v3.LUMBAR_ROIS


def fmt_p(p: float) -> str:
    if p < 0.0001:
        return "p < 0.0001"
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.4f}"


def plot_v3_benchmark(
    construct_df: pd.DataFrame, screw_tt_df: pd.DataFrame, out_png: Path
) -> None:
    """4-panel V3 benchmark: Integral HU (TT/CBT), Length (no short-screw trap), Rod & Cap, Asymmetry."""
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 5.0), dpi=220)
    n_cases = construct_df["case"].nunique()

    # Panel A: Integral HU comparison (Default_TT vs V3_Full_TT vs V3_BDO_CBT)
    ax = axes[0]
    m_order = ["1_Default_TT", "5_V3_Full_TT", "6_V3_BDO_CBT"]
    labels_a = ["Default\nTT", "V3 Full\nBDO-TT", "V3\nBDO-CBT"]
    vals_a = [
        construct_df[construct_df["method"] == m].sort_values("case")["integral_hu"].values
        for m in m_order
    ]
    bp = ax.boxplot(vals_a, positions=[0, 1, 2], widths=0.5, patch_artist=True,
                    medianprops=dict(color="black", linewidth=1.8), showfliers=False)
    for patch, col in zip(bp["boxes"], ["#95A5A6", "#E67E22", "#27AE60"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.78)
    for i, y in enumerate(vals_a):
        ax.scatter(np.full(len(y), i), y, s=20, color="#2C3E50", alpha=0.7, zorder=3)
    _, p_int = wilcoxon(vals_a[0], vals_a[1])
    ax.set_title(f"(A) Integral Thread-Shell HU\n(TT gain: {fmt_p(p_int)})", fontsize=10.5)
    ax.set_ylabel("Integral Purchase Score (HU·mm)", fontsize=9.5)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(labels_a, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Mean Cortical/Interface HU (highlights CBT cortical bone engagement!)
    ax = axes[1]
    vals_b = [
        construct_df[construct_df["method"] == m].sort_values("case")["mean_hu"].values
        for m in m_order
    ]
    bp = ax.boxplot(vals_b, positions=[0, 1, 2], widths=0.5, patch_artist=True,
                    medianprops=dict(color="black", linewidth=1.8), showfliers=False)
    for patch, col in zip(bp["boxes"], ["#95A5A6", "#E67E22", "#27AE60"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.78)
    for i, y in enumerate(vals_b):
        ax.scatter(np.full(len(y), i), y, s=20, color="#2C3E50", alpha=0.7, zorder=3)
    cbt_cases = set(construct_df[construct_df["method"] == "6_V3_BDO_CBT"]["case"])
    def_cbt = construct_df[(construct_df["method"] == "1_Default_TT") & (construct_df["case"].isin(cbt_cases))].sort_values("case")["mean_hu"].values
    cbt_vals = construct_df[construct_df["method"] == "6_V3_BDO_CBT"].sort_values("case")["mean_hu"].values
    _, p_cbt = wilcoxon(def_cbt, cbt_vals)
    ax.set_title(f"(B) Mean Interface HU\n(CBT n={len(cbt_cases)}: {fmt_p(p_cbt)})", fontsize=10.5)
    ax.set_ylabel("Mean Thread-Interface HU", fontsize=9.5)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(labels_a, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel C: 3D Rod Deviation across 5-way TT ablation
    ax = axes[2]
    ab_methods = ["2_V3_HU_Only", "4_V3_HU+Rod+Cap", "5_V3_Full_TT"]
    ab_labels = ["HU\nOnly", "HU+Rod\n+Cap", "V3 Full\nTT"]
    vals_c = [
        construct_df[construct_df["method"] == m].sort_values("case")["rod_3d_mm"].values
        for m in ab_methods
    ]
    bp = ax.boxplot(vals_c, positions=[0, 1, 2], widths=0.5, patch_artist=True,
                    medianprops=dict(color="black", linewidth=1.8), showfliers=False)
    for patch, col in zip(bp["boxes"], ["#95A5A6", "#5DADE2", "#2980B9"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.78)
    for i, y in enumerate(vals_c):
        ax.scatter(np.full(len(y), i), y, s=20, color="#1F618D", alpha=0.7, zorder=3)
    _, p_rod = wilcoxon(vals_c[0], vals_c[2])
    ax.set_title(f"(C) 3D Virtual Rod Deviation\n(Full vs HU-Only: {fmt_p(p_rod)})", fontsize=10.5)
    ax.set_ylabel("Mean Rod Deviation (mm)", fontsize=9.5)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(ab_labels, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel D: Bilateral Asymmetry across ablation
    ax = axes[3]
    vals_d = [
        construct_df[construct_df["method"] == m].sort_values("case")["asym_deg"].values
        for m in ab_methods
    ]
    bp = ax.boxplot(vals_d, positions=[0, 1, 2], widths=0.5, patch_artist=True,
                    medianprops=dict(color="black", linewidth=1.8), showfliers=False)
    for patch, col in zip(bp["boxes"], ["#95A5A6", "#5DADE2", "#2980B9"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.78)
    for i, y in enumerate(vals_d):
        ax.scatter(np.full(len(y), i), y, s=20, color="#1F618D", alpha=0.7, zorder=3)
    _, p_asym = wilcoxon(vals_d[0], vals_d[2])
    ax.set_title(f"(D) Bilateral Symmetry Error\n(Full vs HU-Only: {fmt_p(p_asym)})", fontsize=10.5)
    ax.set_ylabel("Mean Asymmetry (deg)", fontsize=9.5)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(ab_labels, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    n_cbt_screws = int((construct_df["method"] == "6_V3_BDO_CBT").sum() * 10)
    fig.suptitle(
        f"V3.0 VerSe 2020 Multi-Case Benchmark: 5-Way Clinical Ablation & TT vs. CBT (N={n_cases} Spines, {len(screw_tt_df)} TT + {n_cbt_screws} CBT Screws)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run V3 batch benchmark on VerSe 2020.")
    parser.add_argument("--verse_dir", type=Path, default=Path("data/raw/verse"))
    parser.add_argument("--seg_root", type=Path, default=Path("data/processed_verse"))
    parser.add_argument("--out_dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--segment_missing",
        action="store_true",
        help="Automatically run TotalSegmentator on any uncached VerSe CT scans.",
    )
    args = parser.parse_args()

    candidates = batch_helper.select_candidate_cts(args.verse_dir)
    args.seg_root.mkdir(parents=True, exist_ok=True)
    construct_rows: list[dict] = []
    screw_tt_rows: list[dict] = []
    failure_rows: list[dict] = []
    runtimes: list[float] = []
    n_ok = 0

    print(f"Total VerSe CT scans discovered: {len(candidates)} (segment_missing={args.segment_missing})", flush=True)

    for idx, ct_path in enumerate(candidates, start=1):
        case_name = ct_path.name.replace(".nii.gz", "")
        case_seg_dir = args.seg_root / case_name
        cached = all((case_seg_dir / f"{roi}.nii.gz").exists() for roi in LUMBAR_ROIS)
        if not cached:
            if not args.segment_missing:
                continue
            case_seg_dir.mkdir(parents=True, exist_ok=True)
            print(f"[{idx}/{len(candidates)}] Segmenting {case_name} on GPU ...", flush=True)
            t_seg = time.perf_counter()
            try:
                totalsegmentator(
                    input=str(ct_path),
                    output=str(case_seg_dir),
                    roi_subset=LUMBAR_ROIS,
                    fast=False,
                    force_split=True,
                    device="gpu",
                    quiet=True,
                )
                print(f"    Segmented in {time.perf_counter() - t_seg:.1f}s", flush=True)
            except Exception as exc:
                print(f"    [SKIP-SEG] {case_name}: {exc}", flush=True)
                failure_rows.append({"case": case_name, "reason": f"seg_error: {exc}"})
                continue
        if not batch_helper.check_complete_lumbar(case_seg_dir):
            continue

        t0 = time.perf_counter()
        try:
            ct_cache = v3.CTVolumeCache.from_sitk(sitk.ReadImage(str(ct_path)))
            iso_spacing = 0.5
            tt_pools, cbt_pools = {}, {}
            vertebrae = []

            for roi in LUMBAR_ROIS:
                vn = roi.replace("vertebrae_", "")
                vertebrae.append(vn)
                raw_mask = sitk.ReadImage(str(case_seg_dir / f"{roi}.nii.gz"))
                iso_mask = v2.resample_mask_isotropic(raw_mask, iso_spacing=iso_spacing)
                mask_zyx = sitk.GetArrayFromImage(iso_mask) > 0
                edt_zyx = distance_transform_edt(mask_zyx) * iso_spacing
                origin_xyz = np.array(iso_mask.GetOrigin(), dtype=np.float64)

                for side in ("Left", "Right"):
                    tt_pools[(vn, side)] = v3.generate_v3_pool(
                        vn, side, "TT", mask_zyx, edt_zyx, origin_xyz, iso_spacing, ct_cache
                    )
                    try:
                        cbt_pools[(vn, side)] = v3.generate_v3_pool(
                            vn, side, "CBT", mask_zyx, edt_zyx, origin_xyz, iso_spacing, ct_cache
                        )
                    except Exception:
                        pass

            default_tt = {
                k: max(p, key=lambda c: (c.min_clearance_mm, -c.endplate_tilt_deg))
                for k, p in tt_pools.items()
            }
            hu_only = v3.solve_v3_multilevel(tt_pools, vertebrae, w_hu=1.0, w_rod=0, w_sym=0, w_endplate=0, w_fjv=0, w_cap=0)
            hu_end = v3.solve_v3_multilevel(tt_pools, vertebrae, w_hu=1.0, w_rod=0, w_sym=0, w_endplate=120, w_fjv=0, w_cap=0)
            hu_rod = v3.solve_v3_multilevel(tt_pools, vertebrae, w_hu=1.0, w_rod=700, w_sym=0, w_endplate=0, w_fjv=0, w_cap=400)
            full_tt = v3.solve_v3_multilevel(tt_pools, vertebrae)
            cbt_ok = len(cbt_pools) == len(vertebrae) * 2
            full_cbt = v3.solve_v3_multilevel(cbt_pools, vertebrae, w_endplate=0.0) if cbt_ok else None
            dt = time.perf_counter() - t0
            runtimes.append(dt)

            methods_to_log = [
                ("1_Default_TT", default_tt),
                ("2_V3_HU_Only", hu_only),
                ("3_V3_HU+Endplate", hu_end),
                ("4_V3_HU+Rod+Cap", hu_rod),
                ("5_V3_Full_TT", full_tt),
            ]
            if full_cbt is not None:
                methods_to_log.append(("6_V3_BDO_CBT", full_cbt))

            for m_name, m_plans in methods_to_log:
                s = v3.summarize_v3_construct(m_name, m_plans, vertebrae)
                s["case"] = case_name
                s["runtime_sec"] = round(dt, 2)
                construct_rows.append(s)

            for v in vertebrae:
                for side in ("Left", "Right"):
                    dp, fp = default_tt[(v, side)], full_tt[(v, side)]
                    cp = full_cbt[(v, side)] if full_cbt is not None else None
                    screw_tt_rows.append(
                        {
                            "case": case_name,
                            "vertebra": v,
                            "side": side,
                            "default_len_mm": dp.length_mm,
                            "v3_tt_len_mm": fp.length_mm,
                            "v3_cbt_len_mm": cp.length_mm if cp else np.nan,
                            "default_integral_hu": round(dp.integral_hu, 0),
                            "v3_tt_integral_hu": round(fp.integral_hu, 0),
                            "v3_cbt_integral_hu": round(cp.integral_hu, 0) if cp else np.nan,
                            "default_mean_hu": round(dp.mean_hu, 1),
                            "v3_tt_mean_hu": round(fp.mean_hu, 1),
                            "v3_cbt_mean_hu": round(cp.mean_hu, 1) if cp else np.nan,
                            "v3_tt_gr_grade": fp.gr_grade,
                            "v3_cbt_gr_grade": cp.gr_grade if cp else "",
                        }
                    )

            n_ok += 1
            cbt_tag = f"CBT {construct_rows[-1]['integral_hu']:.0f}" if full_cbt else "CBT N/A (narrow L1)"
            tt_row = next(r for r in reversed(construct_rows) if r["method"] == "5_V3_Full_TT")
            def_row = next(r for r in reversed(construct_rows) if r["method"] == "1_Default_TT")
            print(
                f"[OK {n_ok}] {case_name} ({dt:.1f}s): "
                f"IntHU {def_row['integral_hu']:.0f} -> TT {tt_row['integral_hu']:.0f} | {cbt_tag}, "
                f"Rod3D={tt_row['rod_3d_mm']}mm, Asym={tt_row['asym_deg']}deg",
                flush=True,
            )
        except Exception as exc:
            print(f"[FAIL] {case_name}: {exc}", flush=True)
            failure_rows.append({"case": case_name, "reason": str(exc)})

    tables_dir = args.out_dir / "tables"
    figs_dir = args.out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    c_df = pd.DataFrame(construct_rows)
    s_df = pd.DataFrame(screw_tt_rows)
    f_df = pd.DataFrame(failure_rows)
    c_df.to_csv(tables_dir / "verse_v3_ablation_constructs.csv", index=False)
    s_df.to_csv(tables_dir / "verse_v3_screws_tt_vs_cbt.csv", index=False)
    f_df.to_csv(tables_dir / "verse_v3_failures.csv", index=False)

    print(f"\n================ V3.0 VERSE 2020 BENCHMARK (N={n_ok} Spines, {len(s_df)} TT + {len(s_df)} CBT Screws) ================")
    print(f"Mean Full Planning Runtime (5-way TT + CBT): {np.mean(runtimes):.2f} ± {np.std(runtimes):.2f} sec/spine")
    print(f"Logged Failure Cases: {len(f_df)}")
    agg = c_df.groupby("method")[
        ["integral_hu", "mean_hu", "mean_len_mm", "grade_a_pct", "rod_3d_mm", "rod_2d_mm", "max_cap_deg", "endplate_deg", "asym_deg", "min_tip_mm"]
    ].mean().round(2)
    print(agg.to_string())

    _, p_int = wilcoxon(s_df["default_integral_hu"], s_df["v3_tt_integral_hu"])
    cbt_valid = s_df.dropna(subset=["v3_cbt_mean_hu"])
    _, p_cbt_hu = wilcoxon(cbt_valid["default_mean_hu"], cbt_valid["v3_cbt_mean_hu"])
    gain_tt = (s_df["v3_tt_integral_hu"].mean() - s_df["default_integral_hu"].mean()) / s_df["default_integral_hu"].mean() * 100.0
    gain_cbt_mean = (cbt_valid["v3_cbt_mean_hu"].mean() - cbt_valid["default_mean_hu"].mean()) / cbt_valid["default_mean_hu"].mean() * 100.0
    print(f"\nPer-Screw Integral HU (TT, n={len(s_df)}): +{gain_tt:.1f}% ({fmt_p(p_int)})")
    print(f"Per-Screw Mean Interface HU (CBT vs Default TT, n={len(cbt_valid)}): +{gain_cbt_mean:.1f}% ({fmt_p(p_cbt_hu)})")

    plot_v3_benchmark(c_df, s_df, figs_dir / "verse_v3_ablation_and_cbt.png")
    print(f"[OK] Saved V3 benchmark figure -> {(figs_dir / 'verse_v3_ablation_and_cbt.png').resolve()}")


if __name__ == "__main__":
    main()
