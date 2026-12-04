"""Week 3-4: Batch VerSe Multi-Case Benchmark & Statistical Evaluation.

Selects complete L1-L5 lumbar CT scans from VerSe 2020, runs high-resolution
TotalSegmentator (cached), evaluates Default Geometric vs. V1 (BMD-Only) vs.
V2 (Clinical Multi-Objective) across N cases (e.g., 12 cases = 120 screws),
performs Wilcoxon signed-rank tests, and generates publication-grade figures.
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

LUMBAR_ROIS = v2.LUMBAR_ROIS


def select_candidate_cts(verse_dir: Path) -> list[Path]:
    """Order VerSe CTs to prioritize full thoracolumbar scans with manageable slice counts."""
    all_cts = sorted(
        p for p in verse_dir.rglob("*_ct.nii.gz") if p.stat().st_size > 1_000_000
    )
    preferred, others = [], []
    for p in all_cts:
        try:
            reader = sitk.ImageFileReader()
            reader.SetFileName(str(p))
            reader.ReadImageInformation()
            sz = reader.GetSize()
            sp = reader.GetSpacing()
            # Prefer thin-slice thoracolumbar scans (sub-verse* with 250..720 slices)
            if p.name.startswith("sub-verse") and 220 <= sz[2] <= 720 and sp[2] <= 1.5:
                preferred.append(p)
            else:
                others.append(p)
        except Exception:
            continue
    return preferred + others


def check_complete_lumbar(seg_dir: Path, min_voxels: int = 3000) -> bool:
    """Verify all 5 lumbar vertebrae (L1-L5) exist and are non-truncated."""
    for roi in LUMBAR_ROIS:
        mp = seg_dir / f"{roi}.nii.gz"
        if not mp.exists():
            return False
        arr = sitk.GetArrayFromImage(sitk.ReadImage(str(mp)))
        if int((arr > 0).sum()) < min_voxels:
            return False
    return True


def format_pval(p: float) -> str:
    if p < 0.0001:
        return "p < 0.0001"
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.4f}"


def plot_batch_benchmark(
    screw_df: pd.DataFrame, construct_df: pd.DataFrame, out_png: Path
) -> None:
    """Create a 4-panel publication-grade benchmark figure with Wilcoxon p-values."""
    fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.8), dpi=220)
    n_cases = construct_df["case"].nunique()
    n_screws = len(screw_df)

    # Panel A: Per-screw Bone Purchase HU (Default vs V2)
    ax = axes[0]
    data_a = [screw_df["default_purchase_hu"].values, screw_df["v2_purchase_hu"].values]
    bp = ax.boxplot(
        data_a,
        positions=[0, 1],
        widths=0.45,
        patch_artist=True,
        medianprops=dict(color="black", linewidth=1.8),
        showfliers=False,
    )
    for patch, color in zip(bp["boxes"], ["#95A5A6", "#E67E22"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    rng = np.random.default_rng(42)
    for i, vals in enumerate(data_a):
        jitter = rng.uniform(-0.10, 0.10, size=len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, s=12, alpha=0.45, color="#2C3E50")
    _, p_hu = wilcoxon(screw_df["default_purchase_hu"], screw_df["v2_purchase_hu"])
    ax.set_title(f"(A) Bone Purchase Score\n(n={n_screws} screws, {format_pval(p_hu)})", fontsize=10.5)
    ax.set_ylabel("Weighted Purchase Score (HU)", fontsize=10)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Default\nGeometric", "V2 Clinical\nMulti-Obj"], fontsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Helper for construct-level V1 vs V2 paired boxplots
    v1_sub = construct_df[construct_df["method"] == "V1_BMD_Only"].sort_values("case")
    v2_sub = construct_df[construct_df["method"] == "V2_Clinical_MultiObj"].sort_values("case")

    panels = [
        (axes[1], "mean_rod_dev_mm", "(B) Rod Deviation", "Mean Deviation (mm)"),
        (axes[2], "mean_endplate_tilt_deg", "(C) Endplate Tilt Error", "Mean Tilt Error (deg)"),
        (axes[3], "mean_asymmetry_deg", "(D) Bilateral Asymmetry", "Mean Asymmetry (deg)"),
    ]
    for ax, col, title, ylabel in panels:
        y1 = v1_sub[col].values
        y2 = v2_sub[col].values
        bp = ax.boxplot(
            [y1, y2],
            positions=[0, 1],
            widths=0.45,
            patch_artist=True,
            medianprops=dict(color="black", linewidth=1.8),
            showfliers=False,
        )
        for patch, color in zip(bp["boxes"], ["#95A5A6", "#2980B9"]):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        for a, b in zip(y1, y2):
            ax.plot([0, 1], [a, b], color="#7F8C8D", alpha=0.35, linewidth=0.9)
        ax.scatter(np.zeros(len(y1)), y1, s=22, color="#34495E", zorder=3)
        ax.scatter(np.ones(len(y2)), y2, s=22, color="#1F618D", zorder=3)
        try:
            _, pval = wilcoxon(y1, y2)
            p_str = format_pval(pval)
        except Exception:
            p_str = "p = N/A"
        ax.set_title(f"{title}\n(n={n_cases} cases, {p_str})", fontsize=10.5)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["V1 BMD\nOnly", "V2 Clinical\nMulti-Obj"], fontsize=9.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        f"VerSe 2020 Multi-Case Benchmark: BMD-Aware Clinical Multi-Objective Pedicle Screw Planning (N={n_cases} Lumbar Spines, {n_screws} Screws)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch VerSe V2 planning benchmark.")
    parser.add_argument("--verse_dir", type=Path, default=Path("data/raw/verse"))
    parser.add_argument("--seg_root", type=Path, default=Path("data/processed_verse"))
    parser.add_argument("--target_cases", type=int, default=20)
    parser.add_argument("--cached_only", action="store_true", help="Only evaluate already-segmented cases in seg_root.")
    parser.add_argument("--out_dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    candidates = select_candidate_cts(args.verse_dir)
    print(f"Found {len(candidates)} candidate VerSe CT scans. Target complete cases: {args.target_cases}", flush=True)

    args.seg_root.mkdir(parents=True, exist_ok=True)
    screw_rows: list[dict] = []
    construct_rows: list[dict] = []
    failure_rows: list[dict] = []
    completed_cases = 0

    for idx, ct_path in enumerate(candidates, start=1):
        if completed_cases >= args.target_cases:
            break

        case_name = ct_path.name.replace(".nii.gz", "")
        case_seg_dir = args.seg_root / case_name
        cached = all((case_seg_dir / f"{roi}.nii.gz").exists() for roi in LUMBAR_ROIS)
        if args.cached_only and not cached:
            continue
        case_seg_dir.mkdir(parents=True, exist_ok=True)
        if not cached:
            print(f"\n[{idx}] Segmenting {case_name} on GPU ...")
            t0 = time.perf_counter()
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
                print(f"    Segmented in {time.perf_counter() - t0:.1f}s")
            except Exception as exc:
                print(f"    [SKIP] Segmentation error: {exc}")
                failure_rows.append({"case": case_name, "stage": "segmentation", "reason": str(exc)})
                continue

        if not check_complete_lumbar(case_seg_dir):
            print(f"    [SKIP] {case_name}: incomplete L1-L5 coverage (thoracic/cervical or truncated)")
            failure_rows.append({"case": case_name, "stage": "lumbar_filter", "reason": "Incomplete L1-L5 coverage"})
            continue

        # Step 2: Run V2 Multi-Objective Planning
        print(f"    Running V2 planning on {case_name} ...")
        try:
            ct_img = sitk.ReadImage(str(ct_path))
            iso_spacing = 0.5
            pools = {}
            vertebrae = []

            for roi in LUMBAR_ROIS:
                v_name = roi.replace("vertebrae_", "")
                vertebrae.append(v_name)
                raw_mask = sitk.ReadImage(str(case_seg_dir / f"{roi}.nii.gz"))
                iso_mask = v2.resample_mask_isotropic(raw_mask, iso_spacing=iso_spacing)
                mask_zyx = sitk.GetArrayFromImage(iso_mask) > 0
                edt_zyx = distance_transform_edt(mask_zyx) * iso_spacing
                origin_xyz = np.array(iso_mask.GetOrigin(), dtype=np.float64)

                for side in ("Left", "Right"):
                    pools[(v_name, side)] = v2.generate_safe_pool(
                        v_name, side, mask_zyx, edt_zyx, origin_xyz, iso_spacing, ct_img
                    )

            default_plans = {
                k: max(p, key=lambda c: (c.min_clearance_mm, -c.endplate_tilt_deg))
                for k, p in pools.items()
            }
            v1_plans = {k: max(p, key=lambda c: c.purchase_score) for k, p in pools.items()}
            v2_plans = v2.solve_multilevel_clinical_plan(pools, vertebrae)

            left_devs = v2.compute_rod_deviations([v2_plans[(v, "Left")].entry_lps for v in vertebrae])
            right_devs = v2.compute_rod_deviations([v2_plans[(v, "Right")].entry_lps for v in vertebrae])

            for i, v in enumerate(vertebrae):
                tip_dist = float(
                    np.linalg.norm(v2_plans[(v, "Left")].tip_lps - v2_plans[(v, "Right")].tip_lps)
                )
                for side in ("Left", "Right"):
                    d_p = default_plans[(v, side)]
                    v2_p = v2_plans[(v, side)]
                    gain = (v2_p.purchase_score - d_p.purchase_score) / max(abs(d_p.purchase_score), 1.0) * 100.0
                    screw_rows.append(
                        {
                            "case": case_name,
                            "vertebra": v,
                            "side": side,
                            "screw_diam_mm": v2_p.diameter_mm,
                            "screw_len_mm": v2_p.length_mm,
                            "clearance_mm": round(v2_p.min_clearance_mm, 2),
                            "default_purchase_hu": round(d_p.purchase_score, 1),
                            "v2_purchase_hu": round(v2_p.purchase_score, 1),
                            "v2_hu_gain_pct": round(gain, 1),
                            "endplate_tilt_deg": round(v2_p.endplate_tilt_deg, 1),
                            "rod_dev_mm": round(left_devs[i] if side == "Left" else right_devs[i], 2),
                            "bilateral_tip_dist_mm": round(tip_dist, 1),
                        }
                    )

            for m_name, m_plans in (
                ("Default_Geometric", default_plans),
                ("V1_BMD_Only", v1_plans),
                ("V2_Clinical_MultiObj", v2_plans),
            ):
                s = v2.evaluate_construct_summary(m_name, m_plans, vertebrae)
                s["case"] = case_name
                construct_rows.append(s)

            completed_cases += 1
            v2_s = construct_rows[-1]
            def_s = construct_rows[-3]
            print(
                f"    [OK {completed_cases}/{args.target_cases}] {case_name}: "
                f"HU {def_s['mean_purchase_hu']} -> {v2_s['mean_purchase_hu']}, "
                f"RodDev={v2_s['mean_rod_dev_mm']}mm, Asym={v2_s['mean_asymmetry_deg']}deg"
            )
        except Exception as exc:
            print(f"    [FAIL-CASE] {case_name}: {exc}")
            failure_rows.append({"case": case_name, "stage": "v2_planning", "reason": str(exc)})
            continue

    tables_dir = args.out_dir / "tables"
    figs_dir = args.out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    screw_df = pd.DataFrame(screw_rows)
    construct_df = pd.DataFrame(construct_rows)
    failure_df = pd.DataFrame(failure_rows)

    screw_df.to_csv(tables_dir / "verse_batch_screws.csv", index=False)
    construct_df.to_csv(tables_dir / "verse_batch_constructs.csv", index=False)
    failure_df.to_csv(tables_dir / "verse_batch_failures.csv", index=False)

    print("\n================ VERSE 2020 BATCH BENCHMARK SUMMARY ================")
    print(f"Completed Lumbar Spines: {completed_cases} ({len(screw_df)} pedicle screws)")
    print(f"Logged Failure/Skipped Cases: {len(failure_df)}")
    agg = construct_df.groupby("method")[
        [
            "mean_purchase_hu",
            "mean_clearance_mm",
            "mean_rod_dev_mm",
            "mean_endplate_tilt_deg",
            "mean_asymmetry_deg",
            "min_tip_dist_mm",
        ]
    ].agg(["mean", "std"]).round(2)
    print(agg.to_string())

    _, p_hu = wilcoxon(screw_df["default_purchase_hu"], screw_df["v2_purchase_hu"])
    avg_gain = (
        (screw_df["v2_purchase_hu"].mean() - screw_df["default_purchase_hu"].mean())
        / screw_df["default_purchase_hu"].mean()
        * 100.0
    )
    print(
        f"\nPer-Screw Purchase HU: {screw_df['default_purchase_hu'].mean():.1f} -> "
        f"{screw_df['v2_purchase_hu'].mean():.1f} HU (+{avg_gain:.1f}%, {format_pval(p_hu)})"
    )

    plot_batch_benchmark(screw_df, construct_df, figs_dir / "verse_batch_benchmark.png")
    print(f"[OK] Saved 4-panel benchmark plot -> {(figs_dir / 'verse_batch_benchmark.png').resolve()}")


if __name__ == "__main__":
    main()
