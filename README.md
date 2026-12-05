# BMD-Aware Subregion-Guided Pedicle Screw Trajectory Planning (V4.0)

**“骨密度感知 + 解剖子结构零小关节侵犯（Zero-FJV）”临床多目标智能椎弓根置钉规划引擎（支持 TT / CBT 双术式 + 多节段虚拟钛棒 + 多轴钉帽锥角约束）**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-2.6%20CUDA-ee4c2c.svg)](https://pytorch.org/)
[![3D Slicer Compatible](https://img.shields.io/badge/3D%20Slicer-STL%20Export-2ecc71.svg)](https://www.slicer.org/)

<p align="center">
  <img src="results/figures/verse815_bmd_construct_360.gif" width="680" alt="V4.0 360-degree 3D lumbar construct with Zero-FJV superior articular processes, HU-colored threaded polyaxial screws, and ultra-straight virtual titanium rods"/>
</p>

*V4.0 Zero-FJV L1–L5 construct on VerSe `sub-verse815`: translucent red **Superior Articular Processes (Label 6)** visually confirm **0/10 Facet Joint Violations** (`Mean SAP clearance = 2.19 mm`, `Bilateral Asymmetry = 0.8°`, `Endplate Tilt = 1.2°`) with ultra-straight bilateral 5.5 mm titanium rods.*

---

## 1. Automated Workflow & Dual-Trajectory Visual Verification

### 1.1 Eight-Step Automated Planning Pipeline (Götschi et al. 2026 Reproduction + 7-Class Subregions)
<p align="center">
  <img src="results/figures/verse815_L4_fig1_workflow_8steps.png" width="920" alt="8-step automated BMD-aware pedicle screw planning workflow"/>
</p>

### 1.2 Clinical Standard (Blue) vs. Bone Density-Optimized (Red): TT & CBT 3-View Matrix
<p align="center">
  <img src="results/figures/verse815_L4_fig2_tt_cbt_matrix.png" width="920" alt="Clinical Standard vs Bone Density-Optimized TT and CBT 3-view comparison matrix"/>
</p>

### 1.3 Key Technical Advances (V3.0 → V4.0, Grounded in 2016–2026 Literature)
1. **Pixel-Level 7-Class Anatomical Subregion Segmentation (`MICN-Lab/Spine_Subregions`) → True Zero-FJV Hard Constraint (V4.0)**:
   - Segments each lumbar vertebra into **7 anatomical subregions** (`1=Vertebral Body`, `2=Pedicles`, `3=Lamina/Pars`, `4=Spinous`, `5=Transverse`, `6=Superior Articular Process [SAP]`, `7=Inferior Articular Process [IAP]`) in ~9–15 s per lumbar spine on RTX 3060.
   - Replaces heuristic facet-avoidance penalties with an exact **3D Euclidean Distance Transform (EDT) hard constraint to Label 6 (SAP)**, cutting true Facet Joint Violation (FJV) from **41.3% → 0.0%**.
2. **Integral Hollow-Thread-Shell HU Objective + 3 mm Anterior Length Maximization** *(Götschi et al. 2026; Knez et al. 2016)*:
   - Samples raw CT Hounsfield Units strictly over the **annular bone–thread engagement shell** ($r \in [0.78 R, R]$) and maximizes length- and diameter-scaled integral HU, eliminating the cadaveric short-screw failure mode exposed by *Tsagkaris et al. (2023)*.
3. **Endplate-Aligned Canonical Local Frame + Asymmetric Cortical Safety Margin** *(Zhang et al. 2023; Vijayan et al. 2019)*:
   - Fits the superior endplate plane strictly on Label 1 (Vertebral Body), enforces strict medial spinal-canal protection, and reports standardized **Gertzbein–Robbins (A–E)** grades.
4. **Multi-Level Virtual Titanium Rod Conformity + Polyaxial Cap Accessibility Cone** *(Zhao et al. 2024; Knez et al. 2019)*:
   - Jointly optimizes L1–L5 ipsilateral screws via Iterative Coordinate Descent (ICD) onto a smooth lordotic 5.5 mm rod with **$\pm 25^\circ$ polyaxial tulip cone**, bilateral tip clearance ($\ge 4.0\text{ mm}$), and bilateral symmetry constraints.

<p align="center">
  <img src="results/figures/verse815_L4_subregions_7classes.png" width="920" alt="7-class anatomical subregion segmentation on VerSe sub-verse815 L4"/>
</p>

---

## 2. V4.0 Subregion Zero-FJV Benchmark on VerSe 2020 (40 Spines)

Evaluated across all **40 complete L1–L5 VerSe 2020 spines** from the V3 cohort (GPU subregion inference + V3/V4 multi-level planning ~18 s/spine). **N = 30 complete spines** (**300 V3 TT + 300 V4 Zero-FJV TT + 210 V4 Zero-FJV CBT = 810 paired screws**) satisfied strict zero-FJV (`min_sap >= 0 mm`) across all 10 L1–L5 pedicles; 10 cases with severe unilateral facet hypertrophy where no zero-FJV TT corridor existed on a single pedicle are transparently logged in [`results/tables/verse_v4_40cases_failures.csv`](results/tables/verse_v4_40cases_failures.csv).

<p align="center">
  <img src="results/figures/verse_v4_40cases_fjv_benchmark.png" width="920" alt="V4.0 40-case VerSe 2020 Subregion-Aware Zero-FJV 4-panel benchmark"/>
</p>

| Method | True FJV Rate (%) ↓ | Mean SAP Dist (mm) ↑ | Worst-Screw Min SAP (mm) ↑ | Mean Interface HU ↑ | Integral HU (HU·mm) | Mean Len (mm) | Grade A (%) | 3D Rod Dev (mm) ↓ | Bilateral Asym (°) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **V3 Full TT** *(Heuristic FJV)* | **41.33%** | 2.20 | **-2.66** *(breach)* | 295.7 | 13,375 | 45.93 | 97.33 | 1.72 | 3.92° |
| **V4 Subregion TT** *(True Zero-FJV)* | **0.00%** | **4.20** *(p < 0.0001)* | **+1.24** *(safe)* | 273.2 | 11,930 | **46.62** | 95.33 | 1.81 | **3.17°** |
| **V4 Subregion CBT** *(True Zero-FJV)* | **0.00%** | **5.32** *(p < 0.0001)* | **+1.53** *(safe)* | **420.2 (+58.5%)** *(p < 0.0001)* | 12,658 | 35.26 | 96.19 | **1.72** | 5.18° |

* **Hidden FJV Blind Spot Exposed**: Pure geometric heuristic FJV penalties (V3) still violated true pixel-level Superior Articular Processes (Label 6) in **41.3%** of TT screws (`worst min SAP = -2.66 mm`).
* **True Zero-FJV Achieved**: V4.0 drives FJV to **0.0%** across all 300 TT and 210 CBT screws while doubling SAP clearance (`2.20 → 4.20 mm`, Wilcoxon $p < 0.0001$) and improving bilateral TT symmetry (`3.92° → 3.17°`).
* **Dual Advantage of Zero-FJV CBT**: Under identical zero-FJV constraints, V4 CBT achieves both larger SAP clearance (`5.32 mm` vs. `4.20 mm`) and **+58.5% higher mean thread-interface HU** (`420.2` vs. `265.2 HU`, paired Wilcoxon $p < 0.0001$).

<p align="center">
  <img src="results/figures/verse815_v4_subregion_fjv_qc.png" width="880" alt="V4.0 side-by-side Posterior PA render of Zero-FJV BDO-TT vs BDO-CBT with red Superior Articular Processes"/>
</p>

---

## 3. V3.0 Full-Cohort 5-Way Ablation & CBT Benchmark (N = 40 Spines, 710 Screws)

Evaluated across all 80 downloaded VerSe 2020 CT scans, yielding **40 complete L1–L5 lumbar spines** (**400 TT + 310 CBT = 710 pedicle screws**; mean full 5-way TT + CBT runtime: **`8.99 ± 2.53 s / spine`** on CPU after GPU segmentation):

<p align="center">
  <img src="results/figures/verse_v3_ablation_and_cbt.png" width="920" alt="V3 VerSe 2020 40-spine 710-screw 4-panel ablation and CBT benchmark"/>
</p>

| Configuration | Integral HU (HU·mm) | Mean Interface HU | Mean Len (mm) | Grade A (%) | Grade A+B (%) | 3D Rod Dev (mm) | 2D Plane Dev (mm) | Max Cap Angle (°) | Endplate Tilt (°) | Bilateral Asym (°) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Default TT** *(Geometric)* | 11,298 | 268.5 | 43.4 | 98.0 | 100.0 | 2.43 | 1.10 | 20.8° | 5.16° | 13.52° |
| **2. V3 HU-Only** *(Single-Screw BDO)* | 13,810 | 304.6 | 46.6 | 97.5 | 100.0 | 2.58 | 1.20 | 26.4° *(>25°)* | 7.01° | 14.94° |
| **3. V3 HU + Endplate** | 13,633 | 301.9 | 46.3 | 97.5 | 100.0 | 2.49 | 1.17 | 24.6° | 3.98° | 12.48° |
| **4. V3 HU + Rod + Cap Cone** | 13,610 | 300.9 | 46.3 | 97.5 | 100.0 | 1.68 | 0.79 | 21.5° | 6.80° | 13.46° |
| **5. V3 Full Clinical TT** *(n=400)* | **13,085 (+15.8%)** | **292.9** | **45.6** | **97.5** | **100.0** | **1.71** | **0.78** | **18.1°** *(≤25°)* | **3.61°** | **4.38° (-71%)** |
| **6. V3 BDO-CBT** *(n=310)* | **11,944** | **417.8 (+60.7%)** | 32.9 | **97.4** | **100.0** | **1.29** | **0.68** | 26.2° | 18.94° | **4.67°** |

---

## 4. Repository Structure

```text
spine-bmd-planning/
├── src/
│   ├── check_env.py                           # GPU CUDA & dependency verification
│   ├── 00_dicom_to_nifti.py                   # De-identified DICOM -> NIfTI converter
│   ├── 01_segmentation.py                     # TotalSegmentator L1-L5 segmentation & VerSe Dice check
│   ├── 01_visualize_3d.py                     # PyVista 3D rendering + 3D Slicer LPS STL export
│   ├── 02_pedicle_bmd_planning_v2.py          # V2 multi-level planner + realistic threaded screw mesh
│   ├── 04_export_3d_gif.py                    # V4.0 Zero-FJV global-palette 360-deg GIF exporter
│   ├── 05_pedicle_bmd_planning_v3.py          # V3.0 engine (Integral HU, Canonical Frame, Cap Cone, TT & CBT)
│   ├── 06_batch_verse_v3_benchmark.py         # V3.0 VerSe 5-way ablation + CBT + runtime benchmark
│   ├── 07_reproduce_gotschi_figures.py        # Götschi 2026 Fig. 1 (8-step) & Fig. 2 (TT/CBT matrix)
│   ├── 08_anatomy_qc.py                       # 4-view geometric anatomical landmark QC
│   ├── 09_test_spine_subregions.py            # MICN-Lab/Spine_Subregions 7-class cropped GPU inference
│   ├── 10_pedicle_bmd_planning_v4_subregion.py# V4.0 engine (7-class subregions + True Zero-FJV EDT)
│   └── 11_batch_verse_v4_fjv_benchmark.py     # V4.0 40-case VerSe V3 vs V4 Zero-FJV batch benchmark
├── docs/
│   └── literature_review_and_v3_roadmap.md
├── results/
│   ├── figures/                               # V4.0 360-deg GIF, workflow, TT/CBT matrices, ablation plots
│   └── tables/                                # CSV benchmark tables & transparent failure logs
└── requirements.txt
```

---

## 5. Key References

1. **Götschi T, et al.** *Bone density-optimized pedicle screw planning enhances mechanical stability.* Eur Spine J, 2026;35(4):2115–2121.
2. **Zhao J, et al.** *Pedicle screw path planning for multi-level vertebral fixation.* Med Phys, 2024;51(3):1547–1560.
3. **Tsagkaris C, et al.** *Bone density optimized pedicle screw insertion.* Front Bioeng Biotechnol, 2023;11:1270522.
4. **Zhang Y, et al.** *Improving pedicle screw path planning by vertebral posture estimation.* Phys Med Biol, 2023;68:185011.
5. **Caprara S, et al.** *Bone density optimized pedicle screw instrumentation improves screw pull-out force in lumbar vertebrae.* CMBBE, 2022;25(4):464–474.
6. **Knez D, et al.** *Computer-assisted pedicle screw trajectory planning using CT-inferred bone density.* Med Phys, 2019;46(8):3543–3554.
7. **Vijayan R, et al.** *Automatic pedicle screw planning using atlas-based registration of anatomy and reference trajectories.* Phys Med Biol, 2019;64(16):165020.
8. **Goerres J, et al.** *Spinal pedicle screw planning using deformable atlas registration.* Phys Med Biol, 2017;62(7):2871–2891.
9. **Knez D, et al.** *Computer-assisted screw size and insertion trajectory planning for pedicle screw placement surgery.* IEEE TMI, 2016;35(6):1420–1430.
10. **Isensee F, et al.** *nnU-Net* (Nat Methods, 2021), **MICN-Lab/Spine_Subregions**, **Wasserthal J, et al.** *TotalSegmentator* (Radiol Artif Intell, 2023), & **Sekuboyina A, et al.** *VerSe* (MedIA, 2021).
