# BMD-Aware Clinical Multi-Objective Pedicle Screw Trajectory Planning (V3.0)

**“骨密度感知”的临床多目标智能椎弓根置钉路径规划引擎（支持 TT / CBT 双术式 + 多节段虚拟钛棒 + 多轴钉帽锥角约束）**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-2.6%20CUDA-ee4c2c.svg)](https://pytorch.org/)
[![3D Slicer Compatible](https://img.shields.io/badge/3D%20Slicer-STL%20Export-2ecc71.svg)](https://www.slicer.org/)

<p align="center">
  <img src="results/figures/verse815_bmd_construct_360.gif" width="660" alt="360-degree 3D lumbar construct with realistic threaded polyaxial screws and virtual titanium rods"/>
</p>

---

## 1. Key Technical Advances (V3.0, Grounded in 2016–2026 Literature)

1. **Integral Hollow-Thread-Shell HU Objective + 3 mm Anterior Length Maximization** *(Götschi et al. 2026; Knez et al. 2016)*:
   - Samples raw CT Hounsfield Units strictly over the **annular bone–thread engagement shell** ($r \in [0.78 R, R]$) and maximizes the **length- and diameter-scaled integral HU**, eliminating the short-screw failure mode exposed by *Tsagkaris et al. (2023)* while capping screw diameter at $\le 80\%$ of axial pedicle width.
2. **Endplate-Aligned Canonical Local Frame + Asymmetric Cortical Safety Margin** *(Zhang et al. 2023; Vijayan et al. 2019)*:
   - Aligns each vertebra to its least-squares superior endplate normal before corridor search (immune to lumbar lordosis), enforces **strict medial spinal-canal wall protection** alongside lateral/superior/inferior clearance, and reports standardized **Gertzbein–Robbins (A–E)** grades.
3. **Multi-Level Virtual Titanium Rod Conformity + Polyaxial Cap Accessibility Cone** *(Zhao et al. 2024; Knez et al. 2019)*:
   - Jointly optimizes L1–L5 ipsilateral screws via Iterative Coordinate Descent (ICD) to align polyaxial tulip saddles onto a smooth lordotic rod, enforcing the **$\pm 25^\circ$ polyaxial tulip accessibility cone**, bilateral tip collision avoidance ($\ge 4.0\text{ mm}$), bilateral symmetry, and superior facet joint avoidance (FJV).
4. **Dual-Mode Trajectory Engine: Traditional Trajectory (TT) vs. Cortical Bone Trajectory (CBT)** *(Santoni et al. 2009; Götschi et al. 2026)*:
   - Supports side-by-side optimization and 3D visualization of both **BDO-TT** and **BDO-CBT** on the same patient CT, plus **MedPlanning-style realistic polyaxial threaded screw STL export** for 3D Slicer.

<p align="center">
  <img src="results/figures/verse815_v3_tt_vs_cbt.png" width="880" alt="V3 3D side-by-side comparison of BDO-TT vs BDO-CBT"/>
</p>

---

## 2. VerSe 2020 Full-Cohort Benchmark (N = 40 Spines, 710 Screws)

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

* **Per-screw Integral HU gain (V3 Full TT vs. Default TT, $n=400$)**: **+15.8%** (Wilcoxon $p < 0.0001$), with longer average screws (`45.6` vs. `43.4 mm`), eliminating the short-screw trap (*Tsagkaris 2023*).
* **Cortical engagement (V3 BDO-CBT vs. Default TT, $n=310$)**: **+60.7%** mean interface HU ($p < 0.0001$) on compact `32.9 mm` trajectories with `34.3 mm` bilateral tip clearance.
* **Clinical Safety (Gertzbein–Robbins)**: **97.5% Grade A**, **100.0% Grade A+B**, **0% medial spinal-canal breach**, **0% Grade C/D/E** across 710 screws (comparable to *Vijayan 2019* [86.7% A / 98.7% A+B] and *Zhao 2024* [88.7% MGM / 100% CGM]).

---

## 3. Repository Structure

```text
spine-bmd-planning/
├── src/
│   ├── check_env.py                      # GPU CUDA & dependency verification
│   ├── 00_dicom_to_nifti.py              # De-identified DICOM -> NIfTI converter
│   ├── 01_segmentation.py                # TotalSegmentator L1-L5 segmentation & VerSe Dice check
│   ├── 01_visualize_3d.py                # PyVista 3D rendering + 3D Slicer LPS STL export
│   ├── 02_pedicle_bmd_planning_v2.py     # V2 multi-level planner + realistic threaded screw mesh
│   ├── 04_export_3d_gif.py               # Zero-shimmer global-palette 360-deg GIF exporter
│   ├── 05_pedicle_bmd_planning_v3.py     # V3.0 engine (Integral HU, Canonical Frame, Cap Cone, TT & CBT)
│   └── 06_batch_verse_v3_benchmark.py    # V3.0 VerSe 5-way ablation + CBT + runtime benchmark
├── docs/
│   └── literature_review_and_v3_roadmap.md
├── results/
│   ├── figures/                          # 360-deg GIF, TT vs CBT 3D render, V3 ablation plots
│   └── tables/                           # CSV benchmark tables & failure case logs
└── requirements.txt
```

---

## 4. Key References

1. **Götschi T, et al.** *Bone density-optimized pedicle screw planning enhances mechanical stability.* Eur Spine J, 2026;35(4):2115–2121.
2. **Zhao J, et al.** *Pedicle screw path planning for multi-level vertebral fixation.* Med Phys, 2024;51(3):1547–1560.
3. **Tsagkaris C, et al.** *Bone density optimized pedicle screw insertion.* Front Bioeng Biotechnol, 2023;11:1270522.
4. **Zhang Y, et al.** *Improving pedicle screw path planning by vertebral posture estimation.* Phys Med Biol, 2023;68:185011.
5. **Caprara S, et al.** *Bone density optimized pedicle screw instrumentation improves screw pull-out force in lumbar vertebrae.* CMBBE, 2022;25(4):464–474.
6. **Knez D, et al.** *Computer-assisted pedicle screw trajectory planning using CT-inferred bone density.* Med Phys, 2019;46(8):3543–3554.
7. **Vijayan R, et al.** *Automatic pedicle screw planning using atlas-based registration of anatomy and reference trajectories.* Phys Med Biol, 2019;64(16):165020.
8. **Goerres J, et al.** *Spinal pedicle screw planning using deformable atlas registration.* Phys Med Biol, 2017;62(7):2871–2891.
9. **Knez D, et al.** *Computer-assisted screw size and insertion trajectory planning for pedicle screw placement surgery.* IEEE TMI, 2016;35(6):1420–1430.
10. **Wasserthal J, et al.** *TotalSegmentator* (Radiol Artif Intell, 2023) & **Sekuboyina A, et al.** *VerSe* (MedIA, 2021).
