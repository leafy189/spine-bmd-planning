# Literature Synthesis (`bmdingzi` 9 Papers) & V3.0 Upgrade Roadmap

## 1. Taxonomy of the 9 Core Papers

| Lineage | Paper | Venue & Year | Core Method / Objective | Validation & Key Quantitative Finding | Main Limitation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **BDO Trilogy (Balgrist / ETH)** | **Caprara et al.** | *CMBBE* 2022 | GA maximizing $\sum E_{mod}$ ($\rho=47+1.22\cdot\text{HU}$, $E=757\rho^{1.94}$) | In silico FEA (40 pedicles): pull-out **+26%** ($p=0.004$) | FEA only; no length constraint; no rod alignment |
| **BDO Trilogy (Balgrist / ETH)** | **Tsagkaris et al.** | *Front Bioeng* 2023 | Tested Caprara GA unchanged on cadavers | 25 cadaver vertebrae: **failed overall** (698.7 vs 900.6 N) because GA picked **shorter screws (40 vs 50 mm)** | Exposed the **short-screw trap** of unconstrained power-law $E_{mod}$ |
| **BDO Trilogy (Balgrist / ETH)** | **Götschi et al.** | *Eur Spine J* 2026 | Exhaustive search maximizing **summed raw HU**; diameter $\le 80\%$ pedicle width; length to **3 mm anterior border**; separate TT & CBT templates | 30 cadaver vertebrae: **TT +43.1%** ($p=0.004$), **CBT +37.0%** ($p=0.034$); trajectory HU $\rho=0.65$ vs body HU $\rho=0.41$ | Single-screw only; no multi-level rod alignment |
| **Parametric + Fastening Strength** | **Knez et al.** | *IEEE TMI* 2016 | Superquadric VB/pedicle + CMA-ES maximizing **hollow thread-shell** CT intensity with radial Gaussian attenuation | 11 thoracic patients (74 screws): fastening strength **+48±26%** ($p<0.01$) | Slow (~2 min/structure); single-level only |
| **Parametric + Surgical Practice** | **Knez et al.** | *Med Phys* 2019 | Adds endplate parallelism $\mathcal{F}_{ST}$ + midsagittal entry-spread rod proxy $\mathcal{F}_{SC}$; 7-way ablation | 25 pediatric cases (204 screws): **96.6% Grade A+B** | Uses rod proxy rather than explicit 3D rod; EOS reconstruction error |
| **Multi-Level Rod Planning (Jishuitan)** | **Zhao et al.** | *Med Phys* 2024 | Cylindrical safe passage (SSPZ) + **polyaxial screw cap cone ($\omega$)** + **2D rod plane $\xi$** joint MVPT optimization | 420 lumbar screws: **88.7% MGM, 100% CGM (0 breaches >2mm)** | Geometry-only (no BMD/HU); fixed 6 mm screw; no bilateral tip collision check; 2D plane limits scoliosis |
| **Posture-Guided DL (Jishuitan)** | **Zhang et al.** | *PMB* 2023 | `YOLOPOSE3D` (quaternion 6-DoF pose) → **canonical vertebral re-orientation** → 3D U-Net → orthogonal-projection SVM | 300 scoliosis screws: **0% frank penetration** vs 23.3% for Kausch 2021 alone | Single-vertebra only; geometry-only |
| **Deformable Atlas (Johns Hopkins)** | **Goerres et al.** | *PMB* 2017 | CPD non-rigid registration + Mean Value Coordinates (MVC) + voxel accumulation map | 40 vertebrae (60 trajectories): pedicle center error 1.05 mm, angle 3.01° | Needs prior segmentation; geometry-only; ~10 min runtime |
| **Segmentation-Free Atlas (Johns Hopkins)** | **Vijayan et al.** | *PMB* 2019 | Active Shape Model (ASM) directly on CT/CBCT + MVC point-cloud fit + **asymmetric Gertzbein-Robbins margin** (strict medial min vs lateral/sup/inf median) | 400 CT trajectories (98.7% Grade A+B) + 30 O-arm CBCT (92.9% Grade A+B) | Manual centroid init; no BMD/HU; no multi-level rod alignment |

---

## 2. Key Secondary References Uncovered (Must-Know Citations)

- **CT HU & Pull-out Biomechanics**:
  - Schreiber et al. (*JBJS Am* 2011) — Clinical CT HU as BMD/strength proxy.
  - Chapman et al. (*J Biomech Eng* 1996) — Classic cancellous screw pull-out shear equation.
  - Rho et al. (*Med Eng Phys* 1995) & Keller (*J Biomech* 1994) — HU-to-density-to-modulus power laws.
  - Li et al. (*Eur Radiol* 2022) & Sakai et al. (*J Orthop Sci* 2018) — Trajectory-specific HU outperforms vertebral-body HU for predicting clinical screw loosening.
  - Santoni et al. (*Spine J* 2009) — Foundational Cortical Bone Trajectory (CBT) definition.
- **Competing Planners & FEA Benchmarks**:
  - Kausch et al. (*Proc SPIE Med Imaging* 2021) — U-Net screw-mask prediction baseline.
  - Solitro & Amirouche (*Med Eng Phys* 2016) & Lee et al. (*IJMRCAS* 2012) — Early cortical-contact screw planners.
  - Widmer et al. (*CMBBE* 2020) — Automated patient-specific FEA pull-out testbench.

---

## 3. Recommended V3.0 Upgrades for `spine-bmd-planning`

1. **[P0] Integral Hollow-Thread-Shell HU + 3 mm Anterior Length Maximization** (`Götschi 2026` + `Knez 2016`): Replace mean HU with summed HU over the annular thread shell ($r \in [0.75R, R]$) and enforce tip advancement to 3 mm from anterior cortex—eliminating the `Tsagkaris 2023` short-screw failure mode.
2. **[P0] Canonical Local Re-Orientation + Asymmetric Medial/Lateral Safety Margin** (`Zhang 2023` + `Vijayan 2019`): Transform each vertebra into its superior-endplate canonical frame before corridor search, and enforce strict medial (spinal canal) clearance $\ge 1.0\text{ mm}$ with $\ge 0.5\text{ mm}$ lateral/sup/inf tolerance + full Gertzbein-Robbins A–E grading.
3. **[P1] Polyaxial Screw Cap Accessibility Cone ($\omega \le 25^\circ$) + Rod Contouring Metric** (`Zhao 2024`): Explicitly verify that the virtual rod tangent lies within each polyaxial tulip head's $\pm 25^\circ$ mechanical cone and report rod bending curvature / planar deviation.
4. **[P1] Dual-Mode TT vs. CBT Optimization** (`Götschi 2026`): Add Cortical Bone Trajectory (CBT) entry/angulation mode to benchmark `Default-TT` vs. `BDO-TT` vs. `BDO-CBT` on the same VerSe osteoporotic cohort.
5. **[P2] Full 5-Way Ablation Matrix + Runtime Benchmark** (`Knez 2019`): Report complete ablation (`Default`, `HU-Only`, `HU+Endplate`, `HU+Rod`, `Full V3`) and per-case runtime.
