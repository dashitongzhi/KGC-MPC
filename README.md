# Paper 3 — KGC-MPC: Schur-Stable Bilinear Koopman Control & Safety-Constrained MPC

[![CI Verification](https://github.com/dashitongzhi/KGC-MPC/actions/workflows/ci.yml/badge.svg)](https://github.com/dashitongzhi/KGC-MPC/actions/workflows/ci.yml)

- **Public GitHub Repository**: [`https://github.com/dashitongzhi/KGC-MPC`](https://github.com/dashitongzhi/KGC-MPC)
- **Compiled IEEE Manuscript (10 pages, `0` box/font/hyperref warnings)**: [KGC-MPC_Koopman_Perturbation_Control_IEEE.pdf](KGC-MPC_Koopman_Perturbation_Control_IEEE.pdf)
- **Citation Metadata**: [CITATION.cff](CITATION.cff)
- **Turnkey Submission Suite & Journal Strategy**: [SUBMISSION_GUIDE.md](SUBMISSION_GUIDE.md), [submission/COVER_LETTER_IEEE.md](submission/COVER_LETTER_IEEE.md), [submission/DECLARATIONS_AND_METADATA.md](submission/DECLARATIONS_AND_METADATA.md), [submission/Graphical_Abstract.pdf](submission/Graphical_Abstract.pdf), [submission/Cover_Letter_IEEE_TCST.pdf](submission/Cover_Letter_IEEE_TCST.pdf), [submission/Cover_Letter_Automatica.pdf](submission/Cover_Letter_Automatica.pdf), [submission/Cover_Letter_IEEE_TCYB.pdf](submission/Cover_Letter_IEEE_TCYB.pdf), [submission/Highlights_Automatica.pdf](submission/Highlights_Automatica.pdf), [submission/Declaration_of_Interest_Elsevier.pdf](submission/Declaration_of_Interest_Elsevier.pdf)
- **Chinese Defense & Formula Study Guide (SJTU-816)**: [STUDY_GUIDE_CN.md](STUDY_GUIDE_CN.md)
- **Colab GPU Reproduction Notebook (Auto-Syncs to Drive)**: [colab_kgc_mpc_benchmark.ipynb](colab_kgc_mpc_benchmark.ipynb)

---

## 1. Control-Theoretic Contribution

Reprogramming single-cell transcriptional trajectories under genetic (CRISPRa/CRISPRi) or chemical dose perturbations requires stabilizing learned Koopman dynamics, quantifying finite-horizon reachability, and bounding off-target drift:

$$z_{t+1} = A z_t + B h(u_t) + \Phi_\eta\!\Big(\sum_{\ell=1}^q (g_\ell^\top h(u_t))(p_\ell^\top z_t)\,r_\ell,\; z_t\Big), \qquad A = U\,\mathrm{diag}(\gamma_{\mathrm{schur}}\tanh\sigma)\,V^\top$$

1. **Stiefel Polar-Factor Schur Contraction & Bilinear Small Gain (Prop. 1)**: Enforces $\|A\|_2 \le 0.95 < 1$, $\|A^t\|_2 \le 0.95^t$ for all $t \ge 1$, and unity Kreiss constant $\mathcal{K}(A)=1$ (eliminating non-normal Kreiss transient norm blow-up; all four saved weights satisfy $\sigma_{\max}(A)\in[0.8897,0.9492]$) together with Hill-log saturation $h(u)_j = u_j / (1 + \alpha_j u_j)$ and optional small-gain cone projection ($\eta = 0.04$).
2. **Finite-Horizon Controllability Gramian & $(1-1/e)$ Cocktails (Prop. 2)**: $W_c(S) = \epsilon I_r + \sum_{j \in S}\sum_{t=0}^{H-1}(A^t b_j)(A^t b_j)^\top$ provides monotone submodular $\log\det W_c(S)$ cocktail selection and forward-projection directional minimum-energy prioritization ($u_j^{\mathrm{dir}} = \|\Delta z\|_2^2 / (\Delta z^\top C_H b_j)$ giving $E_{\min}(j)$, distinct from signed cosine alignment $s_j$).
3. **Condensed FISTA-AL Safety-Tube MPC & Projected RPI Practical ISS (Props. 3–4, Algorithm 2, Remark 1, Theorem 1)**: Eliminates trajectory rollouts in condensed coordinates with Moreau-envelope $C^{1,1}$ smoothness (Prop. 3, matching `float64` within $1.99\times 10^{-6}$ relative $L_2$ control error) using warm-started BLAS / batched CUDA `FISTA-AL` (`CondensedSafeMPCSolver`) enforcing $\|P_\perp(z_t - z_{\mathrm{ref}})\|_2 \le \delta_{\mathrm{safe}}$. Bridging bilinear/Hill mismatch to bounded disturbance $\bar{w} := \eta R_z + \|B_S\|_2\sup_u\|h(u)-u\|_2 + \bar{w}_{\mathrm{bio}}$, pairing causal delay prediction $\hat{z}_{t+\tau|t} = A^\tau z_t + \sum_{d=1}^\tau A^{d-1}B_S u_{t-d}$ (Algorithm 2), empirical RPI tightening, and ancillary DARE feedback establishes recursive feasibility, tube invariance, and Practical ISS across both interior DARE equilibria ($\mathcal{X}_f$) and the zero-input boundary equilibrium ($A^\top P_0 A - P_0 = -Q$, $P_0 \succ 0$, $\kappa_f \equiv \mathbf{0}$, residual $5.33\times 10^{-15}$). Prop. 4 shows orthogonal projected gain trims infinite-horizon RPI conservatism by **$40.3\%$** ($\mu_\perp = 5.741$ vs.\ $9.609$ isotropic at $\rho(A_{\mathrm{cl}})=0.8102$), and Remark 1 aligns the ideal open-loop tube proof with Algorithm 2's online re-anchored, box-clamped, 1-step-guarded execution.

---

## 2. Empirical Highlights (Real GPU Benchmarks, 1,021,000 Cells)

Executed across four real public perturbation cohorts (`Tesla T4` for Norman/Adamson; `NVIDIA L4` for Sci-Plex3/4; shared `NVIDIA A100-SXM4-80GB` for TCST conic scaling, batch crossover, $N=20$ target stress tests, Kreiss diagnostics, and hyperparameter sensitivity with `results/environment_tcst.json` recording `exclusive_gpu_verified: false`, `active_compute_procs_at_finish: 2`; plus a verified 0-competing-process exclusive `NVIDIA L4` hardware CUDA-event cross-check in `results/environment_l4_exclusive.json` with `exclusive_gpu_verified: true`, `procs=0` before/during/after, `OMP_NUM_THREADS=2`):

| Cohort / Benchmark | Real Scale | Key Result | Honest Comparison / Trade-Off |
|---|---|---|---|
| **Norman 2019** (GSE133344) | `91,205` CRISPRa cells (`3` seeds) | `combo_seen2` DE20 $r = \mathbf{0.948}$ (`99.9%` dir); `combo_seen0` `+0.046` over Linear (`0.260 vs 0.214`); 15-block paired Wilcoxon vs `EDMD`: $p=8.54\times 10^{-4}$ ($q=4.27\times 10^{-3}$, `12/15` wins) | `GEARS-CoExpr` leads `unseen_single` (`0.477 vs 0.201`) via graph priors on unexcited $B_{:,j}$; overall 15-block parity ($p=0.454$) |
| **Adamson 2016** (GSE90546) | `68,603` CRISPRi cells (`3` seeds) | `unseen_single` DE20 $r = \mathbf{0.728}$ (`90.3%` dir), **`+0.048`** over KGC-Linear (`0.680`) | Beats `EDMD` (`0.000`) & `CPA` (`-0.027`); behind `GEARS-CoExpr` (`0.796`) |
| **Non-Normal Operator & Sensitivity** | Norman ($r=64$) | `KGC_Stiefel` ($\rho=0.8888, \sigma_{\max}=0.8897, \kappa(V)=75.73, \mathcal{K}=1.00$) drives exponential power decay $\|A^{20}\|_2: 0.890 \to \mathbf{0.095}$ and stabilizes gene-space 20-step rollout at `4.99`; $\gamma_{\mathrm{schur}}\in[0.80,0.99]$ holds `seen2` `0.938–0.941` | Dropping Stiefel (`No-Stiefel`) raises $\sigma_{\max}=1.0184$, stalls $\|A^{20}\|_2=0.988$, inflates gene-space rollout **$3.03\times$** (`15.13`), and collapses `combo_seen0` to `-0.005`; unpaired `EDMD` collapses to $\sigma_{\max}=0.189$ (1-step plateau `3.22`, no Kreiss surge) |
| **Unified Safety MPC & Cocktail** | Norman ($H=8$, $k=1..8$) | Unified `FISTA-AL` hits **`0.0%` nominal viol.** across all $\delta_{\mathrm{safe}}\in[0.05,0.85]$ (**`-77.0%`** drift at $\delta=0.05$: `0.0500 vs 0.2177` LQR); mismatch `Tube-MPC` hits **`0.0%` viol.** everywhere (`0.0275 vs 0.1247` at $\delta=0.05$) and **#1 lowest target err** (`0.696`) at $\delta=0.25$ | `Box-LQR` violates `100.0%` for $\delta\le 0.15$; cocktail $\log\det W_c(S)$ rises `-429.17 -> -379.75` (`Top-Norm` `-381.09`); `KGC_MinEnergy` leads unseen directional AUPRC (`0.625`) |
| **Conic Scaling, Batch Crossover & $N=20$ Ablations** | $H=4..32$, $r=32..256$, $B=1..256$, $N=20$ targets $\times$ 12 regimes (`240` ep./ctrl) | CPU BLAS Warm **`4.45–18.61 ms/step`** ($H=4..32$: `6.33 ms` @ $H=8$, `18.61 ms` @ $H=32$; **`110.9×`** vs `CVXPY-Clarabel SOCP` `2063.1 ms`, **`16.5×`** vs `CVXPY-SCS ADMM` `307.74 ms`, **`255.9×`** vs `Autograd-Adam` `4762.4 ms`, `0.17%–0.30%` gap, `100.0%` sat.; `4.35->13.22 ms` across $r=32..256$). Shared-A100 crosses CPU at **$B^\star=8$ (`5.24 ms/traj`)** to **`0.671 ms/traj`** (`p95=0.699 ms`) @ $B=64$ (varying `0.710–0.759 ms/traj` across separate concurrent dimension/horizon sweeps) and **`0.168 ms/traj`** ($B=256$). Exclusive `NVIDIA L4` shows tight reproducibility (crossing `4.81 ms` CPU at $B^\star=16$ `2.42 ms/traj`, reaching **`0.592–0.593 ms/traj`** @ $B=64, H=8$ and **`0.150 ms/traj`** [`0.149 ms` CUDA Event] @ $B=256$; $N=20$ batched `Tube-MPC` **`1.882–1.895 ms/traj`** at `100.0%` feas./sat.). `Tube-MPC (RPI+Delay)` hits **`100.0%` rec. feas. & `100.0%` sat.** across all 240 episodes (pooled `NormOff=0.425`) | Paired Wilcoxon BH-FDR ($N=20$): dropping RPI (`w/o RPI`) drops sat. to `90.0%` ($\kappa=1$) / `95.4%` ($\kappa=5$, `NormOff=0.703`, pooled $q=1.80\times 10^{-39}$); `w/o Delay-Pred` raises $\tau=3$ drift `+55.3%` (`0.531 vs 0.342`, $q=6.36\times 10^{-6}$); `w/o Ancillary` coasts with lower drift (`0.386`, $q=8.79\times 10^{-32}$) at higher tracking cost; `Box-LQR` fails (`70.2%` sat., $q_{\mathrm{sat}}=3.41\times 10^{-25}$; $\kappa=5$ `53.7` NormOff) |
| **Sci-Plex3** (GSE139944) | **`762,795`** cells (`188` drugs, `3` seeds) | **9/9 clean sweep (#1 MSE, DE20 $r$, Dir. across all 3 lines)**: MSE `0.0175±0.0001` (A549), `0.0165±0.0002` (MCF7), `0.0123±0.0000` (K562) | **#1 DE20 $r$** (`0.753` A549, `0.592` MCF7, `0.512` K562) & **#1 Dir.** (`0.929`, `0.819`, `0.781`); `MCF7` Gramian AUROC `0.701` (`Random 0.396`) |
| **Sci-Plex4** (GSM4150379) | `98,397` dual-drug HDACi cells (`3` seeds, matched hyperparams) | `Small-Gain Bilinear` ($\eta=0.04$) cuts A549 MSE **`1.89x`** (`0.0413±0.030 -> 0.0219±0.005`, **`6.3x` lower SD**, `DE20 r = 0.911±0.07`) & MCF7 (`0.0464 -> 0.0292±0.004`, beating `KGC-Linear` `0.0326`) | Static 1-step `CPA-style Dose-AE` (`0.0156` A549, `0.0099` MCF7) retains lower static regression error on this 9-drug dual matrix |

---

## 3. Repository Structure & Reproducible Verification

```text
KGC-MPC/
├── KGC-MPC_Koopman_Perturbation_Control_IEEE.pdf   # 10-page IEEE compiled manuscript (0 LaTeX/Font/Box/Hyperref warnings)
├── CITATION.cff / LICENSE / requirements.txt / .gitignore / .github/workflows/ci.yml
├── README.md / STUDY_GUIDE_CN.md / SUBMISSION_GUIDE.md / colab_kgc_mpc_benchmark.ipynb
├── submission/
│   ├── author_profile.template.json / COVER_LETTER_IEEE.md / DECLARATIONS_AND_METADATA.md
│   ├── cover_letter_ieee_tcst.tex -> Cover_Letter_IEEE_TCST.pdf
│   ├── cover_letter_automatica.tex -> Cover_Letter_Automatica.pdf
│   ├── cover_letter_ieee_tcyb.tex -> Cover_Letter_IEEE_TCYB.pdf
│   ├── highlights_automatica.tex -> Highlights_Automatica.pdf (5 items <= 85 chars)
│   ├── declaration_of_interest.tex -> Declaration_of_Interest_Elsevier.pdf
│   └── Graphical_Abstract.{pdf,png} (300 DPI) [+ IEEE_LaTeX_Source_Submission.zip via build script]
├── manuscript/ (main.tex [\RequirePackage[T1]{fontenc}], references.bib [36 keys], figures/p3_fig1..6, tables/p3_tab1..4)
├── src/        (kgc_mpc.py, baselines.py, data_loader.py, run_kgc_suite.py, run_tcst_benchmarks.py, run_l4_exclusive_audit.py, make_assets.py, apply_author_info.py, build_submission_bundle.py, verify_paper.py)
├── tests/      (smoke_test.py)
├── results/    (21 real GPU CSV/JSON artifacts incl. mpc_realtime_l4_exclusive.csv, environment_l4_exclusive.json, r2_theory_diagnostics.json)
└── weights/    (norman_kgc_seed0.npz, sciplex3_{A549,MCF7,K562}_kgc.npz)
```

### Verification & Submission Commands

```sh
pip install -r requirements.txt
python3 -B tests/smoke_test.py
python3 -B src/make_assets.py
python3 -B src/build_submission_bundle.py
python3 -B src/verify_paper.py

# Stamp real author profile and rebuild full turnkey bundle before portal upload:
cp submission/author_profile.template.json submission/author_profile.json
python3 -B src/apply_author_info.py --profile submission/author_profile.json --build
```

---

## 4. Target Venue & Independence Statement

- **Primary Target**: *IEEE Transactions on Control Systems Technology (IEEE TCST)* (`Cover_Letter_IEEE_TCST.pdf` + 10-page `IEEEtran` manuscript + `Graphical_Abstract.pdf` + `IEEE_LaTeX_Source_Submission.zip`).
- **Additional Venues**: *Automatica* (`Cover_Letter_Automatica.pdf` + `Highlights_Automatica.pdf` + `Declaration_of_Interest_Elsevier.pdf` + `<= 200`-word abstract) and *IEEE Transactions on Cybernetics (IEEE TCYB)* (`Cover_Letter_IEEE_TCYB.pdf`).
- **Standalone Independence**: This repository is a completely self-contained, standalone single-paper codebase and manuscript. All theory, proofs, experiments, figures, and submission artifacts are original to **KGC-MPC** with zero dependency on any external manuscript or submission ordering.
