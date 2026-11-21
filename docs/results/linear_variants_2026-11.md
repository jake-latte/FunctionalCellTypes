# The linear-teacher variants, finite and extensive: results, November 2026

Item 5 of `docs/issues/linear-variants-program.md`. The three tasks: (i) orthonormal W_X, W_Y,
isotropic centred latents; (ii) Gaussian W_X, W_Y, isotropic centred latents; (iii) orthonormal
maps, anisotropic centred latents (half-widths 1, 0.7, 0.4). Each is run in two regimes:
**finite** (P = 256, D = 16, N = 128 to 1024) and **extensive** (P = 2N, D = N, so γ = 1,
N = 64 to 1024). Every setting is an SGLD ensemble at β = 15 with B = 8 chains and 101 samples
per chain.

## Verdict

- **Every task is solved in both regimes, at every N, by a wide margin.** The posterior mean's
  held-out mse is 0.032 to 0.038 (finite) and 0.052 to 0.067 (extensive). The training-mean
  baseline is 0.19 to 0.38. The margin is 420 to 2900 SE (over chains).
  - The test is easy here. The latents are centred, so the training mean of y is exactly 0, and
    that baseline is the error of predicting 0, the whole variance of y.
  - On that scale the posterior mean leaves 9 to 10% of the variance (finite (i), (ii)), 19 to
    20% (finite (iii)), 15 to 19% (extensive (i), (ii)) and 28 to 30% (extensive (iii))
    unexplained.
  - Even single samples beat the baseline: 0.034 to 0.053 (finite) and 0.13 to 0.19
    (extensive). In `large_data` (uncentred latents) they could not.
- **The networks agree with the general mean field to within their sampling noise**, except at
  the smallest extensive width.
  - The posterior-mean Φ is 0.13 to 0.68% (relative Frobenius) from the exact saddle point at
    every finite N and at extensive N ≥ 128. That is the noise of the 8-chain mean: the debiased
    distance is 0 to 0.27%, within 2 SE of 0.
  - tr Φ / P agrees to within 1.4 SE, while the data moved it 29 to 61% above the prior saddle
    point.
  - At extensive N = 64 the distance is larger in every task: 1.13 ± 0.26% (i), 1.30 ± 0.27%
    (ii) and 0.97 ± 0.46% (iii) debiased (4.3, 4.7 and 2.1 SE), 3% of what the data moved, and
    tr Φ / P is +1.3 to +2.7 SE. This is presumably the finite-width correction the saddle
    point drops. It is gone by N = 128.
- **The ansatz equals the general solve in (i) and (iii) and differs in (ii), and the networks
  follow the general solve.**
  - In (i) and (iii) the ansatz is 8e-10 to 8e-8 from the general solve. That is the rounding
    of the float32 data (commutator 3.5e-9 to 4.6e-8).
  - In (ii) the XXᵀ-basis ansatz is 8.3 to 8.8% off (finite) and 1.6 to 6.9% off (extensive,
    shrinking with N as the Gaussian maps become orthogonal: commutator 0.049 to 0.0016).
  - The samples' kernel is 11 to 89 SE from the ansatz in (ii) (1.58 ± 0.06% at extensive
    N = 1024). It sits within noise of the general solve. So the data distinguish the two even
    where the ansatz is only 1.6% off.
- **Modularity: the hidden units are not modular, and learning leaves their tuning statistics
  where the prior put them.**
  - The shuffle-corrected MIR is 0.59 to 0.61 for the isotropic tasks and 0.64 to 0.67 for (iii).
    The axis alignment of the units' latent directions is 0.83 in every task and regime, the
    mean for directions isotropic in R³ (0.831). The chains' initial states, drawn from the
    prior, give the same numbers within about 2 SE (the largest gap is −0.022 ± 0.010, extensive
    (iii) at N = 128).
  - The one exception is a small rise of the MIR in finite (iii) at large N: +0.011 ± 0.003 at
    N = 1024 (4.2 SE), +0.013 ± 0.004 at N = 512 (3.3 SE). It does not appear in extensive
    (iii).
  - The shuffle chance level (about 0.07) is not the right reference: random linear mixtures of
    three latents already score a corrected MIR near 0.6.

## What was run

- **ROOTs** (the PI's SLURM runs, all 12 + 15 settings done):
  `/ceph/scratch/jlaherty/Projects/FunctionalCellTypes/linear_finite-exp` (exp_hash
  fa2abaa8349d) and `.../linear_extensive-exp`.
  - Their exp.json differs from the current presets only in `meanfield.n_points = 100`: they
    were initialised before the exact solve took all points by default. Every train hash
    equals the current preset's.
  - The view solves on all P points whatever n_points says (`setting_meanfield`).
- **Notebooks** (executed, committed): `notebooks/linear_variants_finite.ipynb` and
  `notebooks/linear_variants_extensive.ipynb`, built by
  `python notebooks/build_linear_variants.py ROOT --out notebooks/linear_variants_<regime>.ipynb`
  on the CPU (`OMP_NUM_THREADS=8`).
  - The cell ids are the same in both: the settings in cell-005 and the solves in cell-007.
  - Task (i)'s sections 1 to 6 are cell-011, 013, 015, 017, 019 and 021; (ii)'s cell-025 to
    035; (iii)'s cell-039 to 049 (in steps of 2). The summary of every setting is cell-051.
- **CSVs**: `docs/results/linear_variants_2026-11/summary_finite.csv` and `summary_extensive.csv`,
  written by `python scripts/linear_variants_summary.py ROOT OUT.csv`. They hold the same
  `summary_row` numbers as cell-051. Every number below is from them or from the cell named.
- **Writes into the ROOTs**: one `analysis/linear_variants.pt` per setting (12 + 15 files,
  122 MB in all), the view's sample reduction. A listing of every file before and after (in
  the worktree's tmp/) differs by exactly those files.

## Numbers per task and regime

### 1. Solved? (held-out mse against the noise-free teacher; cell-011 / 025 / 039)

| regime | task | N | one sample | posterior mean ± SE | training-mean baseline | margin (SE) |
|---|---|---|---|---|---|---|
| finite | (i) | 128 / 1024 | 0.0531 / 0.0343 | 0.0355 ± 0.0004 / 0.0320 ± 0.0001 | 0.344 | 845 / 2171 |
| finite | (ii) | 128 / 1024 | 0.0528 / 0.0343 | 0.0353 ± 0.0003 / 0.0321 ± 0.0001 | 0.335 | 943 / 2252 |
| finite | (iii) | 128 / 1024 | 0.0499 / 0.0374 | 0.0381 ± 0.0003 / 0.0359 ± 0.0001 | 0.190 | 510 / 1187 |
| extensive | (i) | 64 / 1024 | 0.186 / 0.182 | 0.0658 ± 0.0004 / 0.0617 ± 0.0001 | 0.344 / 0.342 | 727 / 2759 |
| extensive | (ii) | 64 / 1024 | 0.189 / 0.182 | 0.0588 ± 0.0004 / 0.0612 ± 0.0001 | 0.381 / 0.344 | 793 / 2902 |
| extensive | (iii) | 64 / 1024 | 0.137 / 0.134 | 0.0561 ± 0.0002 / 0.0536 ± 0.0001 | 0.189 / 0.188 | 565 / 1571 |

- In the finite regime the data are the same at every N, and the single-sample error falls
  towards the posterior mean's as N grows: the output variance of one sample is O(γ) = O(16/N).
- In the extensive regime γ = 1 at every N, and one sample stays about 3 times worse than the
  posterior mean.
- Every width is in the CSVs. The posterior mean shrinks its outputs towards 0: the slope of
  predicted against true is visibly below 1, about 0.6 by eye, in the extensive notebook's
  cell-025 panels at N = 1024. It was not fitted.

### 5. The general mean field against the samples (cell-019 / 033 / 047)

Each entry is the relative Frobenius distance of the posterior-mean Φ from the exact saddle point
on the training points, raw / chain-mean noise / debiased ± SE, then tr Φ / P of the samples
± SE against the mean field.

| regime | task | N | raw / noise / debiased | tr Φ / P: samples vs mean field (prior saddle) |
|---|---|---|---|---|
| finite | (i) | 128 | 0.63% / 0.58% / 0.25 ± 0.49% | 0.4396 ± 0.0011 vs 0.4400 (0.3165) |
| finite | (i) | 1024 | 0.23% / 0.23% / 0.04 ± 0.74% | 0.4627 ± 0.0005 vs 0.4632 (0.3395) |
| finite | (ii) | 1024 | 0.28% / 0.22% / 0.18 ± 0.23% | 0.4689 ± 0.0005 vs 0.4696 (0.3536) |
| finite | (iii) | 1024 | 0.16% / 0.21% / 0 | 0.2427 ± 0.0003 vs 0.2429 (0.1881) |
| extensive | (i) | 64 | 1.41% / 0.84% / 1.13 ± 0.26% | 0.2758 ± 0.0003 vs 0.2752 (0.1757) |
| extensive | (ii) | 64 | 1.55% / 0.84% / 1.30 ± 0.27% | 0.3269 ± 0.0005 vs 0.3256 (0.2020) |
| extensive | (iii) | 64 | 1.31% / 0.88% / 0.97 ± 0.46% | 0.1472 ± 0.0003 vs 0.1468 (0.1073) |
| extensive | (i) | 1024 | 0.18% / 0.22% / 0 | 0.2719 ± 0.0002 vs 0.2721 (0.1755) |
| extensive | (ii) | 1024 | 0.17% / 0.22% / 0 | 0.2747 ± 0.0003 vs 0.2749 (0.1769) |
| extensive | (iii) | 1024 | 0.13% / 0.19% / 0 | 0.1479 ± 0.0001 vs 0.1480 (0.1078) |

- "0" means the debiased squared distance came out negative: the raw distance is all noise.
- The pooled trace of each span of Φ_mf agrees as well (the tables of the cells named).
- The posterior-mean outputs on the training points are 0.4 to 1.7% (finite) and 3.3 to 5.2%
  (extensive, the larger output noise of D = N outputs) from the kernel predictor. Debiased,
  that is 0 to 0.9% and 0 to 2.1%, the largest at extensive N = 64.
- **Convergence at γ = 1: every exact solve converged.** The presets have L = 1, and α = 8.5 to
  137 is not small next to Φ, so the slow regime (γ ≈ 1, α ≪ Φ, L ≥ 2) is not met. The general
  solve took 11 to 18 sweeps in the extensive regime and 26 to 106 in the finite one. Each
  ansatz took 11 to 19, and the Y = 0 reference always converged (cell-007 of each notebook).

### 6. The ansatz against the general solve (cell-021 / 035 / 049)

| regime | task | commutator | ansatz xx vs general | ansatz yy vs general | samples vs ansatz xx (debiased ± SE) |
|---|---|---|---|---|---|
| finite | (i) | 3.2e-8 | 5.1e-8 to 5.3e-8 | 1.9e-7 | = samples vs general |
| finite | (ii) | 0.106 | 8.3 to 8.8% (32% of the learned part) | 18% | 8.4 ± 0.09% to 9.0 ± 0.3% |
| finite | (iii) | 4.6e-8 | 1.2e-8 | 6.9e-8 | = samples vs general |
| extensive | (i) | 3.5e-9 to 3.3e-8 | 2.8e-8 to 8.2e-8 | 5.8e-8 to 1.7e-7 | = samples vs general |
| extensive | (ii) | 0.049 (N 64) to 0.0016 (N 1024) | 6.9% to 1.6% | 16% to 2.6% | 8.0 ± 0.3% to 1.58 ± 0.06% |
| extensive | (iii) | 6e-9 to 3.7e-8 | 8.5e-10 to 1.2e-8 | 8.5e-9 to 5.2e-8 | = samples vs general |

- The commutator is that of the float32 training data. With float64 data it is 1e-16, and the
  tests check that the ansatz then equals the general solve to 1e-8.
- In (ii) the YYᵀ basis is about twice as far as the XXᵀ basis, as `ansatz-meanfield` found.

### 2. Tuning (cell-013 / 027 / 041; samples at the last epoch against the prior)

| regime | task | N | MIR corrected: samples / prior | axis alignment: samples / prior | MI-overlap contrast: samples / prior |
|---|---|---|---|---|---|
| finite | (i) | 1024 | 0.606 ± 0.005 / 0.604 ± 0.002 | 0.833 / 0.832 | 2.85 / 2.84 |
| finite | (ii) | 1024 | 0.604 ± 0.004 / 0.602 ± 0.002 | 0.832 / 0.832 | 2.84 / 2.84 |
| finite | (iii) | 1024 | 0.666 ± 0.002 / 0.655 ± 0.002 | 0.833 / 0.832 | 3.49 / 3.36 |
| extensive | (i) | 1024 | 0.603 ± 0.003 / 0.603 ± 0.002 | 0.831 / 0.831 | 2.83 / 2.85 |
| extensive | (ii) | 1024 | 0.602 ± 0.003 / 0.603 ± 0.002 | 0.831 / 0.831 | 2.83 / 2.85 |
| extensive | (iii) | 1024 | 0.651 ± 0.003 / 0.650 ± 0.002 | 0.831 / 0.831 | 3.36 / 3.27 |

- A unit of a linear network on a linear teacher has rate z · r_i. Its latent direction r_i is
  its whole tuning.
- The axis alignment, max_k |r_ik| / |r_i|, is 0.83 for the samples and the prior alike. That
  is its mean for directions isotropic in R³ (0.8312, a Monte Carlo of 10⁶ directions), so the
  units' directions are as rotation-invariant in latent space as the prior's for every task. In (iii) too: there the anisotropy is in the
  latents' widths, not in the directions the units read.
- The higher MIR of (iii), samples and prior alike, comes from the MI. A latent with a larger
  width carries more of every unit's rate variance.
- The block contrast of the overlaps (pairs preferring the same latent against the others) is
  2.8 to 3.5. That is a selection effect of sorting by preferred latent, since the prior gives
  the same.
- The rate-overlap matrices show no block structure (cell-013 / 027 / 041, last figure).

### 3. Kernels and eigenvectors (cell-015 / 029 / 043)

- Every kernel has rank 3. Beyond it the eigenvalues are 1e-13 to 1e-16 of the top one.
  XXᵀ = YYᵀ in (i) and (iii), up to the scale of variance matching.
- The samples' Φ and the mean-field Φ have the same eigenvalues to about 0.3% at N = 1024. At N = 1024:
  finite (i) 45.94, 38.83, 33.68 against 46.06, 38.78, 33.73; extensive (iii) 184.8, 86.85,
  31.27 against 184.9, 87.02, 31.28.
- **Labels inside near-degenerate spans are chain-specific, as expected.**
  - In extensive (i) the relative gaps of Φ_mf's eigenvalues fall from 20% at N = 64 to 2% at
    N = 1024.
  - At N = 512 (gaps 4.0%, 2.3%) the labelled eigenvector cosines of single chains drop to 0.80.
    The pooled span stays at 1.0000 (cell-015 of the extensive notebook, last table).
  - Where all three modes form one span, it is the whole of range Z. The pooled alignment is
    then trivially 1, and the pooled trace equals tr Φ.
- In (iii) the gaps are 50 to 70%, and every chain's labelled eigenvectors align with the mean
  field's to 0.999 or better.
- The latent loadings of the top eigenvectors are mixtures of the latents in the isotropic
  tasks. That is an arbitrary rotation, the same for XXᵀ, Φ and Φ_mf. In (iii) they are
  close to the latent axes.

### 4. The commutator (cell-017 / 031 / 045)

‖[XXᵀ, YYᵀ]‖ / (‖XXᵀ‖ ‖YYᵀ‖):
- (i) and (iii): 3.5e-9 to 4.6e-8, the float32 rounding of the data.
- (ii): 0.106 (finite) and 0.049, 0.023, 0.011, 0.0032, 0.0016 (extensive, N = 64 to 1024),
  roughly halving per doubling of N as W_XᵀW_X → (D/K) I.

## Things that look wrong or deserve a second look

1. **The ROOTs' exp.json records `meanfield.n_points = 100`** (above). Anything else that runs
   `fct exp` solve stages on these ROOTs would solve 100-point subset problems. The view
   overrides it. A fresh `exp init` from the current presets would not record it.
2. **The "solved" criterion is weak for centred tasks.** The training-mean baseline equals the
   zero predictor. A sharper reference, if wanted, is the exact posterior-mean theory of
   `large_data_2026-11.md` or the fraction of variance unexplained quoted above.
3. **Extensive N = 64 deviates from the saddle point by about 1% (4 SE) in every task.** This is
   presumably the O(1/N) correction. The K x K importance-sampling theory of
   `scripts/large_data_theory.py` would say whether the samples match the exact finite-N
   posterior there. It was not run here.
4. **Finite (iii): the MIR rises by 0.011 (4 SE at N = 1024) from prior to posterior.** The axis
   alignment does not move. It is small and absent in extensive (iii); its cause is not
   identified.
5. **The extensive notebook records the ROOT path in its parameter cell**, as any executed
   notebook does. The source notebook has none.

## Open questions for the PI

1. Is "posterior mean below the training-mean baseline" still the criterion you want, given that
   with centred latents it is the zero predictor?
2. Should extensive N = 64 be compared with the exact finite-N theory (the K x K importance
   sampling of large-data-results), to see whether the 1% gap is the expected 1/N correction?
