# The `large_data` run (SLURM 4187757): results, November 2026

## Verdict

- **The large-data limit behaves as the theory says, at every N.** The posterior is no longer
  the prior. Φ is O(1), the same at every width, and 12 to 25% below its prior value. All 15
  Φ observables agree with the exact finite-N theory for each width's realised data to within
  2.6 SE of the 8 chains at every N, and to within 2.1% in relative terms. The width to
  width zigzag of Φ is reproduced as well: it comes from the realised datasets, not from noise
  in the sampler. The fitted shrinkage of the teacher's latent directions is
  (0.57, 0.14, 0.05) at N = 1024, as the saddle-point note predicts.
- **The samples still do not beat the training-mean baseline, and the theory says they cannot
  at β = 10.** On held-out data a single sample has mse 0.126 to 0.129. The per-output
  training-mean baseline is 0.042 to 0.047. The posterior mean (chain-averaged and debiased)
  is 0.043 to 0.053: at the baseline at N = 64, and 7 to 84 SE above it at N ≥ 128. The run
  matches the theory on both numbers. So the "prior, not posterior" problem is cured, but
  "worse than a constant" is not. That second result is a property of β = 10 for this teacher,
  not a fault of the sampler. In the N → ∞ limit a sample beats the training-mean baseline only
  above β ≈ 45. The posterior mean beats it above β ≈ 10.7.
- **Mixing is good at N = 1024 and doubtful below it.** At N = 1024 every R-hat is below 1.01
  and no energy-test pair rejects. At N ≤ 256, R-hat is 1.02 to 1.15 with the expected
  short-chain warnings. At N = 512, R-hat is 1.014 to 1.018 for 8 of 10 observables with no
  short-chain warning, and 8 of 28 energy-test pairs have p < 0.05. That N = 512 result was not
  expected and is not explained.
- **The SGLD step bias is visible only in the error, and only at N = 1024.** The train and
  held-out mse are 1.5% above the theory there (+11.7 and +11.3 SE). The known 5 to 6% Euler
  bias on the stiffest mode does not show up in Φ (−0.1 to +0.3%). float32 shows nothing
  pathological.
- **Fitness as the "extensive" sub-experiment of linear-variants-program: yes as a regime,
  with two conditions.** The readout `sqrt_D_over_N` regime does what it should: O(1) Φ shaped
  by the data, an N-independent saddle point, and an exact theory the run matches. Two
  conditions, though:
  1. **β.** At β = 10, analysis 1 ("the task is solved") fails for every task variant. It
     needs β of about 45 or more for a single sample, or a different definition of "solved",
     for example the posterior mean.
  2. **Sampling window.** The window needs more relaxation times at N ≤ 512. A larger β also
     lengthens the prior relaxation time 1/r = β/(N lr λ) in proportion.

  So Q5 of linear-variants-program, "the same SGLD settings as large_data", should be answered
  "no, not β = 10 and this window" if a single sample must solve the task.

## What was run

- **ROOT:** `/ceph/scratch/jlaherty/Projects/FunctionalCellTypes/large_data_exp`. Preset
  `large_data`, `exp_hash` 5f9b829c8fdc (in every `setting.json`).
- **Code:** main 7e37457 plus the plan files, at cc4cc13. `jobs/large_data.sh ROOT --status`
  from this worktree reports 5 done, 0 partial, 0 missing and 0 stale, so the run's hashes
  are those of this code.
- **Preset:** linear Gaussian teacher, K = 3 latents uniform on [0, (1, 0.7, 0.4)]; L = 1,
  φ = id, readout √D/N; SGLD with β = 10, λ = 1, B = 8, float32, lr 1e-4 (step N·lr); 20000
  epochs; samples every 100 epochs from epoch 10000 (S = 101 per chain); ν = α = 2, so P = 2N
  and D = N.
- **SLURM logs:** `tmp/logs/large_data_4187757_{0..4}.{out,err}` in the main checkout. All 5
  tasks exited 0 and all `.err` files are empty. There are no warnings, no NaN and no TF32
  message. The run-start step check prints nothing when it passes, and none refused. The logged
  train mse is flat from epoch 1000 to 19000 at every N, at 0.12 to 0.14.
- **Analysis.**
  - The notebook was executed with
    `python notebooks/build_large_data.py ROOT --set 'DEVICE="cuda:0"'`, giving
    `tmp/large_data.ipynb` in this worktree. cuda:0 in torch's numbering is the RTX 4500 Ada.
  - The comparison with the theory is
    `PYTHONPATH=. python scripts/large_data_compare.py ROOT --device cuda:0 --out tmp/large_data_compare --fig-dir docs/results/figures`.
    It printed "NVIDIA RTX 4500 Ada Generation". Its output is `tmp/large_data_compare/`:
    `results.json`, and `tables.md` with every per-observable table.
  - Its theory, `scripts/large_data_theory.py`, is tested on synthetic problems in
    `tests/test_large_data_theory.py` (8 tests).
  - The N = 64 and N = 128 observable caches were written by a first notebook execution that
    ran on the T1000 (cuda:1). That execution was stopped and rerun on the RTX 4500, and the
    rerun reused those two caches. The analysis runs in float64, and the cache docstring says
    the device changes values only at round-off.
- **Caches written into ROOT,** by design of `fct.large_data_view`, one pair per setting and
  nothing else:
  - `linear_teacher/s000{0..4}_N*/analysis/sample_observables.pt`;
  - `linear_teacher/s000{0..4}_N*/analysis/phi_summaries.pt`.

  A file listing before and after (`tmp/root_before.txt`, `tmp/root_after.txt`) shows only
  these 10 files added and no file modified. The chain-mean predictions of the comparison
  script are cached in this worktree's `tmp/`, not in ROOT.

## How the theory is evaluated

For φ = id the posterior over the first layer reduces exactly to a density over the K × K
overlap Q (`latex/notes/large_data_saddle_point.tex`, eq. S-Q, with the readout gain c² = D of
Section 6.6). The density is sampled with 20000 importance-sampling draws from a Wishart
proposal centred on the saddle point; the effective sample size is 19778 to 19965 of 20000.
This keeps the O(1/N) terms that the saddle point alone drops. It uses each width's own
realised Z, W_X and W_Y, and the realised 128 held-out latents.

Given Q, Φ = Z Q Zᵀ exactly and the readout is Gaussian, so every notebook observable except
the loss has a closed form. The loss is not compared.

The single-sample variance term carries the c² that `mse_formula` omits when it is given the
effective ridge (the known caveat). The test
`test_sample_mse_with_a_scaled_readout_carries_c2_in_its_variance_term` shows that the version
without c² is wrong by more than 20 SE.

For the run, each observable is the mean over the 8 chains of each chain's sample mean. Its
SE is taken over chains, because the chains are independent and the samples within a chain are
not. z = (run − theory)/SE. The theory's own Monte Carlo error is included in z, but it is
negligible.

## Numbers per N (from `scripts/large_data_compare.py`)

### Fit to the exact theory

| N | SGLD step | tr Φ / P: run ± SE | theory | prior | λ_max/P: run | theory | max abs z, 15 Φ obs. | train mse: run − theory | z | readout-only Euler excess |
|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 0.0064 | 0.1821 ± 0.0050 | 0.1791 | 0.2425 | 0.1613 | 0.1585 | 0.7 | -0.00038 | -0.3 | +0.00006 |
| 128 | 0.0128 | 0.1542 ± 0.0011 | 0.1531 | 0.1758 | 0.1309 | 0.1300 | 1.3 | +0.00027 | +0.3 | +0.00010 |
| 256 | 0.0256 | 0.1582 ± 0.0005 | 0.1568 | 0.1949 | 0.1390 | 0.1378 | 2.6 | +0.00033 | +1.3 | +0.00020 |
| 512 | 0.0512 | 0.1455 ± 0.0004 | 0.1460 | 0.1737 | 0.1254 | 0.1258 | 1.8 | +0.00061 | +2.8 | +0.00038 |
| 1024 | 0.1024 | 0.1524 ± 0.0002 | 0.1526 | 0.1837 | 0.1308 | 0.1310 | 2.5 | +0.00182 | +11.7 | +0.00079 |

"Prior" is the same statistic under the weight prior: Q Wishart with mean Ω_X/λ. The 15 Φ
observables are:
- tr Φ / P;
- the top 3 eigenvalues of Φ;
- the projections u_kᵀ Φ u_k on the top 3 singular vectors of X;
- the six `phi_summary` statistics.

Every table per observable is in `tmp/large_data_compare/tables.md`. The shrinkage
eigenvalues of A at the theory are:

| N | shrinkage of A |
|---|---|
| 64 | (0.61, 0.12, 0.06) |
| 128 | (0.56, 0.15, 0.05) |
| 256 | (0.58, 0.12, 0.05) |
| 512 | (0.56, 0.13, 0.05) |
| 1024 | (0.57, 0.14, 0.05) |

### Held-out error (128 held-out points; mse against the noise-free teacher)

| N | one sample: run ± SE | theory | posterior mean: run ± SE | theory | z | training-mean baseline | (post. mean − baseline) / SE | zero baseline |
|---|---|---|---|---|---|---|---|---|
| 64 | 0.1261 ± 0.0011 | 0.1262 | 0.0427 ± 0.0010 | 0.0432 | -0.5 | 0.0446 | -1.8 | 0.1685 |
| 128 | 0.1284 ± 0.0008 | 0.1281 | 0.0524 ± 0.0007 | 0.0524 | +0.1 | 0.0473 | +7.1 | 0.1978 |
| 256 | 0.1218 ± 0.0003 | 0.1216 | 0.0459 ± 0.0004 | 0.0463 | -1.0 | 0.0417 | +11.0 | 0.1782 |
| 512 | 0.1283 ± 0.0002 | 0.1277 | 0.0528 ± 0.0002 | 0.0525 | +1.6 | 0.0459 | +45.2 | 0.1873 |
| 1024 | 0.1285 ± 0.0002 | 0.1266 | 0.0492 ± 0.0001 | 0.0490 | +3.1 | 0.0427 | +83.6 | 0.1859 |

The posterior-mean mse is built as follows:
1. Each chain's 101 samples are averaged into a chain-mean prediction.
2. The chain means are averaged.
3. The between-chain variance divided by B is subtracted, which removes the leftover sampling
   noise.
4. The SE is the leave-one-chain-out jackknife.

The estimator is checked on synthetic chains in the tests. In the N → ∞ limit at β = 10:
- one sample scores 0.124;
- the posterior mean scores 0.0485;
- the training-mean baseline is 0.0458.

### Mixing (the notebook's measures, reproduced by the script)

| N | R-hat max (observable) | R-hat ≥ 1.01 | short-chain warned | min multi-chain ESS | τ_int of tr Φ (samples) | prior 1/r (samples) | energy p < 0.05 (thin, points) | low-p pairs per chain | max abs cross-chain z | mean abs initial r (band) |
|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 1.151 (phi_proj[0]) | 10 of 10 | 10 | 42 | 7.91 | 15.62 | 4 of 28 (19, 6) | [0, 2, 0, 1, 2, 2, 1, 0] | 0.88 | 0.31 (±0.76) |
| 128 | 1.077 (loss) | 10 of 10 | 10 | 76 | 4.86 | 7.81 | 3 of 28 (15, 7) | [0, 2, 0, 0, 1, 0, 1, 2] | 0.94 | 0.28 (±0.76) |
| 256 | 1.070 (loss) | 10 of 10 | 8 | 80 | 3.08 | 3.91 | 0 of 28 (9, 12) | [0, 0, 0, 0, 0, 0, 0, 0] | 1.71 | 0.31 (±0.76) |
| 512 | 1.018 (phi_top_eigs[0]) | 8 of 10 | 0 | 328 | 1.73 | 1.95 | 8 of 28 (5, 21) | [0, 2, 1, 3, 3, 3, 1, 3] | 1.65 | 0.31 (±0.76) |
| 1024 | 1.007 (phi_trace) | 0 of 10 | 0 | 621 | 1.26 | 0.98 | 0 of 28 (4, 26) | [0, 0, 0, 0, 0, 0, 0, 0] | 1.60 | 0.33 (±0.76) |

The executed notebook has the full R-hat tables, with the bulk and folded values and the
warnings listed. Its Φ-scaling table (section (e)) gives log-log slopes against N for five
statistics. Every 95% interval contains 0 and excludes ±1/2:

| statistic | slope | 95% interval |
|---|---|---|
| diag_mean | −0.060 | [−0.150, +0.031] |
| diag_std | −0.079 | [−0.200, +0.042] |
| offdiag_std | −0.081 | [−0.202, +0.040] |
| fro_over_P | −0.066 | [−0.175, +0.042] |
| lambda_max_over_P | −0.067 | [−0.178, +0.045] |

## Verdict on each check of the issue

1. **Samples beat the training-mean baseline on held-out data at every N: no.** A single
   sample is about 3 times worse than the baseline at every N. The posterior mean ties the
   baseline at N = 64 (−1.8 SE) and is worse at N ≥ 128 (+7 to +84 SE). Both the sample and the
   posterior-mean errors match the exact theory (|z| ≤ 1.6 for N ≤ 512). The failure is
   therefore predicted, not a sampler failure.

   The variance term (γ/β) Tr A of a single sample is 0.075 to 0.083 by itself. That is larger
   than the whole baseline. The posterior mean's bias term exceeds the baseline because the
   shrinkage of the mean direction, 0.57, is below 1. A constant predictor fits that direction
   exactly.

   Against the zero baseline, the prior's mean output, the samples are 1.3 to 1.5 times
   better. Against the earlier pre-readout local run (sample mse 0.15 against 0.05 for the
   training mean, per the preset description), the sample error moved from 0.15 to 0.13, and Φ
   moved off the prior.
2. **Φ against N agrees with the saddle-point predictions within MC error: yes.**
   - The largest deviation over 75 comparisons is 2.6 SE, at N = 256.
   - The Euler bias on Φ is not visible: −0.1 to +0.3% at N = 1024, within 2.5 SE.
   - Φ is O(1). The slopes are −0.06 to −0.08 with intervals containing 0.
   - The level differs between widths by up to about 20%, through the realised data, and the
     theory tracks it.
3. **Mixing: as expected at N ≤ 256 and at N = 1024; unexpected at N = 512 (see below).** The
   within-chain τ_int of tr Φ is below the prior's 1/r at N ≤ 256 (7.9 against 15.6 samples
   at N = 64). This is the underestimate that the short-chain warnings announce. The energy
   test is defined at every N, even at N = 64, with 6 points per chain: the brief expected it
   to be undefined there. The cross-chain correlation is within 1.71 SE at every N. The initial
   state is forgotten at every N: the mean |r| of 0.28 to 0.33 is inside the ±0.76 band.
4. **float32: nothing pathological.** Every observable of every sample is finite. There is
   no NaN in the logs. The float32 chains reproduce the float64 theory to the precision above.

## Disagreements, each with its size and a candidate cause

1. **Train and held-out mse at N = 1024: +0.0018, which is +11.7 SE (+1.5%), and +0.0019,
   which is +11.3 SE (+1.5%).** At N = 512 the excess is +0.0006 (+2.8 SE). At N ≤ 256 it is
   within 1.3 SE.
   - **Candidate cause: the Euler (finite-step) bias of SGLD.** It grows with the step N·lr,
     and the excess grows roughly 3-fold from N = 512 to N = 1024 while the step doubles.
   - The readout alone accounts for +0.00079 at N = 1024 and +0.00038 at N = 512, about half.
     That estimate takes the readout's exact curvature λ/(β(1 − a_k)) per shrinkage mode, at a
     fixed first layer.
   - The rest is plausibly the stiffer first-layer and coupled modes. The preset description
     measures step·λ_max ≈ 0.09 for the full loss Hessian at N = 1024, which is stiffer than
     any readout mode.
   - This is consistent with the 5 to 6% bias the PI accepted for the stiffest mode, diluted in
     the mse. It is not proven: the full-Hessian Euler correction was not computed.
2. **Posterior-mean held-out mse at N = 1024: +0.0002, which is +3.1 SE (+0.4%).** The
   candidate cause is the same step bias acting on E[A]. A second candidate is the jackknife SE
   from 8 chains, which may itself be underestimated.
3. **Φ at N = 256: +2.1 to +2.6 SE (+0.8 to +1.1%) on 9 of the 15 observables.** These
   observables are almost the same quantity, so this is one about 2.5 SE deviation rather than
   nine. Across 5 widths, one such deviation is not significant. The candidate cause is that the
   SE over 8 chains is itself uncertain, with a relative error of about 1/√(2(B − 1)); R-hat of 1.02 there shows that chains still differ. No physics cause
   is suggested: the step bias at N = 256 is too small, and it lowers rather than raises Φ at
   N = 512 and 1024.
4. **Mixing at N = 512, unexpected and unresolved.**
   - R-hat is 1.014 to 1.018 for 8 of the 10 observables, with no short-chain warnings and a
     multi-chain ESS of at least 328.
   - 8 of the 28 energy-test pairs have p < 0.05, where about 1.4 would be expected. The
     rejections are spread over 7 of the 8 chains, so no single deviant chain is responsible.
   - Candidate causes:
     - a slow direction that the within-chain τ_int misses: the Φ observables have τ_int ≈ 1.7
       samples, but a slower component would inflate the between-chain variance;
     - thinning by 5 leaves the 21 points per chain correlated enough for the test to reject
       too often.
   - The between-chain SE used for the theory comparison already contains this spread, and at
     N = 512 the comparison is within 1.8 SE for Φ. So the means are not affected; the mixing
     claims at N = 512 are.

## Things that look wrong in the code or text, not the physics (not fixed here)

- **Notebook section (e) is out of date.** `notebooks/build_large_data.py`, `PHI_TEXT`, says
  "for the posterior no closed form is available in this repository ... the only expectation
  compared with is the brief's: order 1, slope 0". For φ = id the saddle-point note's exact
  K × K theory is available, and this report evaluates it. The notebook could draw the theory
  line.
- **The MIXING_TEXT and the brief say the energy test is undefined at the smallest width.** It
  is defined at N = 64, with thin 19 and exactly 6 points per chain, which is the minimum.
- **`mse_formula` in `latex/notes/scripts/check_large_data_saddle_point.py`** gives the
  single-sample variance as τ_eff/(λN) Tr A when it is given the effective ridge. It must be
  c² τ_eff/(λN) Tr A, which is the known caveat. The test here quantifies it. The note's own
  numbers do not use it with a gain.
- **The orthonormal teacher of linear-variants (tasks i and iii) changes the scale.** The
  `fct.tasks.linear_teacher` docstring says the feature variance falls by about K/D. In the
  extensive regime, with D = N up to 1024, the Ω matrices are then O(1/D) instead of O(1/K),
  which is a different regime from the one validated here. That sub-experiment should rescale
  the orthonormal maps by √(D/K), or the note's regime analysis must be redone for Ω = I/D.

## Figures (committed, `docs/results/figures/`)

- `large_data_theory_vs_N.png`: eight O(1) observables against N. Each panel shows the run
  (±2 SE), the exact theory and the prior.
- `large_data_z_scores.png`: (run − theory)/SE of every compared observable at each N.
- `large_data_test_error.png`: held-out mse of one sample and of the posterior mean, run
  against theory, with the two baselines.
- `large_data_limit_beta.png`: the N → ∞ theory of the mse against β for this teacher, with
  the baselines. A sample crosses the training-mean baseline at β ≈ 45 and the posterior mean
  at β ≈ 10.7.

The notebook's own figures are in `tmp/large_data.ipynb` of the worktree, which is not
committed. They cover the spectra, the loss curves, the predictions, the ACFs, the ESS, the QQ
plots, the cross-chain and initial-state checks, and the Φ scaling.

## Open questions for the PI

1. **What should "the task is solved" mean for the extensive sub-experiment?** If it means a
   single sample beats the training mean, β must be about 45 or more. That makes the prior
   relaxation 4.5 times slower at the same lr, so the sampling window must grow too. If it
   means the posterior mean, β just above the crossing at 10.7 would do. If β = 10 is kept, the notebook
   should state that a sample is expected to be worse than a constant.
2. **Is the N = 512 mixing flag worth a rerun?** One option is a longer window at N = 512, for
   example 40000 epochs. Another is more chains. The theory comparison does not need it.
3. **Is the 1.5% mse bias at N = 1024 acceptable for the linear-variants run?** The
   alternative is to halve lr at N = 1024, which would be expected to halve it.
