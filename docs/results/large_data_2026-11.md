# The `large_data` run (SLURM 4187757): results, November 2026

## Verdict

- **The large-data limit behaves as the theory says, at every N.** The posterior is no longer
  the prior. Φ is O(1), the same at every width, and 12 to 25% below its prior value. The 10
  compared Φ observables (three duplicates dropped, see below) agree with the exact finite-N
  theory for each width's realised data to within 2.6 SE of the 8 chains at every N, and to
  within 2.1% in relative terms. They are all functions of the 3 × 3 overlap Q and carry
  about 2.3 independent quantities per N (participation ratio of their posterior correlation
  matrix), so the 50 rows of the per-N tables are about 12 independent comparisons, not 50.
  The width-to-width zigzag of Φ is reproduced as well: it comes from the realised datasets,
  not from noise in the sampler.
- **The shrinkage of the posterior-mean predictor, measured from the samples, matches the
  theory.** The theory's E[A] has eigenvalues (0.57, 0.14, 0.05) at N = 1024; these are theory
  output, not a fit. Measured from the chain-mean predictions (a least-squares read-out of A on
  the held-out latents), A agrees with E[A] within 1.7 SE at every N, except for the top
  eigenvalue at N = 1024 (−5.7 SE, −0.3%), which is a step bias: at half the step it agrees
  (+0.1 SE, below).
- **The samples still do not beat the training-mean baseline, and the theory says they cannot
  at β = 10.** On the 128 held-out points a single sample has mse 0.122 to 0.129. The
  per-output training-mean baseline is 0.042 to 0.047. The posterior mean (chain-averaged and
  debiased) is 0.043 to 0.053: at the baseline at N = 64 and 7 to 84 SE above it at N ≥ 128.
  Those SEs are over chains, so they are sampler noise only, conditional on this training set
  and these 128 held-out points; they say the run measured its posterior mean precisely, not
  that a new dataset would give the same margin. The population statement comes from the
  N → ∞ theory on the teacher's distribution: at β = 10 one sample scores 0.124 and the
  posterior mean 0.0485, against 0.0458 for the training mean (6% above it). The run matches
  the theory on both numbers. So the "prior, not posterior" problem is cured, but "worse than a
  constant" is not, and that is a property of β = 10 for this teacher, not a fault of the
  sampler. In the limit a sample beats the training-mean baseline only above β = 44.4, the
  posterior mean above β = 10.70. β = 10 is a knife-edge for the posterior mean: 7% below its
  crossing, so the realised data of one width can put it on either side (N = 64: −1.8 SE).
- **More data cannot fix "worse than a constant"; only β (or γ, λ) can.** The loss is N/2 · mse with the
  mse a mean over the P points, and the readout gain is c² = D, so the effective ridge is
  τ_eff = λD/(βc²) = λ/β and the single-sample variance term is c² τ_eff/(λN) Tr A = (γ/β) Tr A,
  γ = D/N. The bias term depends on the data only through the latent moments. Neither term
  depends on P, so at fixed ν, α the mse of a sample and of the posterior mean is the same
  whatever the amount of data; it changes only with β, γ = D/N and λ.
- **The mse excess over theory at N = 1024 is a step bias, linear in the step h = N·lr.** The
  train and held-out mse are 1.5% above the theory there (+11.7 and +11.3 SE). A discriminating
  test (below) shows it is O(h): at N = 1024 and half the step the excess halves (ratio
  0.51 ± 0.07), and the Richardson extrapolation of the two is +0.00003 ± 0.00024 (+0.1 SE), on the theory; at N = 64 run at
  N = 1024's step the excess is +0.00243 ± 0.00022 (+2.0%, +10.9 SE), slightly larger than at
  N = 1024. It is not a uniform rise of the effective temperature: by the review's estimate
  that would raise tr Φ/P by about 1% (about 7 SE at N = 1024), while tr Φ/P is −0.1% (−1.0 SE)
  there. The step does move Φ's subleading modes: the second and third eigenvalues and
  projections rise together by +0.7 to +2.5 SE in all three large-step runs (about 3 to 4 SE
  combined), the leading projection falls slightly, and the trace stays put; at half the
  step all of these are within 0.8 SE. The readout-only Euler model accounts for about 40% of
  the mse excess; the subleading first-layer modes are the natural lead for the rest.
- **Recommendation: lr = 1.25e-5 at N = 1024 (step h = 0.0128), and more generally the same
  step h = N·lr = 0.0128 at every N.** Details and the β = 15 check are in
  [the lr recommendation](#recommendation-on-the-learning-rate).
- **Mixing is good at N = 1024 and doubtful below it.** At N = 1024 every R-hat is below 1.01
  and no energy-test pair rejects. At N ≤ 256, R-hat is 1.02 to 1.15 with the expected
  short-chain warnings. At N = 512, R-hat is 1.014 to 1.018 for 8 of 10 observables with no
  short-chain warning, and 8 of 28 energy-test pairs have p < 0.05. That N = 512 result was not
  expected and is not explained. float32 shows nothing pathological.
- **Fitness as the "extensive" sub-experiment of linear-variants-program: yes as a regime,
  with two conditions.** The readout `sqrt_D_over_N` regime does what it should: O(1) Φ shaped
  by the data, an N-independent saddle point, and an exact theory the run matches. The two
  conditions:
  1. **β.** At β = 10, analysis 1 ("the task is solved") fails for every task variant if a
     single sample must solve it (that needs β above 44.4), and is on a knife-edge for the
     posterior mean. The PI's choice of β = 15 puts the posterior mean clearly below the
     baseline in the limit (0.034 against 0.046) and a single sample still above it (0.097).
  2. **Step and window.** The step should be held fixed in h, not in lr (recommendation
     below), and the window must cover enough relaxation times at small N; a larger β
     lengthens the prior relaxation time 1/r = β/(hλ) in proportion.

## What was run

- **ROOT:** `/ceph/scratch/jlaherty/Projects/FunctionalCellTypes/large_data_exp`. Preset
  `large_data`, `exp_hash` 5f9b829c8fdc (in every `setting.json`).
- **Code:** main 7e37457 plus the plan files, at cc4cc13. `jobs/large_data.sh ROOT --status`
  reports 5 done, 0 partial, 0 missing and 0 stale, so the run's hashes are those of this code.
- **Preset:** linear Gaussian teacher, K = 3 latents uniform on [0, (1, 0.7, 0.4)]; L = 1,
  φ = id, readout √D/N; SGLD with β = 10, λ = 1, B = 8, float32, lr 1e-4 (step h = N·lr); 20000
  epochs; samples every 100 epochs from epoch 10000 (S = 101 per chain); ν = α = 2, so P = 2N
  and D = N.
- **SLURM logs:** `tmp/logs/large_data_4187757_{0..4}.{out,err}` in the main checkout. All 5
  tasks exited 0 and all `.err` files are empty. There are no warnings, no NaN and no TF32
  message. The run-start step check prints nothing when it passes, and none refused. The logged
  train mse is flat from epoch 1000 to 19000 at every N, at 0.12 to 0.14. The N = 1024 task
  took about 4 minutes (its log files were created at 14:17 and last written at 14:21).
- **Analysis.**
  - The notebook was executed with
    `python notebooks/build_large_data.py ROOT --set 'DEVICE="cuda:0"'` in the first round of
    this item (`tmp/large_data.ipynb` of that worktree). cuda:0 in torch's numbering is the RTX
    4500 Ada.
  - The comparison with the theory is
    `PYTHONPATH=. python scripts/large_data_compare.py ROOT --device cuda:0 --out tmp/large_data_compare --fig-dir docs/results/figures`.
    It printed "NVIDIA RTX 4500 Ada Generation". Its output is `tmp/large_data_compare/`:
    `results.json`, and `tables.md` with every per-observable table.
  - Its theory, `scripts/large_data_theory.py`, is tested on synthetic problems in
    `tests/test_large_data_theory.py`; the script's own analysis (chain statistics, the
    comparison rows, the duplicate drop, the effective count, the measured shrinkage) in
    `tests/test_large_data_compare.py`.
  - The step test (below) is `scripts/large_data_step_bias.py`, tested in
    `tests/test_large_data_step_bias.py`.
  - The N = 64 and N = 128 observable caches were written by a first notebook execution that
    ran on the T1000 (cuda:1). That execution was stopped and rerun on the RTX 4500, and the
    rerun reused those two caches. The analysis runs in float64; the review recomputed them on
    the RTX 4500 and they match.
- **Caches written into ROOT,** by design of `fct.large_data_view`, one pair per setting and
  nothing else: `linear_teacher/s000{0..4}_N*/analysis/{sample_observables,phi_summaries}.pt`,
  written by the notebook's first execution. This round's comparison wrote nothing in ROOT: a
  listing of every file with its size and mtime before and after (`tmp/root_before.txt`,
  `tmp/root_after.txt` of this worktree) is identical. The chain-mean predictions are cached
  in `tmp/large_data_compare/` of the worktree, under a key of the train hash, the sample
  schedule, the held-out set's size and seed, the analysis dtype and a code version.

## How the theory is evaluated

For φ = id the posterior over the first layer reduces exactly to a density over the K × K
overlap Q (`latex/notes/large_data_saddle_point.tex`, eq. S-Q, with the readout gain c² = D of
Section 6.6). The density is sampled with 20000 importance-sampling draws from a Wishart
proposal centred on the saddle point; the effective sample size is 19778 to 19965 of 20000.
This keeps the O(1/N) terms that the saddle point alone drops. It uses each width's own
realised Z, W_X and W_Y, and the realised 128 held-out latents. A test checks that the K × K
exponent at gain c² equals the P × P kernel exponent of the weights scaled by c, for c² = 1, D
and a non-integer value.

Given Q, Φ = Z Q Zᵀ exactly and the readout is Gaussian, so every notebook observable except
the loss has a closed form. The loss is not compared.

The single-sample variance term carries the c² that `mse_formula` omits when it is given the
effective ridge (the known caveat). The test
`test_sample_mse_with_a_scaled_readout_carries_c2_in_its_variance_term` shows that the version
without c² is wrong by more than 20 SE.

For the run, each observable is the mean over the 8 chains of each chain's sample mean. Its
SE is taken over chains, because the chains are independent and the samples within a chain are
not. z = (run − theory)/SE, with the theory's importance-sampling SE added in quadrature (it is
negligible). For the posterior-mean predictor, the theory's SE is the delta-method SE of
f(E[A]) over the importance-sampling draws.

**Which Φ observables are compared.** The notebook's Φ observables are tr Φ/P, the top 3
eigenvalues of Φ, the projections u_kᵀ Φ u_k on the top 3 singular vectors of X, and the six
`phi_summary` statistics, 13 in all. Three duplicate another and are dropped: `diag_mean` is
tr Φ/P, `phi_top_eigs[0]` is P · `lambda_max_over_P`, and `fro_over_P` equals
`lambda_max_over_P` to within 1% because Φ is nearly rank one. That leaves 10 per N. They are
still strongly correlated (u_kᵀ Φ u_k is close to the k-th eigenvalue, the summaries all scale
with the top eigenvalue); the participation ratio of their correlation matrix over the
posterior of Q is 2.3 to 2.4 at every N.

## Numbers per N (from `scripts/large_data_compare.py`)

### Fit to the exact theory

| N | step h | tr Φ / P: run ± SE | theory | prior | λ_max/P: run | theory | max abs z, 10 Φ obs. (effective number) | train mse: run − theory ± SE (z) | held-out mse: run − theory ± SE (z) | readout-only Euler excess |
|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 0.0064 | 0.1821 ± 0.0050 | 0.1791 | 0.2425 | 0.1613 | 0.1585 | 0.7 (2.3) | -0.00038 ± 0.00110 (-0.3) | -0.00015 ± 0.00108 (-0.1) | +0.00006 |
| 128 | 0.0128 | 0.1542 ± 0.0011 | 0.1531 | 0.1758 | 0.1309 | 0.1300 | 1.3 (2.4) | +0.00027 ± 0.00084 (+0.3) | +0.00028 ± 0.00080 (+0.4) | +0.00010 |
| 256 | 0.0256 | 0.1582 ± 0.0005 | 0.1568 | 0.1949 | 0.1390 | 0.1378 | 2.6 (2.3) | +0.00033 ± 0.00027 (+1.3) | +0.00027 ± 0.00028 (+1.0) | +0.00020 |
| 512 | 0.0512 | 0.1455 ± 0.0004 | 0.1460 | 0.1737 | 0.1254 | 0.1258 | 1.8 (2.3) | +0.00061 ± 0.00021 (+2.8) | +0.00060 ± 0.00022 (+2.8) | +0.00038 |
| 1024 | 0.1024 | 0.1524 ± 0.0002 | 0.1526 | 0.1837 | 0.1308 | 0.1310 | 2.5 (2.3) | +0.00182 ± 0.00016 (+11.7) | +0.00185 ± 0.00016 (+11.3) | +0.00079 |

"Prior" is the same statistic under the weight prior: Q Wishart with mean Ω_X/λ. Every table
per observable is in `tmp/large_data_compare/tables.md`.

### Held-out error (128 held-out points; mse against the noise-free teacher)

| N | one sample: run ± SE | theory | of which the variance term | posterior mean: run ± SE | theory ± IS SE | z | training-mean baseline | (post. mean − baseline) / SE | zero baseline |
|---|---|---|---|---|---|---|---|---|---|
| 64 | 0.1261 ± 0.0011 | 0.1262 | 0.0827 | 0.0427 ± 0.0010 | 0.0432 ± 3.3e-05 | -0.5 | 0.0446 | -1.8 | 0.1685 |
| 128 | 0.1284 ± 0.0008 | 0.1281 | 0.0755 | 0.0524 ± 0.0007 | 0.0524 ± 2.9e-05 | +0.1 | 0.0473 | +7.1 | 0.1978 |
| 256 | 0.1218 ± 0.0003 | 0.1216 | 0.0752 | 0.0459 ± 0.0004 | 0.0463 ± 1.8e-05 | -1.0 | 0.0417 | +11.0 | 0.1782 |
| 512 | 0.1283 ± 0.0002 | 0.1277 | 0.0751 | 0.0528 ± 0.0002 | 0.0525 ± 1.4e-05 | +1.6 | 0.0459 | +45.2 | 0.1873 |
| 1024 | 0.1285 ± 0.0002 | 0.1266 | 0.0777 | 0.0492 ± 0.0001 | 0.0490 ± 9.9e-06 | +3.0 | 0.0427 | +83.6 | 0.1859 |

The variance term here is that of the held-out latents; on the training latents it is
(γ/β) Tr A = 0.074 to 0.079. The posterior-mean mse is built as follows:
1. Each chain's 101 samples are averaged into a chain-mean prediction.
2. The chain means are averaged.
3. The between-chain variance divided by B is subtracted, which removes the leftover sampling
   noise.
4. The SE is the leave-one-chain-out jackknife: sampler noise only, conditional on the
   training set and the 128 held-out points (see the verdict).

In the N → ∞ limit at β = 10, on the teacher's distribution: one sample 0.124, the posterior
mean 0.0485, the training-mean baseline 0.0458.

### Shrinkage of the posterior-mean predictor

The posterior mean predicts W_Y E[A]ᵀ z. The script fits the chain-averaged predictions on the
held-out latents by least squares, M = W_Y Aᵀ, and reads A off with W_Y's pseudo-inverse; the
SE is the leave-one-chain-out jackknife.

| N | eigenvalues of A, measured (± jackknife SE) | eigenvalues of E[A], theory (± IS SE) | z |
|---|---|---|---|
| 64 | 0.6130 ± 1.1e-02, 0.1202 ± 1.5e-02, 0.0773 ± 1.9e-02 | 0.6075 ± 2.9e-04, 0.1226 ± 1.4e-04, 0.0623 ± 7.3e-05 | +0.5, -0.2, +0.8 |
| 128 | 0.5635 ± 3.6e-03, 0.1386 ± 9.1e-03, 0.0438 ± 6.7e-03 | 0.5626 ± 1.9e-04, 0.1499 ± 1.1e-04, 0.0517 ± 4.4e-05 | +0.2, -1.2, -1.2 |
| 256 | 0.5809 ± 2.2e-03, 0.1233 ± 4.3e-03, 0.0458 ± 3.3e-03 | 0.5782 ± 1.4e-04, 0.1229 ± 6.8e-05, 0.0479 ± 2.9e-05 | +1.2, +0.1, -0.6 |
| 512 | 0.5551 ± 1.4e-03, 0.1319 ± 2.2e-03, 0.0477 ± 1.4e-03 | 0.5565 ± 9.8e-05, 0.1333 ± 5.1e-05, 0.0462 ± 2.0e-05 | -1.1, -0.7, +1.1 |
| 1024 | 0.5649 ± 3.3e-04, 0.1394 ± 1.2e-03, 0.0532 ± 1.1e-03 | 0.5668 ± 6.9e-05, 0.1391 ± 3.8e-05, 0.0514 ± 1.5e-05 | -5.7, +0.2, +1.7 |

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

## The step test: is the mse excess an O(h) step bias?

All runs below were trained locally on the RTX 4500 into this worktree's `tmp/step_test/`
(never into ROOT), with the `large_data` preset, B = 8, the same data seeds (so the same
realised data and theory as the PI's run at that N), and a single N:

```
python -m fct exp init tmp/step_test/<name> --preset large_data --axis 'net.N=[<N>]' --set lr=<lr> \
    --set n_epochs=<E> --set sample_start=<S0> --set sample_int=<dS> [--set beta=15]
python -m fct exp run tmp/step_test/<name> --stage train
python scripts/large_data_compare.py tmp/step_test/<name> --device cuda:0 --no-limit \
    --out tmp/step_test/compare_<name>
python scripts/large_data_step_bias.py tmp/large_data_compare/results.json \
    tmp/step_test/compare_*/results.json --target-bias 1.6e-4
```

| name | N | β | lr | step h | epochs (burn-in, sample spacing) | samples per chain | prior 1/r (epochs) |
|---|---|---|---|---|---|---|---|
| b10_N1024_h0.0512 | 1024 | 10 | 5e-5 | 0.0512 | 12000 (4000, 100) | 81 | 195 |
| b10_N64_h0.1024 | 64 | 10 | 1.6e-3 | 0.1024 | 44000 (4000, 50) | 801 | 98 |
| b15_h0.1024 | 1024 | 15 | 1e-4 | 0.1024 | 10000 (2000, 100) | 81 | 146 |
| b15_h0.0512 | 1024 | 15 | 5e-5 | 0.0512 | 20000 (4000, 200) | 81 | 293 |

The windows are short but ample for the mse: they cover 41 to 408 prior relaxation times
after a burn-in of at least 13, and the integrated autocorrelation time of tr Φ is 1.3 to 1.8
samples (from the comparison's mixing table). They are not clean mixing runs: the N = 1024,
β = 10 run at h/2 has R-hat up to 1.016, 4 of 10 R-hats ≥ 1.01 and 3 short-chain warnings.
The between-chain SEs used here stay valid under such flags, since they are taken over
independent chains whatever the within-chain correlation.

**The mse excess over the exact theory against the step** (train mse; the held-out mse
behaves the same, see `tmp/step_test/step_bias.md`):

| N | β | step h | run − theory ± SE | z | rel. | (run − theory)/h |
|---|---|---|---|---|---|---|
| 64 | 10 | 0.0064 (PI's run) | −0.00038 ± 0.00110 | −0.3 | −0.31% | — |
| 64 | 10 | 0.1024 | +0.00243 ± 0.00022 | +10.9 | +2.02% | 0.024 ± 0.002 |
| 512 | 10 | 0.0512 (PI's run) | +0.00061 ± 0.00021 | +2.8 | +0.49% | 0.012 ± 0.004 |
| 1024 | 10 | 0.0512 | +0.00092 ± 0.00009 | +10.3 | +0.74% | 0.018 ± 0.002 |
| 1024 | 10 | 0.1024 (PI's run) | +0.00182 ± 0.00016 | +11.7 | +1.47% | 0.018 ± 0.002 |
| 1024 | 15 | 0.0512 | +0.00042 ± 0.00012 | +3.5 | +0.44% | 0.008 ± 0.002 |
| 1024 | 15 | 0.1024 | +0.00131 ± 0.00010 | +12.5 | +1.36% | 0.013 ± 0.001 |

| N | β | ratio excess(h/2) : excess(h) | Richardson 2 m(h/2) − m(h) − theory | step at which the bias is 0.00016 (one SE of the PI's N = 1024 mse), from the h/2 run |
|---|---|---|---|---|
| 1024 | 10 | 0.51 ± 0.07 | +0.00003 ± 0.00024 (+0.1 SE) | 0.0089 |
| 1024 | 15 | 0.32 ± 0.09 | −0.00047 ± 0.00026 (−1.8 SE) | 0.0195 |

What this shows:

- **At β = 10 the excess is O(h).** Halving the step halves it (0.51 ± 0.07, the O(h)
  prediction is 0.5), and the Richardson combination, which removes an O(h) bias, lands on the
  theory. The bias per unit step is the same at N = 1024 at both steps (0.0180 ± 0.0018 at
  h/2) and 0.0237 ± 0.0022 at N = 64, a 2.0 SE difference; N = 512 gives 0.012 ± 0.004. So the
  excess is mostly a function of h, with any N dependence within about a factor 1.3. That is
  why it appeared to grow with N in the PI's run, where h = N · 1e-4 grows with N.
- **It is not a uniform temperature shift, but the step does move Φ's subleading modes.**
  tr Φ/P stays on the theory (−0.1 SE at N = 64 with the large step, −1.0 SE at N = 1024,
  −1.4 SE at β = 15). The second and third eigenvalues and projections shift up together in
  all three large-step runs, and are back within 0.8 SE at h/2:

  | run (step h) | phi_top_eigs[1] | phi_top_eigs[2] | phi_proj[1] | phi_proj[2] | phi_proj[0] |
  |---|---|---|---|---|---|
  | N = 1024, β = 10 (0.1024, PI's run) | +2.1 | +2.4 | +2.1 | +2.5 | −1.3 |
  | N = 64, β = 10 (0.1024) | +2.0 | +1.2 | +1.9 | +1.3 | −0.2 |
  | N = 1024, β = 15 (0.1024) | +0.7 | +1.6 | +0.7 | +1.6 | −1.5 |
  | N = 1024, β = 10 (0.0512) | +0.7 | +0.3 | +0.7 | +0.3 | −0.5 |
  | N = 1024, β = 15 (0.0512) | +0.2 | −0.8 | +0.2 | −0.7 | −1.1 |

  (z = (run − theory)/SE.) The four columns are nearly two quantities (eigenvalue and
  projection of the same mode), so this is a step effect on the subleading modes of roughly
  3 to 4 SE combined, with the leading projection moving slightly the other way and the trace
  unchanged. It also explains the four +2.1 to +2.5 SE deviations at N = 1024 in the PI's run.
  The readout-only Euler model gives 0.00091 at N = 64 (h = 0.1024) and 0.00039 at N = 1024
  (h = 0.0512), 37% and 42% of the measured mse excess; these subleading first-layer modes are
  the natural lead for the other 60%, whose Euler correction was not computed.
- **The step bias is also what moved the posterior mean and the shrinkage.** At N = 1024 and
  half the step the posterior-mean mse is +0.1 SE from the theory (+3.0 SE at the full step)
  and the top shrinkage eigenvalue +0.1 SE (−5.7 SE at the full step). N = 64 at the large
  step shows the same signature (posterior mean +3.1 SE, shrinkage −2.5 and −2.8 SE).
- **At β = 15 the bias is smaller per unit step; its order is not settled.** The ratio
  0.32 ± 0.09 lies between first order (0.5, 2.0 SE away) and second order (0.25, 0.8 SE
  away), and the Richardson value is −1.8 SE. With 8 chains (7 degrees of freedom per SE) two
  steps cannot tell first from second order here. The coefficient per unit step is
  0.008 ± 0.002 from the h/2 run and 0.013 ± 0.001 from the full step, about 0.012 weighted by
  precision.

## Recommendation on the learning rate

**Use lr = 1.25e-5 at N = 1024, i.e. step h = N·lr = 0.0128, and hold the step h, not lr,
fixed across N at h = 0.0128** (lr = 2e-4 at N = 64, 1e-4 at N = 128, 5e-5 at 256, 2.5e-5 at
512, 1.25e-5 at 1024).

- **Bias at β = 15, the next study's β:** about 0.0001 to 0.00016 in mse at N = 1024
  (0.008 to 0.012 per unit step × 0.0128; about 0.1 to 0.15%), that is ≲ 1 SE (0.00016) of a
  window like the PI's at N = 1024. Two steps and 8 chains do not bound it more firmly.
- **At β = 10** the same step gives about 0.018 × 0.0128 ≈ 0.00023 at N = 1024 (0.18%, about
  1.4 SE) and about 0.024 × 0.0128 ≈ 0.0003 at N = 64. One SE at N = 1024 would need
  h = 0.009. So the recommendation does not change at β = 15, where the bias is about one SE
  or less, and is marginal at β = 10.
- **Why the same h at every N.** The bias depends mostly on h, with any N dependence within
  about a factor 1.3 (above). With fixed lr it
  grows like N and looks like a width effect. Fixed h makes it the same at every width.
  The prior relaxation time 1/r = β/(hλ) in epochs is then the same at every N too. Small N
  gets a larger lr than now (2e-4 instead of 1e-4 at N = 64), so it relaxes twice as fast
  per epoch, which helps where the PI's run mixed worst. The run-start step check at
  N = 64 is then h·λ_max ≈ 0.0128 × 1.2 = 0.015, far from its limit of 1 (λ_max quoted from
  the preset description).
- **Window: about 100 prior relaxation times.** The PI's N = 512 run, at 51 relaxation
  times, had the unexplained mixing flags; clean mixing came at about 100, at N = 1024. At
  β = 15 and h = 0.0128, 1/r = β/(hλ) = 1170 epochs, so 100 relaxation times after a burn-in
  of 10 is about 130000 epochs. To keep about 100 samples per chain, sample every about 1200
  epochs.
- **Cost.** At 0.0178 s per epoch at N = 1024 on the RTX 4500 (quoted from
  `jobs/large_data.sh`, line 20) that is about 40 minutes per N = 1024 task, inside the job's
  1 h limit. The estimate is conservative: the PI's N = 1024 task ran 20000 epochs in about
  4 minutes, about 0.012 s per epoch, which gives about 26 minutes. The slowest eligible card
  is about 3.5 times slower (quoted from `jobs/large_data.sh`, line 29), about 2.3 hours, so
  there the task would need checkpoint resumes (`exp run` resumes from the latest one).
- **A check worth keeping in the next study:** one N = 1024 setting run at h and h/2. The
  Richardson combination then removes the remaining bias and confirms its order, at the cost
  of one extra task.

## Verdict on each check of the issue

1. **Samples beat the training-mean baseline on held-out data at every N: no.** A single
   sample is about 3 times worse than the baseline at every N. The posterior mean ties the
   baseline at N = 64 (−1.8 SE) and is worse at N ≥ 128 (+7 to +84 SE, sampler noise only,
   conditional on the 128 held-out points). The posterior-mean error matches the exact theory
   (|z| ≤ 1.6 for N ≤ 512). The single-sample error matches it within 1.3 SE for N ≤ 256 and
   is above it by +2.8 SE at N = 512 and +11.3 SE at N = 1024, by 0.5% and 1.5%: the step bias
   of Disagreement 1, far too small to change the comparison with the baseline. The failure is
   therefore predicted, not a sampler failure.

   The variance term of a single sample on the held-out points is 0.075 to 0.083 by itself
   (on the training points it is (γ/β) Tr A = 0.074 to 0.079). That is larger than the whole
   baseline. The posterior mean's error exceeds the baseline because the shrinkage of the
   leading direction, 0.57, is well below 1, while a constant predictor fits the latents' mean
   exactly.

   Against the zero baseline, the prior's mean output, the samples are 1.3 to 1.5 times
   better. The preset description quotes the earlier local run with the 1/N readout at sample
   mse 0.15 against 0.05 for the training mean (quoted, not recomputed here); against that the
   sample error moved from 0.15 to 0.13, and Φ moved off the prior.
2. **Φ against N agrees with the saddle-point predictions within MC error: yes.**
   - The largest deviation is 2.6 SE, at N = 256, over 50 table rows that carry about 12
     independent quantities (2.3 per N).
   - tr Φ/P shows no step bias: −0.1% (−1.0 SE) at N = 1024 and −0.4% (−1.4 SE) at N = 512,
     and on the theory at N = 64 run at N = 1024's step. The subleading modes do move with the
     step (+2.1 to +2.5 SE on the second and third eigenvalues and projections at N = 1024;
     see the step test).
   - Φ is O(1). The slopes are −0.06 to −0.08 with intervals containing 0.
   - The level differs between widths by up to about 20%, through the realised data, and the
     theory tracks it.
3. **Mixing: as expected at N ≤ 256 and at N = 1024; unexpected at N = 512 (see below).** The
   within-chain τ_int of tr Φ is below the prior's 1/r at N ≤ 256 (7.9 against 15.6 samples
   at N = 64). This is the underestimate that the short-chain warnings announce. The energy
   test is defined at every N, even at N = 64, with 6 points per chain: the brief expected it
   to be undefined there. The cross-chain correlation is within 1.71 SE at every N. The initial
   state is forgotten at every N: the mean |r| of 0.28 to 0.33 is inside the ±0.76 band.
4. **The expected Euler bias.** The issue expected "about 5-6% at N = 1024" (the PI's figure
   for the stiffest mode's variance, from the preset description). What the run shows is a
   +1.5% excess of the mse at N = 1024, an upward shift of Φ's subleading modes there of
   about 2 SE per observable, and no change in tr Φ/P; the step test shows the mse excess is
   O(h) at β = 10.
5. **float32: nothing pathological.** Every observable of every sample is finite. There is
   no NaN in the logs. The float32 chains reproduce the float64 theory to the precision above.

## Disagreements, each with its size and a candidate cause

1. **Train and held-out mse at N = 1024: +0.0018, which is +11.7 SE (+1.5%), and +0.0019,
   which is +11.3 SE (+1.5%).** At N = 512 the excess is +0.0006 (+2.8 SE). At N ≤ 256 it is
   within 1.3 SE.
   - **Cause: the SGLD step, at first order in h at β = 10** — established by the step test
     above, not by the size of the excess alone. A uniform shift of the effective temperature
     is ruled out by tr Φ/P (see the verdict).
   - **Not explained: which modes carry it.** The readout-only Euler model (each readout mode
     along shrinkage eigenvalue a_k has curvature λ/(β(1 − a_k)) at a fixed first layer)
     predicts +0.00079 at N = 1024, about 40% of the excess. The rest must come from
     first-layer or coupled modes; the subleading modes of Φ, which the step moves (step
     test), are the natural lead. Their Euler correction was not computed. The preset description quotes h·λ_max ≈ 0.09 for the full loss Hessian at
     N = 1024 (quoted, not measured here), stiffer than any readout mode, and a 5 to 6%
     variance inflation of that stiffest mode (the PI's figure, quoted); the mse excess is that
     inflation diluted over the modes the mse sees.
2. **Posterior-mean held-out mse at N = 1024: +0.0002, which is +3.0 SE (+0.4%); top shrinkage
   eigenvalue at N = 1024: −5.7 SE (−0.3%).** Both go away at half the step (step test), so
   both are the same step bias, acting on E[A].
3. **Φ at N = 256: +2.1 to +2.6 SE (+0.8 to +1.1%) on 6 of the 10 observables.** These
   observables are almost the same quantity, so this is one deviation of about 2.5 SE rather
   than six. Across about 12 independent comparisons, one such deviation is not significant.
   The candidate cause is that the SE over 8 chains is itself uncertain, with a relative error
   of about 1/√(2(B − 1)) ≈ 27%; R-hat of 1.02 there shows that chains still differ. The step
   bias is not a likely cause: at N = 256 (h = 0.0256) it is a quarter of its N = 1024 size,
   and it leaves tr Φ/P and the leading mode unchanged, where N = 256 deviates in both.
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
- **The theory scripts reach into `latex/notes/scripts` through `sys.path`.** The shared
  functions belong in `fct` (follow-up in the issue).
- **The orthonormal teacher of linear-variants (tasks i and iii) changes the scale.**
  `linear_teacher` in `fct/tasks.py` (lines 111 to 131; its docstring and the
  `_orthonormal_columns` call) replaces each map by an orthonormal basis, which lowers the
  variance of each feature by about K/D. In the extensive regime, with D = N up to 1024, the
  Ω matrices are then O(1/D) instead of O(1/K), which is a different regime from the one
  validated here. That sub-experiment should rescale the orthonormal maps by √(D/K), or the
  note's regime analysis must be redone for Ω = I/D.

## Figures (committed, `docs/results/figures/`)

- `large_data_theory_vs_N.png`: seven O(1) observables against N. Each panel shows the run
  (±2 SE), the exact theory and the prior.
- `large_data_z_scores.png`: (run − theory)/SE of every compared observable at each N
  (duplicates dropped).
- `large_data_test_error.png`: held-out mse of one sample and of the posterior mean, run
  against theory, with the two baselines.
- `large_data_limit_beta.png`: the N → ∞ theory of the mse against β for this teacher, with
  the baselines. A sample crosses the training-mean baseline at β = 44.4 and the posterior mean
  at β = 10.70 (root-found on the limit curves, not read off a grid).

The notebook's own figures are in the executed notebook of the first round, not committed.
They cover the spectra, the loss curves, the predictions, the ACFs, the ESS, the QQ plots, the
cross-chain and initial-state checks, and the Φ scaling.

## Open questions for the PI

1. **What should "the task is solved" mean for the extensive sub-experiment?** At the chosen
   β = 15 the posterior mean beats the training mean in the limit (0.034 against 0.046) and a
   single sample does not (0.097); a single sample needs β above 44.4.
2. **Is the N = 512 mixing flag worth a rerun?** One option is a longer window at N = 512, for
   example 40000 epochs. Another is more chains. The theory comparison does not need it.
3. **Do you accept the lr recommendation**, which changes the preset's rule from fixed lr to
   fixed step h = N·lr?
