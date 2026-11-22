# The linear-teacher variants, finite and extensive: results, November 2026

Item 5 of `docs/issues/linear-variants-program.md`. The three tasks:
- (i) orthonormal W_X, W_Y with isotropic centred latents;
- (ii) Gaussian W_X, W_Y with isotropic centred latents;
- (iii) orthonormal maps with anisotropic centred latents (half-widths 1, 0.7, 0.4).

Each task is run in two regimes:
- **finite**: P = 256, D = 16, N = 128 to 1024;
- **extensive**: P = 2N, D = N, so γ = 1, with N = 64 to 1024.

Every setting is an SGLD ensemble at β = 15, with B = 8 chains and 101 samples per chain. The
SGLD step is h = N·lr = 0.0128 at every N in both regimes (the presets' description).

## How the numbers were made, and how to read them

- **Sources.** Every number below comes from one of these:
  - `scripts/linear_variants_summary.py --report` on the two committed CSVs;
  - the per-setting tables at the end, the verbatim output of `--report --tables`;
  - `--correlations ROOT` and `--chainwise ROOT CSV`, which read each chain's tr Φ / P from the
    cached sample reductions (read only);
  - a notebook cell, named by its id. The ids are the same in both notebooks.
- **The CSVs** (`docs/results/linear_variants_2026-11/summary_<regime>.csv`) are written by
  `scripts/linear_variants_summary.py NOTEBOOK OUT.csv` from the JSON output of the notebook's
  summary cell (cell-051). So they hold exactly the numbers the notebook shows.
- **Distances.** A distance d between the posterior-mean Φ of the samples and a target is
  debiased on the squared scale, d² = raw² − noise², with a leave-one-chain-out jackknife
  SE(d²).
  - It is reported as sqrt(max(d², 0)) with the interval sqrt(d² ± 2 SE(d²)), clamped at 0.
  - **z = d² / SE(d²)** is the test statistic.
  - Under the null d = 0, with 8 chains, P(z > 2) is 0.68% for the 3 x 3 frame kernel and 0.83%
    for a 64-entry output (`NULL_TAIL_Z2`, measured with 20000 replicates and pinned by
    `test_the_null_tail_of_z_at_eight_chains_is_the_documented_one`). Both are below the normal
    2.3%, because the jackknife overestimates SE(d²) at the null. So z > 2 is at most about a
    1% test for one setting.
  - The trace z (tr Φ / P against the mean field, over its jackknife SE) has no measured null
    tail. With 8 chains it is closer to a t with 7 degrees of freedom than to a normal:
    |t₇| > 2.5 has probability about 4%.
  - **Multiplicity.** 27 settings each have a Φ-distance test, plus a trace and an output test.
    Under the null, a Φ-distance z > 2 somewhere among the 27 has probability 6% (if the tasks
    at each (regime, N) were one test: 9 groups) to 17% (27 independent settings). Counting
    the output tests as well, the chance is higher still. One z > 2 somewhere is therefore not
    unlikely.
- **No two settings are independent replications.** Every setting uses the same network and
  Langevin seeds: chain b is seeded alike at every N and in every task. In the finite regime
  the data are also the same at every N. The per-chain tr Φ / P are correlated
  (`--correlations`). A correlation over 8 chains has an SE of about 0.3 (1/√7 ≈ 0.38 near
  0), so they are quoted to 2 decimals:
  - between tasks at one N: finite 0.73 to 0.99 (12 pairs); extensive 0.01 to 1.00, 8 of 15
    pairs above 0.7;
  - between widths of one task, finite: 0.28 to 0.96 (0.94 to 0.96 between N = 512 and 1024);
  - between widths of one task, extensive (the data change with N): −0.69 to 0.68.

  So a deviation seen "in all three tasks" at one N, or "at every N" of one task, is much
  weaker evidence than as many independent ones. The independent units are the 8 chains:
  `--chainwise` averages each chain's relative trace offset over the widths of a task and
  t-tests the 8 averages (t₇).
- **Reruns.** The notebooks were built with
  `python notebooks/build_linear_variants.py ROOT --out notebooks/linear_variants_<regime>.ipynb --timeout 21600`
  on the CPU, with the default parameters (N_HELD_OUT = 2048, RTOL = 0.1).
  - Both executed notebooks record their ROOT in their parameter cell; the source notebook has
    none.
  - Every sample reduction was a cache hit. A listing of every file in both ROOTs (path, size,
    mtime) before and after the builds is identical.

## Verdict

- **Every task is solved in both regimes, at every N** (27 of 27 settings).
  - The posterior mean's held-out mse is 0.032 to 0.038 (finite) and 0.052 to 0.067
    (extensive). The training-mean baseline is 0.19 to 0.38. The margin is 421 to 2902 SE over
    chains.
  - The test is easy. The latents are centred, so the baseline is the zero predictor, the whole
    variance of y. The posterior mean leaves this fraction of that variance unexplained:

    | regime | (i), (ii) | (iii) |
    |---|---|---|
    | finite | 9.3% to 10.5% | 18.9% to 20.1% |
    | extensive | 15.4% to 19.1% | 27.5% to 29.7% |

  - Single samples also beat the baseline: 0.034 to 0.053 (finite) and 0.130 to 0.189
    (extensive).
- **At every finite N and at extensive N ≥ 128, no deviation from the general mean field is
  detected.**
  - The posterior-mean Φ is 0.13% to 0.68% (raw, relative Frobenius) from the exact saddle
    point. That is the noise of the 8-chain mean: the debiased distance is 0.00% to 0.30%, with
    z from −1.35 to 0.86. No interval excludes 0, and the upper ends are 0.20% to 0.93%.
  - The data moved tr Φ / P 29% to 64% above the prior saddle point.
  - The sizes this rules out are given by the upper ends: below about 1% of ‖Φ‖ here. That is
    "below detection", not "equal".
- **Finite regime, tr Φ / P: no evidence of a bias.**
  - In all 12 finite settings the samples' tr Φ / P is below the mean field's: trace z −1.54 to
    −0.11, an offset of −0.20% to −0.04%. No single setting reaches |z| = 2.
  - The 12 are strongly correlated across N (0.28 to 0.96) and across tasks (0.73 to 0.99), so
    12 of 12 negative is not 12 pieces of evidence.
  - The chain-wise combination over N (`--chainwise`) gives no evidence of a bias:

    | task | mean offset | t₇ | two-sided p |
    |---|---|---|---|
    | (i) | −0.112% | −0.93 | 0.384 |
    | (ii) | −0.150% | −1.24 | 0.255 |
    | (iii) | −0.111% | −0.55 | 0.599 |

- **Extensive N = 64: z > 2 in two correlated tasks (of 27 settings tested), cause untested.**

  | task | debiased distance [interval] | z | share of the learned part | trace z | trace offset |
  |---|---|---|---|---|---|
  | (i) | 1.13% [0.29%, 1.57%] | 2.14 | 3.0% | +2.53 | +0.24% |
  | (ii) | 1.30% [0.51%, 1.76%] | 2.37 | 3.4% | +2.71 | +0.40% |
  | (iii) | 0.97% [0.00%, 1.66%] | 1.06 | 3.0% | +1.28 | +0.28% |

  - Each of (i) and (ii) alone passes a test of at most about 1%. They are not two independent
    detections: their chains are correlated 0.48 at N = 64, and (ii) with (iii) 0.77.
  - These are 2 of the 27 settings tested. Under the null, a z > 2 somewhere has probability
    6% to 17% (above), so the Φ distances alone are weak evidence.
  - The trace z of +2.53 (i) and +2.71 (ii) have a one-sided t₇ p of 0.020 and 0.015.
  - By N = 128 the distance is below detection: z 0.15, 0.23 and −0.02, upper ends 0.90%,
    0.93% and 0.72%.
  - **The trace offset does not shrink from N = 64 to 128.** It goes from +0.24% to +0.34% in
    (i), from +0.40% to +0.34% in (ii), and from +0.28% to +0.10% in (iii). The trace z falls
    (to +1.18, +1.30 and +0.43, one-sided p 0.139, 0.117 and 0.340) because the SE grows: in
    (i) from 0.0003 to 0.0008.
  - Over all five widths, the chain-wise combination of the extensive trace offset
    (`--chainwise`) is +0.131% (t₇ = +2.11, p 0.072) in (i), +0.195% (t₇ = +3.33, p 0.013) in
    (ii) and +0.050% (t₇ = +0.62, p 0.558) in (iii). These are six such tests (three tasks, two
    regimes), and the tasks are correlated. So (ii) is at the edge of significance; it is not a
    detection.
  - Two explanations fit, and neither was tested:
    - the O(1/N) finite-width correction that the saddle point drops. A trace offset that does
      not shrink from N = 64 to 128 does not support it;
    - the SGLD discretisation bias of the step h = 0.0128. The step is the same at every N, but
      it need not act the same at every N.
- **The ansatz equals the general solve in (i) and (iii), and differs in (ii). The samples
  follow the general solve.**
  - (i), (iii): the ansatz is 1.2e-08 to 5.3e-08 (finite) and 8.5e-10 to 8.2e-08 (extensive)
    from the general solve. That is the rounding of the float32 data: the commutator is 3.2e-08
    to 4.6e-08 (finite) and 3.5e-09 to 3.7e-08 (extensive).
  - (ii), finite: the XXᵀ-basis ansatz is 8.33% to 8.82% off, 32% of the learned part. The
    YYᵀ basis is 18.0% to 18.3% off.
  - (ii), extensive: the XXᵀ-basis ansatz is 1.61% to 6.88% off and the YYᵀ basis 2.6% to
    16.0%.
  - The samples sit 8.42% to 9.02% (finite) and 1.58% to 8.01% (extensive) from the XXᵀ
    ansatz, with z 16.9 to 44.7 and 5.4 to 14.8. Their z against the general solve is −0.01 to
    0.86 (finite) and −0.53 to 2.37 (extensive; the 2.37 is N = 64, above). So even at
    extensive N = 1024, where the ansatz is 1.61% off, the samples tell the two apart: 1.58%
    [1.44%, 1.70%], z 12.2.
- **Modularity: the hidden units are not modular, and learning leaves their tuning statistics
  where the prior put them, except one small unexplained effect.**
  - The shuffle-corrected MIR is 0.594 to 0.611 for (i) and (ii), and 0.637 to 0.666 for (iii).
  - The axis alignment is 0.828 to 0.834 (samples) and 0.826 to 0.834 (prior). The value for
    directions isotropic in R³ is 0.8312 ± 0.0001 (cell-013 of each notebook;
    `test_the_alignment_of_isotropic_directions_in_three_dimensions_is_0_831`).
  - The gap between samples and prior in corrected MIR, in units of its SE, is −2.2 to +4.2
    over the 27 settings. The four settings beyond |2| are:
    - finite (iii), N = 512: +0.013 ± 0.004 (+3.3 SE);
    - finite (iii), N = 1024: +0.011 ± 0.003 (+4.2 SE);
    - extensive (iii), N = 128: −0.022 ± 0.010 (−2.2 SE);
    - extensive (iii), N = 256: +0.013 ± 0.006 (+2.0 SE).

    Only the finite (iii) rise at the two largest N stands out. Its cause is not identified.
  - The shuffle chance level (about 0.07, cell-013) is not the right reference. Random linear
    mixtures of three latents score a corrected MIR of 0.60 ± 0.02 at the notebooks' 2048
    held-out points
    (`test_random_linear_mixtures_of_three_isotropic_latents_score_a_corrected_mir_near_0_6`).

## Details by section

### 1. Solved? (cell-011 / 025 / 039; table "1. Solved?" below)

- In the finite regime the data are the same at every N. The single-sample error falls towards
  the posterior mean's as N grows, since the output variance of one sample is O(γ) = O(16/N).
- In the extensive regime γ = 1 at every N, and one sample stays about 3 times worse than the
  posterior mean.
- The posterior mean shrinks its outputs towards 0: the slope of predicted against true is
  visibly below 1 in the scatter panels of cell-025. It was not fitted.

### 5. The general mean field against the samples (cell-019 / 033 / 047; table "5." below)

- The pooled trace of each span of Φ_mf agrees as well (the per-span columns of the cells).
- **Outputs on the training points.** The posterior-mean outputs are 0.4% to 1.7% (finite) and
  3.3% to 5.2% (extensive) from the kernel predictor, raw. The extensive regime has the larger
  output noise of D = N outputs. Debiased, that is 0.0% to 0.9% and 0.0% to 2.1%, with z −1.5
  to 1.4: no deviation is detected.
- **Convergence at γ = 1: every exact solve converged** (cell-007). The presets have L = 1, and
  α = 8.53 to 137 is not small next to Φ, so the slow regime (γ ≈ 1, α ≪ Φ, L ≥ 2) is not met.

  | regime | general solve | each ansatz | Y = 0 reference |
  |---|---|---|---|
  | extensive | 11 to 18 sweeps | 11 to 19 sweeps | converged every time |
  | finite | 29 to 100 sweeps | 29 to 105 sweeps (task (ii) needs the most) | converged every time |

### 6. The ansatz against the general solve (cell-021 / 035 / 049)

- The (i) and (iii) numbers are in the verdict. The commutator is that of the float32 training
  data; with float64 data it is 1e-16, and the tests check that the ansatz then equals the
  general solve to 1e-8.
- Task (ii), extensive, per N:

  | N | commutator | XXᵀ ansatz vs general | samples vs XXᵀ ansatz | z |
  |---|---|---|---|---|
  | 64 | 0.049 | 6.88% | 8.01% [7.45%, 8.53%] | 14.8 |
  | 128 | 0.023 | 6.79% | 7.14% [6.54%, 7.70%] | 12.3 |
  | 256 | 0.011 | 3.28% | 3.55% [3.11%, 3.95%] | 8.5 |
  | 512 | 0.0032 | 2.61% | 2.62% [2.08%, 3.07%] | 5.4 |
  | 1024 | 0.0016 | 1.61% | 1.58% [1.44%, 1.70%] | 12.2 |

- The YYᵀ basis is about twice as far as the XXᵀ basis, as `ansatz-meanfield` found.

### 2. Tuning (cell-013 / 027 / 041; table "2. Tuning" below)

- A unit of a linear network on a linear teacher has rate z · r_i. Its latent direction r_i is
  its whole tuning.
- In (iii) the axis alignment also equals the isotropic value. The anisotropy there is in the
  latents' widths, not in the directions the units read.
- The higher MIR of (iii), samples and prior alike, comes from the MI: a latent with a larger
  width carries more of every unit's rate variance.
- The block contrast of the MI overlaps is 2.70 to 3.50 for samples and prior alike. That is a
  selection effect of sorting units by their preferred latent.
- The rate-overlap matrices show no block structure (last figure of each tuning cell).

### 3. Kernels and eigenvectors (cell-015 / 029 / 043, at N = 1024)

- Every kernel has rank 3: beyond it the eigenvalues are below 1e-15 of the top one. XXᵀ = YYᵀ
  in (i) and (iii).
- The samples' Φ and Φ_mf have the same top eigenvalues. For example:
  - finite (i): 45.94, 38.83, 33.68 against 46.06, 38.78, 33.73;
  - extensive (iii): 184.8, 86.85, 31.27 against 184.9, 87.02, 31.28.
- **What the span comparison shows, and where it says nothing.** Eigenvalues of Φ_mf closer
  than RTOL = 10% form one span and are compared pooled.
  - Where both gaps (K = 3 has two) are above RTOL, every mode is labelled. Each chain's
    labelled eigenvectors then align with Φ_mf's:
    - finite (i), gaps 15.8% and 13.0%: 0.993 or better;
    - extensive (i), N = 64 (gaps 20.3%, 21.3%) and N = 128 (15.2%, 12.3%): 0.986 or better;
    - (iii) everywhere, gaps 51% to 70%: 0.999 or better.
  - Pooling is informative where a span is a strict subspace:
    - extensive (i), N = 256, span {2, 3}: pooled 0.9942, labelled 0.989 and 0.990;
    - extensive (ii), N = 64, span {1, 2}: pooled 0.9953, labelled 0.955 and 0.955;
    - finite (ii), span {2, 3} at every N: pooled 0.9989 to 0.9999, labelled 0.987 to 0.998.

    So inside a near-degenerate span the chains' individual eigenvectors rotate more (labelled
    cosines down to 0.955) than the span does (0.99 or better).
  - Where both gaps are below RTOL, at extensive (i) and (ii), N = 512 and 1024, the span
    is the whole of range Z. The pooled alignment is then 1 by construction and says nothing.
    The labelled cosines there are the only check:
    - (i): 0.807 and 0.797 at N = 512, the clearest sign of chain-specific labels;
    - (i): 0.964 to 0.968 at N = 1024, despite gaps of 2.1% and 1.8%;
    - (ii): 0.969 to 0.997.
- In the isotropic tasks, the latent loadings of the top eigenvectors are mixtures of the
  latents. That is an arbitrary rotation, the same for XXᵀ, Φ and Φ_mf. In (iii) the loadings
  are close to the latent axes.

### 4. The commutator (cell-017 / 031 / 045)

‖[XXᵀ, YYᵀ]‖ / (‖XXᵀ‖ ‖YYᵀ‖) is:
- (i), (iii): float32 rounding, as above.
- (ii), finite: 0.106.
- (ii), extensive: 0.049, 0.023, 0.011, 0.0032 and 0.0016 at N = 64 to 1024. It falls by a
  factor of 2.1, 2.1, 3.4 and 2.0 per doubling of N, as W_XᵀW_X → (D/K) I.
  - Each N is a single realisation of the Gaussian maps (D changes with N), so the factors
    scatter. The 3.4 is one draw, not a trend.

## Things that look wrong or deserve a second look

1. **The ROOTs' exp.json records `meanfield.n_points = 100`.** They were initialised before the
   exact solve took all points by default. Every train hash equals the current preset's, and
   the view solves on all P points whatever n_points says (`setting_meanfield`, tested).
   Anything else that runs `fct exp` solve stages on these ROOTs would solve 100-point subset
   problems.
2. **The "solved" criterion is weak for centred tasks.** The training-mean baseline equals the
   zero predictor. The fraction of variance unexplained, quoted above, is a sharper summary.
3. **Extensive N = 64 deviates by about 1% (z > 2 in two correlated tasks of 27 settings), and
   the extensive trace offset does not shrink from N = 64 to 128.** Finite width and SGLD step
   bias are not separated. Two checks would separate them:
   - a run at smaller h with the same N;
   - the K x K importance-sampling theory of `scripts/large_data_theory.py`.

   Neither was run.
4. **The finite trace is below the mean field's in 12 of 12 settings** (|z| ≤ 1.54). The
   settings are strongly correlated, and the chain-wise combination gives no evidence of a bias
   (p 0.255 to 0.599).
5. **Finite (iii): the corrected MIR rises by 0.011 (+4.2 SE at N = 1024) from prior to
   posterior.** The axis alignment does not move. The rise is small, absent in extensive (iii),
   and its cause is not identified.

## Open questions for the PI

1. Is "posterior mean below the training-mean baseline" still the criterion you want, given that
   with centred latents it is the zero predictor?
2. Should extensive N = 64 be rerun at a smaller SGLD step, or compared with the exact finite-N
   theory, to separate the step bias from the 1/N correction?

## Per-setting tables (output of `--report --tables`)

### 1. Solved?

| regime | task | N | one sample | posterior mean ± SE | training-mean baseline | unexplained | margin (SE) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| finite | (i) | 128 | 0.0531 | 0.0355 ± 0.0004 | 0.344 | 10.3% | 845 |
| finite | (i) | 256 | 0.0423 | 0.0335 ± 0.0002 | 0.344 | 9.7% | 1519 |
| finite | (i) | 512 | 0.0370 | 0.0326 ± 0.0002 | 0.344 | 9.5% | 1684 |
| finite | (i) | 1024 | 0.0343 | 0.0320 ± 0.0001 | 0.344 | 9.3% | 2171 |
| finite | (ii) | 128 | 0.0528 | 0.0352 ± 0.0003 | 0.335 | 10.5% | 943 |
| finite | (ii) | 256 | 0.0421 | 0.0334 ± 0.0002 | 0.335 | 10.0% | 1371 |
| finite | (ii) | 512 | 0.0370 | 0.0325 ± 0.0002 | 0.335 | 9.7% | 1713 |
| finite | (ii) | 1024 | 0.0343 | 0.0321 ± 0.0001 | 0.335 | 9.6% | 2252 |
| finite | (iii) | 128 | 0.0499 | 0.0381 ± 0.0003 | 0.189 | 20.1% | 510 |
| finite | (iii) | 256 | 0.0427 | 0.0368 ± 0.0002 | 0.189 | 19.4% | 849 |
| finite | (iii) | 512 | 0.0392 | 0.0363 ± 0.0002 | 0.189 | 19.1% | 900 |
| finite | (iii) | 1024 | 0.0374 | 0.0359 ± 0.0001 | 0.189 | 18.9% | 1187 |
| extensive | (i) | 64 | 0.1857 | 0.0658 ± 0.0004 | 0.344 | 19.1% | 727 |
| extensive | (i) | 128 | 0.1781 | 0.0604 ± 0.0004 | 0.344 | 17.5% | 735 |
| extensive | (i) | 256 | 0.1752 | 0.0585 ± 0.0002 | 0.343 | 17.1% | 1320 |
| extensive | (i) | 512 | 0.1825 | 0.0621 ± 0.0002 | 0.343 | 18.1% | 1222 |
| extensive | (i) | 1024 | 0.1818 | 0.0617 ± 0.0001 | 0.342 | 18.0% | 2759 |
| extensive | (ii) | 64 | 0.1890 | 0.0588 ± 0.0004 | 0.381 | 15.4% | 793 |
| extensive | (ii) | 128 | 0.1831 | 0.0638 ± 0.0003 | 0.382 | 16.7% | 950 |
| extensive | (ii) | 256 | 0.1746 | 0.0613 ± 0.0002 | 0.331 | 18.5% | 1685 |
| extensive | (ii) | 512 | 0.1860 | 0.0673 ± 0.0002 | 0.365 | 18.4% | 1293 |
| extensive | (ii) | 1024 | 0.1818 | 0.0612 ± 0.0001 | 0.344 | 17.8% | 2902 |
| extensive | (iii) | 64 | 0.1366 | 0.0561 ± 0.0002 | 0.189 | 29.7% | 565 |
| extensive | (iii) | 128 | 0.1307 | 0.0524 ± 0.0003 | 0.189 | 27.7% | 421 |
| extensive | (iii) | 256 | 0.1300 | 0.0517 ± 0.0002 | 0.188 | 27.5% | 727 |
| extensive | (iii) | 512 | 0.1340 | 0.0538 ± 0.0002 | 0.188 | 28.7% | 800 |
| extensive | (iii) | 1024 | 0.1336 | 0.0536 ± 0.0001 | 0.188 | 28.6% | 1571 |

### 5. The general mean field against the samples

| regime | task | N | raw / noise | debiased [d² ± 2 SE], z | of learned | tr Φ / P: samples ± SE vs mean field (z); prior | outputs: debiased [d² ± 2 SE], z |
| --- | --- | --- | --- | --- | --- | --- | --- |
| finite | (i) | 128 | 0.63% / 0.58% | 0.25% [0.00%, 0.74%], z +0.25 | 0.9% | 0.4396 ± 0.0011 vs 0.4400 (-0.27); 0.3165 | 0.9% [0.0%, 1.4%], z +1.19 |
| finite | (i) | 256 | 0.39% / 0.40% | 0.00% [0.00%, 0.35%], z -0.13 | 0.0% | 0.4524 ± 0.0006 vs 0.4531 (-1.29); 0.3295 | 0.3% [0.0%, 0.8%], z +0.32 |
| finite | (i) | 512 | 0.34% / 0.28% | 0.20% [0.00%, 0.41%], z +0.66 | 0.8% | 0.4593 ± 0.0004 vs 0.4598 (-1.19); 0.3361 | 0.3% [0.0%, 0.6%], z +0.44 |
| finite | (i) | 1024 | 0.23% / 0.23% | 0.04% [0.00%, 0.34%], z +0.03 | 0.1% | 0.4627 ± 0.0005 vs 0.4632 (-1.02); 0.3395 | 0.0% [0.0%, 0.4%], z -0.15 |
| finite | (ii) | 128 | 0.60% / 0.57% | 0.19% [0.00%, 0.74%], z +0.14 | 0.7% | 0.4444 ± 0.0012 vs 0.4449 (-0.49); 0.3291 | 0.8% [0.0%, 1.3%], z +1.09 |
| finite | (ii) | 256 | 0.40% / 0.40% | 0.00% [0.00%, 0.39%], z -0.01 | 0.0% | 0.4581 ± 0.0006 vs 0.4589 (-1.45); 0.3429 | 0.2% [0.0%, 0.8%], z +0.13 |
| finite | (ii) | 512 | 0.37% / 0.27% | 0.26% [0.00%, 0.47%], z +0.86 | 1.0% | 0.4653 ± 0.0004 vs 0.4660 (-1.54); 0.3500 | 0.1% [0.0%, 0.5%], z +0.02 |
| finite | (ii) | 1024 | 0.28% / 0.22% | 0.18% [0.00%, 0.44%], z +0.38 | 0.7% | 0.4689 ± 0.0005 vs 0.4696 (-1.45); 0.3536 | 0.0% [0.0%, 0.3%], z -0.33 |
| finite | (iii) | 128 | 0.26% / 0.63% | 0.00% [0.00%, 0.51%], z -1.13 | 0.0% | 0.2315 ± 0.0009 vs 0.2316 (-0.11); 0.1772 | 0.8% [0.0%, 1.3%], z +1.35 |
| finite | (iii) | 256 | 0.34% / 0.43% | 0.00% [0.00%, 0.64%], z -0.28 | 0.0% | 0.2375 ± 0.0005 vs 0.2380 (-0.90); 0.1833 | 0.0% [0.0%, 0.7%], z -0.29 |
| finite | (iii) | 512 | 0.26% / 0.30% | 0.00% [0.00%, 0.42%], z -0.25 | 0.0% | 0.2410 ± 0.0004 vs 0.2412 (-0.77); 0.1865 | 0.2% [0.0%, 0.8%], z +0.23 |
| finite | (iii) | 1024 | 0.16% / 0.21% | 0.00% [0.00%, 0.29%], z -0.38 | 0.0% | 0.2427 ± 0.0003 vs 0.2429 (-0.66); 0.1881 | 0.0% [0.0%, 0.3%], z -0.31 |
| extensive | (i) | 64 | 1.41% / 0.84% | 1.13% [0.29%, 1.57%], z +2.14 | 3.0% | 0.2758 ± 0.0003 vs 0.2752 (+2.53); 0.1757 | 1.9% [0.0%, 3.3%], z +0.99 |
| extensive | (i) | 128 | 0.68% / 0.63% | 0.24% [0.00%, 0.90%], z +0.15 | 0.6% | 0.2854 ± 0.0008 vs 0.2844 (+1.18); 0.1800 | 0.0% [0.0%, 1.9%], z -0.06 |
| extensive | (i) | 256 | 0.40% / 0.47% | 0.00% [0.00%, 0.36%], z -0.60 | 0.0% | 0.2873 ± 0.0004 vs 0.2871 (+0.47); 0.1812 | 0.0% [0.0%, 0.6%], z -1.42 |
| extensive | (i) | 512 | 0.22% / 0.37% | 0.00% [0.00%, 0.27%], z -1.11 | 0.0% | 0.2720 ± 0.0005 vs 0.2719 (+0.35); 0.1754 | 0.0% [0.0%, 1.0%], z -0.86 |
| extensive | (i) | 1024 | 0.18% / 0.22% | 0.00% [0.00%, 0.23%], z -0.48 | 0.0% | 0.2719 ± 0.0002 vs 0.2721 (-0.66); 0.1755 | 0.0% [0.0%, 0.9%], z -0.30 |
| extensive | (ii) | 64 | 1.54% / 0.84% | 1.30% [0.51%, 1.76%], z +2.37 | 3.4% | 0.3269 ± 0.0005 vs 0.3256 (+2.71); 0.2020 | 1.7% [0.0%, 3.0%], z +0.95 |
| extensive | (ii) | 128 | 0.67% / 0.60% | 0.30% [0.00%, 0.93%], z +0.23 | 0.7% | 0.2967 ± 0.0008 vs 0.2957 (+1.30); 0.1802 | 0.0% [0.0%, 1.8%], z -0.19 |
| extensive | (ii) | 256 | 0.44% / 0.45% | 0.00% [0.00%, 0.50%], z -0.09 | 0.0% | 0.2696 ± 0.0004 vs 0.2691 (+1.45); 0.1728 | 0.0% [0.0%, 1.0%], z -0.74 |
| extensive | (ii) | 512 | 0.49% / 0.41% | 0.27% [0.00%, 0.54%], z +0.70 | 0.7% | 0.2664 ± 0.0006 vs 0.2661 (+0.47); 0.1683 | 0.0% [0.0%, 1.2%], z -0.18 |
| extensive | (ii) | 1024 | 0.17% / 0.22% | 0.00% [0.00%, 0.22%], z -0.53 | 0.0% | 0.2747 ± 0.0003 vs 0.2749 (-0.64); 0.1769 | 0.0% [0.0%, 0.9%], z -0.32 |
| extensive | (iii) | 64 | 1.31% / 0.88% | 0.97% [0.00%, 1.66%], z +1.06 | 3.0% | 0.1472 ± 0.0003 vs 0.1468 (+1.28); 0.1073 | 2.1% [0.0%, 3.9%], z +0.76 |
| extensive | (iii) | 128 | 0.46% / 0.47% | 0.00% [0.00%, 0.72%], z -0.02 | 0.0% | 0.1566 ± 0.0004 vs 0.1564 (+0.43); 0.1113 | 0.0% [0.0%, 2.5%], z -0.06 |
| extensive | (iii) | 256 | 0.27% / 0.47% | 0.00% [0.00%, 0.26%], z -1.35 | 0.0% | 0.1550 ± 0.0004 vs 0.1550 (-0.23); 0.1113 | 0.0% [0.0%, 0.9%], z -1.47 |
| extensive | (iii) | 512 | 0.16% / 0.30% | 0.00% [0.00%, 0.24%], z -1.09 | 0.0% | 0.1479 ± 0.0002 vs 0.1479 (-0.04); 0.1078 | 0.0% [0.0%, 1.3%], z -0.97 |
| extensive | (iii) | 1024 | 0.13% / 0.19% | 0.00% [0.00%, 0.20%], z -0.69 | 0.0% | 0.1479 ± 0.0001 vs 0.1480 (-0.72); 0.1078 | 0.1% [0.0%, 1.3%], z +0.02 |

### 2. Tuning

| regime | task | N | MIR corrected: samples / prior | gap (SE) | axis alignment: samples / prior | MI-overlap contrast: samples / prior |
| --- | --- | --- | --- | --- | --- | --- |
| finite | (i) | 128 | 0.609 ± 0.012 / 0.602 ± 0.006 | +0.6 | 0.834 / 0.831 | 2.89 / 2.83 |
| finite | (i) | 256 | 0.611 ± 0.007 / 0.605 ± 0.005 | +0.8 | 0.834 / 0.832 | 2.91 / 2.86 |
| finite | (i) | 512 | 0.606 ± 0.005 / 0.600 ± 0.003 | +1.0 | 0.833 / 0.831 | 2.85 / 2.82 |
| finite | (i) | 1024 | 0.606 ± 0.005 / 0.603 ± 0.002 | +0.4 | 0.832 / 0.832 | 2.85 / 2.84 |
| finite | (ii) | 128 | 0.608 ± 0.011 / 0.605 ± 0.006 | +0.3 | 0.833 / 0.833 | 2.89 / 2.88 |
| finite | (ii) | 256 | 0.610 ± 0.005 / 0.608 ± 0.005 | +0.3 | 0.834 / 0.834 | 2.88 / 2.90 |
| finite | (ii) | 512 | 0.601 ± 0.004 / 0.602 ± 0.003 | -0.0 | 0.831 / 0.831 | 2.80 / 2.84 |
| finite | (ii) | 1024 | 0.604 ± 0.004 / 0.602 ± 0.002 | +0.5 | 0.832 / 0.832 | 2.84 / 2.84 |
| finite | (iii) | 128 | 0.663 ± 0.006 / 0.661 ± 0.008 | +0.2 | 0.833 / 0.831 | 3.43 / 3.39 |
| finite | (iii) | 256 | 0.666 ± 0.004 / 0.655 ± 0.006 | +1.5 | 0.834 / 0.832 | 3.48 / 3.34 |
| finite | (iii) | 512 | 0.665 ± 0.003 / 0.652 ± 0.003 | +3.3 | 0.833 / 0.831 | 3.49 / 3.30 |
| finite | (iii) | 1024 | 0.666 ± 0.002 / 0.655 ± 0.002 | +4.2 | 0.833 / 0.832 | 3.49 / 3.36 |
| extensive | (i) | 64 | 0.594 ± 0.010 / 0.599 ± 0.012 | -0.3 | 0.828 / 0.830 | 2.76 / 2.86 |
| extensive | (i) | 128 | 0.597 ± 0.013 / 0.590 ± 0.007 | +0.5 | 0.830 / 0.826 | 2.81 / 2.70 |
| extensive | (i) | 256 | 0.603 ± 0.006 / 0.601 ± 0.003 | +0.4 | 0.832 / 0.831 | 2.85 / 2.79 |
| extensive | (i) | 512 | 0.603 ± 0.004 / 0.600 ± 0.003 | +0.6 | 0.831 / 0.830 | 2.81 / 2.81 |
| extensive | (i) | 1024 | 0.603 ± 0.003 / 0.603 ± 0.002 | -0.1 | 0.831 / 0.831 | 2.83 / 2.85 |
| extensive | (ii) | 64 | 0.600 ± 0.008 / 0.595 ± 0.010 | +0.4 | 0.830 / 0.828 | 2.76 / 2.85 |
| extensive | (ii) | 128 | 0.598 ± 0.012 / 0.594 ± 0.007 | +0.3 | 0.830 / 0.828 | 2.80 / 2.74 |
| extensive | (ii) | 256 | 0.601 ± 0.005 / 0.600 ± 0.003 | +0.2 | 0.831 / 0.830 | 2.83 / 2.80 |
| extensive | (ii) | 512 | 0.600 ± 0.004 / 0.600 ± 0.003 | +0.1 | 0.830 / 0.830 | 2.80 / 2.81 |
| extensive | (ii) | 1024 | 0.602 ± 0.003 / 0.603 ± 0.002 | -0.2 | 0.831 / 0.831 | 2.83 / 2.85 |
| extensive | (iii) | 64 | 0.654 ± 0.008 / 0.655 ± 0.012 | -0.0 | 0.830 / 0.830 | 3.29 / 3.50 |
| extensive | (iii) | 128 | 0.637 ± 0.006 / 0.659 ± 0.008 | -2.2 | 0.834 / 0.826 | 3.30 / 3.28 |
| extensive | (iii) | 256 | 0.659 ± 0.005 / 0.646 ± 0.004 | +2.0 | 0.832 / 0.831 | 3.34 / 3.28 |
| extensive | (iii) | 512 | 0.652 ± 0.002 / 0.654 ± 0.005 | -0.4 | 0.830 / 0.830 | 3.33 / 3.31 |
| extensive | (iii) | 1024 | 0.651 ± 0.003 / 0.650 ± 0.002 | +0.2 | 0.831 / 0.831 | 3.36 / 3.27 |
