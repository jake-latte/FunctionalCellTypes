---
type: data-science
complexity: complex
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# An exact Gibbs sampler of the linear network posterior, in the repo

W9 of the spatial linear mean-field program, asked for by the PI. The exact
(Gibbs-sampler) numbers in docs/issues/linear-ring-presets.md and the linear_ring preset
description came from a sampler run off-repo on 2026-11-07, with no seed, chain length, Monte
Carlo error or denominator convention recorded. W6a
(docs/results/ring_meanfield_vs_predicted_2026-11.md) found that the finite-gamma mean field
explains only part of the exact / predicted gap, with a remainder that does not fall like 1/N,
and could not tell fluctuations from an artefact (the denominator convention, about 1.1%, or
Monte Carlo error).

## Criteria
1. A module with pure functions and explicit seeds: the two exact conditional draws; C
   independent chains run in parallel for a burn-in and a number of sweeps; output in the form
   of the spectrum monitor's member spectra, which `fct.linear_ring` consumes.
2. Ground truth first, tests before code:
   - each conditional, with the other layer fixed, matches the analytic Gaussian (a moment test
     with a stated MC tolerance);
   - a tiny model whose posterior moment of the hidden kernel is computed independently, matched
     within MC error;
   - at beta -> 0 the samples follow the prior exactly, so the spectra are the prior spectrum;
   - at N = 512 (linear_ring) the statistics agree with `predicted_spectra` within the recorded
     tolerance.
3. MC error: the integrated autocorrelation time per statistic, and an SE from independent
   chains (the chains are the independent units), for every number.
4. Rerun the smoke-geometry N-scan (beta 10, N = 16 ... 256) and the plan geometry (N 64,
   n 8) at beta 10 and 0.25. Report exact / predicted and exact / mean field with SEs under
   both denominator conventions, and say which reproduces the recorded 0.53 ... 0.94. Record
   every seed, chain count, burn-in, sweep count and run time.
5. Deliver scripts/gibbs_ring_scan.py (CSV and markdown), docs/results/gibbs_ring_scan_2026-11.md
   and the tests.
6. Run the new tests, test_ring_meanfield.py, test_linear_ring.py and ruff.

## Derivation (the module docstring of fct/gibbs.py has it in full)
- The law is exp(-beta L) of the repo loss with L = 1 and phi = id. With a = beta N / (P n) and
  lambda = weight_lambda:
  beta L = (a / 2) |Y - (c / N) H V|^2 + (lambda / 2)(|xi_W|^2 + |xi_V|^2).
  Here H = X W^T / sqrt(m), W = A_h xi_W A_in, V = A_h xi_V A_out and xi is white.
- The square roots A are the populations' `S` (whitened) or `S_floored` (penalty, whose prior
  N(0, M^-1) has the floored kernel). So Cov(vec W) = K^post (x) K^pre / weight_lambda, as
  sampled.
- Xt = X A_in / sqrt(m), K_h = A_h^2. Given xi_V the output is Z = Xt xi_W^T G with
  G = (c / N) K_h xi_V A_out. So xi_W is Gaussian with precision
  lambda I + a (G G^T) (x) (Xt^T Xt) and linear term a G Y^T Xt.
- Given xi_W the output is Z = F xi_V A_out with F^T = J Xt^T and J = (c / N) K_h xi_W. So
  xi_V is Gaussian with precision lambda I + a (J Xt^T Xt J^T) (x) A_out^2 and linear term
  a J Xt^T Y A_out.
- In each precision the N x N factor has rank at most n or m. In the basis of a thin QR of G
  or J (times an r x r eigenbasis) and the fixed eigenbasis of the small factor, the precision
  is diagonal; off that span it is the prior's. So one standard normal draw and a few small
  matrices give an exact draw, with no N x N factorisation.
- The thin QR is CholeskyQR2, with a Householder fallback when it is ill-conditioned: a batched
  Householder QR was 19 of 23 ms of a GPU draw.

## What was built
- `fct/gibbs.py` (new):
  - `GibbsProblem` and `problem_from_config`, which refuses L != 1, phi != id, a rate penalty,
    a non-SGLD optimiser and no spatial prior;
  - `operators`, `prior_state`, `draw_W`, `draw_V`, `sweep`, `effective_weights`, `hidden`;
  - `member_spectra`: `fct.spectrum.mode_spectra`'s (C, K + 1, N) spectra in the monitor's
    frame (`monitor_frame` = `latent_basis(dataset.factors).U`), formed without the (C, P, N)
    activity;
  - `run_chains` returns `GibbsRun`: the per-chain time averages, the chain-mean series per
    sweep and the last sweep's spectra;
  - `chain_estimate`: a statistic of the posterior mean spectrum with its bootstrap SE over
    chains, its integrated autocorrelation time (Geyer, `fct.spectrum.record_sem`) and the SE
    that implies, and a burn-in drift (second half minus first half of the series, in SEs).
- `fct/gibbs_scan.py` (new):
  - the smoke and plan geometries;
  - `formula_s2` (P a^2 (3K + 1) / 12, P a^2 / 12);
  - `theory_spectra` (`predicted_spectra` at a given s^2, with or without targets);
  - `denominators`: predicted (measured or formula s^2), mean field, prior under both
    conventions;
  - `scan_statistic` (the ring statistics, then the q = 0 power of mode 1) and `compare`.
  - `fit_remainder` and `fit_remainder_cuts`: weighted least squares of the remainder against
    candidate forms, each with and without an offset d, at several cuts, with chi^2 and p;
    input validated;
  - `extrapolate` and `design_cov`: a fit's value and SE at a new width, and the covariance a
    planned run would give, to size larger runs.
- `scripts/gibbs_ring_scan.py` writes docs/results/gibbs_ring_scan_2026-11/gibbs_ring_scan.{csv,md}.
  - Each case's chains are cached in cache/gibbs_ring_scan, keyed on config, sizes, seed and
    the source of every fct module the chains depend on.
  - Every case has its own noise seed.
  - The tables include fits at every cut and a projection of what larger widths would resolve.
- Tests: tests/test_gibbs.py (19) and tests/test_gibbs_scan.py (10). No existing module changed.

## Ground-truth tests (tests/test_gibbs.py, tests/test_gibbs_scan.py)
- **Each conditional.** The conditional given the other layer matches the Gaussian read off
  the repo's loss, for both layers and both parametrisations.
  - The mean and covariance come from the Hessian and gradient of beta `compute_loss` on an
    `MLP` with the config's weight penalty and readout gain, so they are not the sampler's
    algebra.
  - Each case runs on two configs: the presets' identities (input and output kernels I,
    gain 1, weight_lambda 1), and a general one with spatial input and output kernels
    (amplitudes 1.7 and 0.6), readout gain sqrt(D_out) = 2 and weight_lambda 2.5. The test
    asserts that the general config's kernels are not diagonal.
  - The test draws 20000 samples, standardises them by the analytic Cholesky factor, and
    checks every mean and second-moment entry within 5.5 SE (SE 1/sqrt(n), sqrt(2/n) on the
    diagonal).
  - Prior draws fail the same test, so it has power.
- **Tiny posterior.** On N = 3, m = n = 1, P = 2, beta 8, E[H^T H] and E[H H^T] match grid
  quadrature within 4 SE. The quadrature integrates out the readout analytically and runs over
  121^3 points of xi_W; it is checked converged against 161^3 points over a wider box, to
  1e-6.
  - The Gibbs side is 4096 chains of 400 sweeps after 100 of burn-in.
  - The prior is more than 20 SE away, so the test has power.
- **beta = 0.** Every (mode, q) of the mean spectrum equals the prior spectrum lambda_q sx2_k
  within 4.5 SE on both parametrisations (256 chains, 200 sweeps). The null row is zero. tau
  of the q = 0..3 power of mode 1 is 1 +- 0.3, and the SE it implies is 0.8-1.25 times the
  SE across chains.
- **The spectra are the monitor's.** `member_spectra` equals `make_spectrum_monitor` on an
  `MLP` holding the same weights (float32 record, rtol 1e-6). It also equals `mode_spectra` of
  the full activity to 1e-10.
- **Large N.** On linear_ring (N 512, 128 chains, 400 sweeps; 10 s on the GPU, 14 s on CPU)
  every primary statistic lies within `budget_se(law, 32)` plus 3 MC SEs of
  `predicted_spectra`. The prior is more than 10 budgets away on R(1)/R(0) of mode 1.
- **Other unit tests.**
  - Reproducibility from the seed.
  - `_thin_qr` at full and deficient rank.
  - `theory_spectra` at the measured s^2 equals `predicted_spectra` exactly.
  - The formula s^2 and its 1.07% effect.
  - `scan_statistic` and `compare`.
  - `fit_remainder`: it recovers known coefficients, rejects a wrong form, and refuses bad
    input (an unknown form, mismatched shapes, an SE that is not positive and finite).
  - `fit_remainder_cuts` finds a known offset; `extrapolate` and `design_cov`.
- **Mutations, all detected.** Each was applied to `fct/gibbs.py` and both test files run (script
  `tmp/mutate.sh`, not committed):

  | mutation | tests failing |
  |---|---|
  | A_in dropped from Xt | 4 |
  | readout scale c^2 / N instead of c / N | 4 |
  | A_out dropped from the readout's linear term b_V | 2 |
  | eigh(A_out) instead of eigh(A_out^2) | 2 |
  | noise correction lambda^{-1/2} scaled by 0.9 | 11 |

  Round 0 also detected a data precision off by 10%, a readout scale off by 3% and a sweep
  that passes 1.05 xi_V to the W draw.
  - **Coverage.** The general config exercises every factor of the derivation that is an
    identity on the presets: A_in, A_out, the gain and lambda.
  - **What is not covered.** An error in the prior's construction itself (`fct.spatial`) is not
    covered by the conditional test, because the sampler and the loss build it the same way.
    The beta = 0 test compares the sampled hidden prior with the theory's lambda_q (the FFT of
    K), a separate computation.

## Results (docs/results/gibbs_ring_scan_2026-11.md; full tables in gibbs_ring_scan_2026-11/)
- **Settings.** Every case ran 1024 chains from the prior, 500 burn-in sweeps and 4000 recorded
  sweeps, on an RTX 4500 Ada in float64.
- **Seeds.** Each case has its own noise seed (scan log2 N, penalty 100 + log2 N, plan 200 and
  201, linear_ring 300) and data seed 0.
- **Scope.** One data realisation per geometry (P = 32 on the smoke geometry); the SEs are
  Monte Carlo errors given those data.

Wall times:

| case | time |
|---|---|
| scan N = 16, 32, 64, 128, 256, 512 | 13, 19, 37, 66, 192, 571 s |
| penalty N = 16, 64 | 12, 30 s |
| plan, beta 10 and 0.25 | 39, 40 s |
| linear_ring | 578 s |

tau is 0.98-4.5 sweeps on every statistic. The SE from tau is 0.91-1.10 of the SE over chains.

Smoke geometry (beta 10), q = 0 power of mode 1:

| N | exact / predicted, measured s^2 | exact / predicted, formula s^2 | recorded | exact / mean field |
|---|---|---|---|---|
| 16 | 0.52806 +- 0.00037 | 0.53361 +- 0.00038 | 0.53 | 0.88377 +- 0.00062 |
| 32 | 0.68462 +- 0.00062 | 0.69203 +- 0.00063 | 0.69 | 0.90201 +- 0.00082 |
| 64 | 0.81460 +- 0.00080 | 0.82343 +- 0.00081 | 0.81 | 0.93508 +- 0.00092 |
| 128 | 0.8967 +- 0.0011 | 0.9065 +- 0.0011 | 0.90 | 0.9607 +- 0.0011 |
| 256 | 0.9450 +- 0.0011 | 0.9553 +- 0.0011 | 0.94 | 0.9781 +- 0.0012 |
| 512 | 0.9710 +- 0.0012 | 0.9815 +- 0.0012 | | 0.9878 +- 0.0012 |

- **Convention: the measured s_k^2** (`predicted_spectra` as the repo computes it).
  - Every recorded ratio lies within 0.6 SE of its two-digit rounding interval.
  - The recorded linear_ring table agrees to every digit, except two fourth digits that lie
    0.8 and 1.3 SE beyond their rounding edge.
  - The formula convention misses N = 64 and 256 by 10.4 and 9.1 SE, and predicts a band
    ratio of 28.3 against the recorded 25.6.
- **The remainder** r = 1 - exact / mean field is 0.116, 0.098, 0.065, 0.039, 0.022, 0.012
  (SE 0.0006-0.0012).
  - It is not an artefact: the convention is settled, the MC error is small against it, and
    both sides are checked exact.
  - An offset of 0.01 or more is excluded: every fitting form, at every cut, keeps d below
    0.0035 +- 0.0015.
  - Smaller offsets, -0.009 to +0.0065 within 2 SE, are not excluded, and the sign of d
    depends on the form and the cut.
  - Pure 1/N is excluded on N >= 64 (p = 5e-13) and marginal on N >= 128 (p = 0.05);
    1/sqrt(N) is excluded at every cut.
  - Two hypotheses, neither tested:
    - (H1) it vanishes as a fluctuation correction around the finite-P saddle point, O(1/N)
      with coefficients large at P = 32;
    - (H2) an offset of a few 1e-3 survives, which would mean something is missing from the
      action.
- **The plan geometry** (N 64, P 256, n 8):
  - beta 10: exact / predicted 0.57255 +- 0.00059 (recorded 0.57), exact / mean field
    0.87916 +- 0.00091.
  - beta 0.25: exact / prior 0.96995 +- 0.00067, against predicted / prior 1.0081. The sign is
    wrong in the theory, as recorded, but the miss is 3.8% of the prediction (4.1% under the
    formula), not "about 5%". The mean field accounts for all of it: exact / mean field
    1.0008 +- 0.0007, and within 0.01% on every other statistic.
- **linear_ring:** every primary statistic is 0.49-0.78 budgets below `predicted_spectra` (the
  band ratio +0.10), the recorded "0.1 to 0.8 SE". The MC error is under 0.006 budget.

## What was run (round 1)
- `pytest tests/test_gibbs.py`: 19 passed; `pytest tests/test_gibbs_scan.py`: 10 passed.
- `pytest tests/test_ring_meanfield.py tests/test_linear_ring.py`: 36 passed.
- `ruff check .`, and `ruff format --check` on the new files: clean.
- `tmp/mutate.sh`: all five mutations detected (table above).
- The full suite was not run: no existing module changed (fct/exp.py and fct/meanfield.py
  untouched).
- `python scripts/gibbs_ring_scan.py`: every case rerun with the new seeds and cache key, about
  27 min of GPU time. Outputs regenerated and committed.

## Unresolved
- **Whether the remainder vanishes (H1) or leaves an offset of a few 1e-3 (H2), and its form.**
  - The projection in the results note sizes the run that would settle both: N = 1024 with
    16384 chains, about 10 GPU hours (an upper bound).
  - It would separate (a + b ln N)/N from a/N + b/N^2 at 2.4-6 sigma, and give SE(d)
    0.0005-0.0009.
  - With 4096 chains the separation is only about 1.6-3.4 sigma.
  - The SLURM command is in the note; it was not submitted.
- **The data dependence.** Only one data seed and P = 32 were run on the smoke geometry.
- **Whether H1's fluctuation correction is the mechanism.** Testing it needs the Gaussian
  fluctuations around the finite-P saddle point, which no module computes.
- **The plan's "about 5%" at beta 0.25.** The plan does not say which statistic it is. The exact
  q = 0 power misses the prediction by 3.8% (formula 4.1%) and lies 3.0% below the prior.

## Review rounds
- **Round 1** (review of c8fa0a7: the sampler is correct; fix first, on the claims and the
  tests).
  - **Claims.** "Vanishes with N" and "offset disfavoured, p = 0.002" rested on one form and a
    cut chosen after seeing the data.
    - The fits are now made at every cut (N >= 16, 32, 64, 128), each form with and without
      an offset (`fit_remainder_cuts`; `fits_table` only renders).
    - The note and this issue now say that an offset >= 0.01 is excluded and a few 1e-3 is
      not, and state vanishing (H1) and a small offset (H2) as hypotheses.
    - The reviewer's offsets were from the round-0 seeds; the rerun gives the fits above.
  - **Tests.** Four wrong-code mutations survived because every test had A_in = A_out = I,
    c = 1 and lambda = 1. The conditional test now also runs on a general config, and all four
    fail (table above).
  - **The N = 1024 proposal.** It is recomputed from the measured SE growth (1.14 per
    doubling), with the forms' extrapolation SEs. 4096 chains gives 1.6 sigma on N >= 64;
    16384 chains is what separates the forms and bounds an offset. The SLURM command is
    updated.
  - **Cache key.** It now hashes fct/gibbs, spatial, data, tasks, spectrum, model, config
    and exp.
  - **NaN.** The runs table reports a NaN tau, drift or SE ratio explicitly.
  - **Seeds.** Every case has its own noise seed. The whole scan was rerun (old caches
    invalid), so every number above is from independent runs. The rerun moved the remainder
    by at most 1.5 SE.
  - **`fit_remainder`** validates shapes, SEs and the form name.
  - **Scope** (one data realisation, P = 32) is stated in the note and here.
  - **Style.** Docstrings for `gibbs.operators` and every script function; lines wrapped to
    100; the symmetry check's floor named (`sys.float_info.min`).

## Merge (PM, 2026-11-24)
Review: adversarial, by a fresh reviewer. The sampler is correct: the conditionals were re-derived
and checked against an independent dense Gaussian with non-trivial kernels, the MC error handling
is right, and a rerun is bit-identical. Fix first, on:
- the remainder claims (cut-dependent offset fits);
- tests blind to the input/output kernels, the readout gain and λ;
- the N=1024 power.
All were fixed in round 1 (16053fd): fits at four cuts with and without an offset, H1/H2 stated as
hypotheses, general-config conditional tests (all four mutations now fail), a projected run size,
the cache key, NaN handling, independent seeds (the scan was rerun) and docstrings. main 001e1d1 was
merged in (no conflict; only new files); PM reran test_gibbs, test_gibbs_scan and
test_ring_meanfield: 46 passed.
PI direction (2026-11-24): the theory only needs to be correct as N → ∞, so the N=1024 run
(16384 chains, about 10 GPU h) is optional and was not submitted.
