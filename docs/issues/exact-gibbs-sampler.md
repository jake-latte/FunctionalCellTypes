---
type: data-science
complexity: complex
status: in review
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
- `scripts/gibbs_ring_scan.py` writes docs/results/gibbs_ring_scan_2026-11/gibbs_ring_scan.{csv,md}.
  Each case's chains are cached in cache/gibbs_ring_scan, keyed on config, sizes, seed and the
  sampler's source.
- `fit_remainder` (in `fct/gibbs_scan.py`): weighted least squares of the remainder against
  candidate forms, with chi^2 and p.
- Tests: tests/test_gibbs.py (15) and tests/test_gibbs_scan.py (7). No existing module changed.

## Ground-truth tests (tests/test_gibbs.py, tests/test_gibbs_scan.py)
- **Each conditional.** The conditional given the other layer matches the Gaussian read off
  the repo's loss, on both parametrisations and for both layers. The mean and covariance come
  from the Hessian and gradient of beta `compute_loss` on an `MLP` with the config's weight
  penalty, so they are not the sampler's algebra.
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
- **Other unit tests.** Reproducibility from the seed; `_thin_qr` at full and deficient rank;
  `theory_spectra` at the measured s^2 equals `predicted_spectra` exactly; the formula s^2 and
  its 1.07% effect; `scan_statistic`; `compare`; `fit_remainder` recovers known coefficients
  and rejects a wrong form.
- **Mutations.** A data precision off by 10%, a noise scale off by 10%, a readout scale off by
  3%, or a sweep that passes 1.05 x xi_V to the W draw each fail between 1 and 7 tests.

## Results (docs/results/gibbs_ring_scan_2026-11.md; full tables in gibbs_ring_scan_2026-11/)
Every case ran 1024 chains from the prior, 500 burn-in sweeps and 4000 recorded sweeps, noise
seed 0 (1 for the penalty checks) and data seed 0, on an RTX 4500 Ada in float64. Wall times:
| case | time |
|---|---|
| scan N = 16, 32, 64, 128, 256, 512 | 14, 20, 30, 67, 193, 575 s |
| penalty N = 16, 64 | 12, 31 s |
| plan, beta 10 and 0.25 | 40, 40 s |
| linear_ring | 581 s |

tau is 0.95-5.1 sweeps on every statistic. The SE from tau is 0.92-1.11 of the SE over chains.

Smoke geometry (beta 10), q = 0 power of mode 1:

| N | exact / predicted, measured s^2 | exact / predicted, formula s^2 | recorded | exact / mean field |
|---|---|---|---|---|
| 16 | 0.52819 +- 0.00040 | 0.53374 +- 0.00040 | 0.53 | 0.88399 +- 0.00067 |
| 32 | 0.68520 +- 0.00058 | 0.69262 +- 0.00059 | 0.69 | 0.90278 +- 0.00077 |
| 64 | 0.81483 +- 0.00079 | 0.82366 +- 0.00080 | 0.81 | 0.93535 +- 0.00091 |
| 128 | 0.89633 +- 0.00097 | 0.90605 +- 0.00098 | 0.90 | 0.9603 +- 0.0010 |
| 256 | 0.9434 +- 0.0012 | 0.9536 +- 0.0012 | 0.94 | 0.9764 +- 0.0012 |
| 512 | 0.9701 +- 0.0013 | 0.9807 +- 0.0013 | | 0.9870 +- 0.0013 |

- **Convention: the measured s_k^2** (`predicted_spectra` as the repo computes it).
  - It reproduces all five recorded ratios and the recorded linear_ring table to its last
    digit.
  - The formula convention misses N = 64 and 256 by 10.8 and 7.2 SE beyond the rounding
    interval, and gives a band ratio prediction of 28.3 against the recorded 25.6.
- **The remainder** r = 1 - exact / mean field is 0.116, 0.097, 0.065, 0.040, 0.024, 0.013
  (SE 0.0007-0.0013).
  - It is not an artefact: the convention is settled and the MC error is a tenth of it or
    less.
  - It vanishes with N. Its ratio per doubling falls 0.84, 0.67, 0.62, 0.59, 0.55, towards
    the 1/2 of a 1/N law.
  - An N-independent offset is disfavoured (p = 0.002 on N >= 64).
  - On N >= 64 it is fitted by a/N + b/N^2 (p = 0.27) or (a + b ln N)/N (p = 0.91). Pure
    1/N and 1/sqrt(N) are excluded.
  - Hypothesis, not tested: fluctuations around the finite-P saddle point, O(1/N) with
    coefficients large at P = 32.
- **The plan geometry** (N 64, P 256, n 8):
  - beta 10: exact / predicted 0.57217 +- 0.00059 (recorded 0.57), exact / mean field
    0.87858 +- 0.00091.
  - beta 0.25: exact / prior 0.97025 +- 0.00068, against predicted / prior 1.0081: the sign
    is wrong in the theory, as recorded, but the miss is 3.8% of the prediction (4.1% under
    the formula), not "about 5%". The mean field accounts for all of it, exact / mean field
    1.0011 +- 0.0007.
- **linear_ring:** every primary statistic is 0.48-0.78 budgets below `predicted_spectra` (the
  band ratio +0.11), the recorded "0.1 to 0.8 SE"; the MC error is under 0.01 budget.

## What was run
- `pytest tests/test_gibbs.py tests/test_gibbs_scan.py`: 22 passed (26 s with the GPU;
  the N = 512 test alone takes 14 s on CPU).
- `pytest tests/test_ring_meanfield.py tests/test_linear_ring.py`: 36 passed.
- `ruff check .`, and `ruff format --check` on the new files: clean.
- The full suite was not run: no existing module changed (fct/exp.py and fct/meanfield.py
  untouched).
- `python scripts/gibbs_ring_scan.py`: about 27 min of GPU time (cases above, N = 512 run as
  `--only "scan N=512"`), then re-rendered from the cache. Outputs committed.

## Unresolved
- **The form of the remainder.** (a + b ln N)/N and a/N + b/N^2 both fit N >= 64. N = 1024
  with 4096 chains (about 2.5 GPU hours) would separate them, at r = 0.0077 against 0.0060.
  The SLURM command is in the results note; it was not submitted.
- **Whether the remainder is the one-loop fluctuation correction** is a hypothesis. Testing it
  needs the Gaussian fluctuations around the finite-P saddle point, which no module computes.
- **The plan's "about 5%" at beta 0.25.** The plan does not say which statistic it is. The
  exact q = 0 power misses the prediction by 3.8% (formula 4.1%) and lies 3.0% below the
  prior.
