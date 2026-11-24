# The exact posterior of the linear ring against the theory and the mean field (2026-11)

The exact Gibbs sampler of the one-hidden-layer linear network posterior is now in the repo
(`fct/gibbs.py`; derivation in its docstring). This note reruns, with Monte Carlo errors, the
exact numbers that were recorded from an off-repo sampler, and settles what W6a
(ring_meanfield_vs_predicted_2026-11.md) left open. Reproduce it with

    uv run python scripts/gibbs_ring_scan.py

which writes `gibbs_ring_scan_2026-11/gibbs_ring_scan.{csv,md}`. Every statistic of every case is
in those tables, each with its SE, its autocorrelation time and its ratio to every reference. The
chains are cached in `cache/gibbs_ring_scan` (git-ignored); a rerun from the cache takes seconds.
Without the cache it takes about 27 minutes on an RTX 4500 Ada (float64).

## How the numbers are made
- **Sampler.** Each sweep draws the input layer exactly from its Gaussian conditional given
  the readout, then the readout given the input layer, for 1024 independent chains at once.
  The chains start from the prior. Each runs 500 burn-in sweeps, then 4000 recorded sweeps.
  The noise generator is seeded with 0 (1 for the two penalty checks). Every case uses its
  preset's data seed (0).
- **Estimate.** A statistic is read off the posterior mean spectrum, averaged over chains and
  sweeps. The spectra are the spectrum monitor's (`fct.spectrum.mode_spectra` in the
  `latent_basis` frame), so the statistics are `fct.linear_ring`'s.
- **SE.** The bootstrap over the chains' time averages; the chains are the independent units.
- **Autocorrelation.** tau of each statistic's chain-mean series is 0.95-5.1 sweeps over all 97
  (case, statistic) values. The SE it implies is 0.92-1.11 times the bootstrap SE.
- **Burn-in check.** The two halves of the recorded window differ by at most 2.57 of their SE
  (7 of the 97 values beyond 2, where 4.4 are expected).
- **Ground truth, tests/test_gibbs.py.**
  - Each conditional matches the Gaussian read off the Hessian of the repo's own loss
    (`compute_loss` on an `MLP`), on both parametrisations, within 5.5 SE entry by entry.
  - A 6-weight posterior matches grid quadrature within 4 SE.
  - At beta = 0 the spectra are the prior's, and tau = 1.
  - The spectra equal the monitor's on the same weights.
  - Mutating the data precision by 10%, the noise scale by 10%, the readout scale by 3% or
    the coupling inside a sweep by 5% fails the tests.
- **Large N, tests/test_gibbs_scan.py.** On linear_ring the exact posterior lies within the
  preset's accuracy budget of `predicted_spectra`.

The references, each a deterministic spectrum:
- **predicted (measured).** `predicted_spectra` with the latents' measured s_k^2.
- **predicted (formula).** The same theory with the P -> infinity s_k^2 of U[0, 1] latents,
  P (3K + 1) / 12 and P / 12.
- **mean field.** The finite-gamma spatial solve (`fct.ring_meanfield.solve_spectra`, gamma =
  D_out / N), which has no choice of convention.
- **prior.** lambda_q sx2_k under each convention.

## Which denominator convention the recorded numbers used: the measured s_k^2

Smoke geometry (linear_ring_tiny with box = N, P 32, m = n = 4, K 2, beta 10), q = 0 power of
mode 1, exact / predicted:

| N | measured s_k^2 | formula s_k^2 | recorded (off-repo, two digits) |
|---|---|---|---|
| 16 | 0.52819 +- 0.00040 | 0.53374 +- 0.00040 | 0.53 |
| 32 | 0.68520 +- 0.00058 | 0.69262 +- 0.00059 | 0.69 |
| 64 | 0.81483 +- 0.00079 | 0.82366 +- 0.00080 | 0.81 |
| 128 | 0.89633 +- 0.00097 | 0.90605 +- 0.00098 | 0.90 |
| 256 | 0.9434 +- 0.0012 | 0.9536 +- 0.0012 | 0.94 |
| 512 | 0.9701 +- 0.0013 | 0.9807 +- 0.0013 | (none) |

- **Measured.** With the measured s_k^2, the repo's convention, all five recorded values
  round correctly.
- **Formula.** With the formula, N = 64, 128 and 256 round to 0.82, 0.91 and 0.95. They lie
  10.8, 1.1 and 7.2 SE beyond the edges of the recorded values' rounding intervals.
- **Measured at the edges.** At N = 32 and 64 the measured ratios lie 0.3 and 0.2 SE inside
  those edges. That is consistent, but at two digits the recorded values cannot rule out a
  small Monte Carlo offset of their own.
- **The recorded linear_ring table** (preset description, N 512, K 3) is reproduced too:
  - R(1)/R(0) 0.93435 / 0.89163 / 0.88896, recorded 0.9343 / 0.8916 / 0.8890;
  - R(2)/R(0) 0.77359 / 0.63522 / 0.62678, recorded 0.7736 / 0.6352 / 0.6268;
  - band share 0.66441 / 0.48299 / 0.47376, recorded 0.664 / 0.483 / 0.474;
  - band power ratio 25.707 +- 0.003, recorded 25.7. Its measured prediction is 25.64, the
    recorded "25.6"; the formula prediction would be 28.3.
- **So** the off-repo sampler and this one sample the same posterior on the same data (seed 0),
  and its ratios are against `predicted_spectra` as the repo computes it. The convention
  confound of W6a, an offset of about 0.01, is not in the recorded numbers.
- **Penalty check.** With its own seed the penalty parametrisation gives 0.52830 +- 0.00040
  (N 16) and 0.81292 +- 0.00084 (N 64), within 0.2 and 1.7 SE of the whitened values.

## The mean field and what remains

| N | gamma | mean field / predicted | exact / mean field | share of the gap the mean field explains |
|---|---|---|---|---|
| 16 | 0.25 | 0.5975 | 0.88399 +- 0.00067 | 0.85307 +- 0.00072 |
| 32 | 0.125 | 0.7590 | 0.90278 +- 0.00077 | 0.7656 +- 0.0014 |
| 64 | 0.0625 | 0.8712 | 0.93535 +- 0.00091 | 0.6959 +- 0.0030 |
| 128 | 0.03125 | 0.9334 | 0.9603 +- 0.0010 | 0.6421 +- 0.0060 |
| 256 | 0.01562 | 0.9662 | 0.9764 +- 0.0012 | 0.598 +- 0.012 |
| 512 | 0.00781 | 0.9829 | 0.9870 +- 0.0013 | 0.571 +- 0.025 |

The remainder r(N) = 1 - exact / mean field, with its ratio per doubling of N (1/2 for a 1/N
remainder, 1 for an N-independent offset):

| N | r | N r | r(N) / r(N / 2) |
|---|---|---|---|
| 16 | 0.11601 +- 0.00067 | 1.856 +- 0.011 | |
| 32 | 0.09722 +- 0.00077 | 3.111 +- 0.025 | 0.8380 +- 0.0082 |
| 64 | 0.06465 +- 0.00091 | 4.137 +- 0.058 | 0.665 +- 0.011 |
| 128 | 0.0397 +- 0.0010 | 5.09 +- 0.13 | 0.615 +- 0.018 |
| 256 | 0.0236 +- 0.0012 | 6.03 +- 0.31 | 0.593 +- 0.034 |
| 512 | 0.0130 +- 0.0013 | 6.67 +- 0.68 | 0.553 +- 0.063 |

Weighted least-squares fits (`fct.gibbs_scan.fit_remainder`), on N = 64-512:

| form | coefficients | chi^2 / dof | p |
|---|---|---|---|
| a/N | a = 4.35 +- 0.05 | 85.5 / 3 | 2e-18 |
| a/sqrt(N) | a = 0.480 +- 0.006 | 99.8 / 3 | 2e-21 |
| a/N + d | a = 3.63 +- 0.10, d = 0.0089 +- 0.0010 | 12.1 / 2 | 0.002 |
| a/N + b/N^2 | a = 6.29 +- 0.22, b = -139 +- 15 | 2.6 / 2 | 0.27 |
| (a + b ln N)/N | a = -1.4 +- 0.6, b = 1.34 +- 0.15 | 0.2 / 2 | 0.91 |

On all six widths no form fits (p <= 3e-4); the smallest widths are not in the asymptotic regime.

**What the remainder is.**
- **Not an artefact.**
  - The convention is the measured one, as above.
  - The Monte Carlo error is 0.0007-0.0013, against a remainder of 0.013-0.116.
  - Both computations are exact for their objects. The sampler is checked against the
    loss's own Hessian and against quadrature. The mean-field solve is checked against
    `predicted_spectra` at gamma = 0 to 6e-10 (W6a).
- **It is a finite-N property of the exact posterior** that the mean-field saddle point misses.
- **It vanishes as N grows.** It falls from 0.116 at N = 16 to 0.013 at N = 512, with a ratio
  per doubling that drifts down from 0.84 towards 1/2 (0.55 +- 0.06 at the last doubling).
- **An N-independent offset is disfavoured**, at p = 0.002 on N >= 64. W6a's hypothesis 2 is
  therefore not supported; its offset of about 0.02 came from the two-digit recorded ratios
  and the convention question, both now resolved.
- **Over 16 <= N <= 512 it falls more slowly than 1/N:** N r grows from 1.9 to 6.7. Two forms
  fit N >= 64: a 1/N law with a large negative 1/N^2 correction, and (a + b ln N)/N. These
  data do not tell them apart; they differ by 0.0017 at N = 1024 (see "Not run").
- **Hypothesis (not tested here).** The remainder is the fluctuation correction around the
  finite-P saddle point. It is O(1/N) at fixed P, but its coefficients grow with the number of
  fluctuating order-parameter modes, which is large at P = 32. That would make the approach
  to 1/N slow over the widths run.
  - Consistent with it: the remainder is a strong-data effect. On the plan geometry at
    beta 0.25 it is zero within 0.0007 (below). On linear_ring every shape statistic is within
    0.02-0.6% of the mean field, against 1.2% for the q = 0 power.

## The plan's geometry (N 64, P 256, m = n = 8, K 3, length scale 4 sites)

q = 0 power of mode 1:

| beta | exact / prior | predicted / prior | mean field / prior | exact / predicted | exact / mean field |
|---|---|---|---|---|---|
| 10 | 3.4468 +- 0.0036 | 6.0240 | 3.9231 | 0.57217 +- 0.00059 | 0.87858 +- 0.00091 |
| 0.25 | 0.97025 +- 0.00068 | 1.0081 | 0.9692 | 0.96240 +- 0.00067 | 1.00107 +- 0.00070 |

Under the formula convention the exact / predicted ratios are 0.56919 and 0.95883, and the
exact / prior ratios 3.4342 and 0.96670 (+- 0.0007 relative).
- **beta 10.** The recorded 0.57 is reproduced, 0.5722 +- 0.0006; both conventions round to it.
  The mean field explains (1 - 0.651) / (1 - 0.572) = 0.82 of the gap.
- **beta 0.25.** The exact posterior lies 2.98 +- 0.07% below the prior, where
  `predicted_spectra` is 0.81% above it, so the theory has the sign of the data effect wrong,
  as recorded.
  - The size of the miss is 3.8% of the prediction (4.1% under the formula convention), not
    5%. "About 5%" is either a rounded 4% or a statistic the plan does not name; it is not
    the exact / prior ratio, which is 3.0%.
  - The finite-gamma mean field accounts for all of it: exact / mean field = 1.0011 +- 0.0007
    on the q = 0 power, and within 0.1% on every other statistic.

## linear_ring (N 512, beta 10): the large-N regime holds

On every primary statistic the exact posterior is 0.48-0.78 of the preset's budget
(`budget_se` at B_max = 128) from `predicted_spectra`, the recorded "0.1 to 0.8 SE". The band
power ratio is +0.11 of its budget away. The Monte Carlo error is below 0.01 of the budget.
Its q = 0 power of mode 1 is 0.9719 +- 0.0013 of the predicted and 0.9881 +- 0.0013 of the mean
field, against 0.9701 and 0.9870 on the smoke geometry at the same N.

## Not run
- **N = 1024 on the smoke geometry.** It would tell the two surviving forms of the remainder
  apart: (a + b ln N)/N gives r = 0.0077 there and a/N + b/N^2 gives 0.0060. That needs an SE
  near 0.0006, which is 4096 chains, about 2.5 GPU hours by the measured scaling (575 s at
  N = 512 with 1024 chains; the per-sweep cost grows as N^2 times the chain count). SLURM-ready,
  from the repo root, with the partition and exclusions of jobs/fct_exp.sh (not submitted):

      sbatch -J gibbs-n1024 -p gpu --gres=gpu:1 --exclude=gpu-380-10,gpu-380-12,gpu-380-14 \
        -N 1 --cpus-per-task=4 --mem=32G -t 0-08:00 --chdir="$PWD" \
        --output=gibbs-n1024-%j.out \
        --wrap "PYTHONPATH=$PWD .venv/bin/python scripts/gibbs_ring_scan.py --scan-n 1024 \
                --only 'scan N=1024' --chains 4096 --device cuda:0 \
                --out docs/results/gibbs_ring_scan_2026-11/n1024"

  It writes its own tables in `n1024/`, whose remainder row is read against the fits above.
