# The exact posterior of the linear ring against the theory and the mean field (2026-11)

The exact Gibbs sampler of the one-hidden-layer linear network posterior is now in the repo
(`fct/gibbs.py`; derivation in its docstring). This note reruns, with Monte Carlo errors, the
exact numbers recorded from an off-repo sampler, and takes up what W6a
(ring_meanfield_vs_predicted_2026-11.md) left open. Reproduce it with

    uv run python scripts/gibbs_ring_scan.py

which writes `gibbs_ring_scan_2026-11/gibbs_ring_scan.{csv,md}`. Those tables hold every
statistic of every case, each with its SE, its autocorrelation time and its ratio to every
reference. The chains are cached in `cache/gibbs_ring_scan` (git-ignored), so a rerun from the
cache takes seconds. Without the cache it takes about 27 minutes on an RTX 4500 Ada (float64).

**Scope.** Every number here is for one data realisation per geometry: the presets' data seed 0,
with P = 32 points on the smoke geometry and P = 256 on the plan's and linear_ring. The Monte
Carlo SEs are over the posterior given those data, not over data sets. How the remainder below
depends on the data seed or on P is not measured.

## How the numbers are made
- **Sampler.** Each sweep draws the input layer exactly from its Gaussian conditional given
  the readout, then the readout given the input layer, for 1024 independent chains at once.
  The chains start from the prior. Each runs 500 burn-in sweeps, then 4000 recorded sweeps.
- **Seeds.** Every case has its own noise seed, so the cases are independent:
  - scan width N: log2 N;
  - penalty checks: 100 + log2 N;
  - plan geometry: 200 and 201;
  - linear_ring: 300.
  Every case uses its preset's data seed (0).
- **Estimate.** A statistic is read off the posterior mean spectrum, averaged over chains and
  sweeps. The spectra are the spectrum monitor's (`fct.spectrum.mode_spectra` in the
  `latent_basis` frame), so the statistics are `fct.linear_ring`'s.
- **SE.** The bootstrap over the chains' time averages; the chains are the independent units.
- **Autocorrelation.** tau of each statistic's chain-mean series is 0.98-4.5 sweeps over all 97
  (case, statistic) values. The SE it implies is 0.91-1.10 times the bootstrap SE.
- **Burn-in check.** The two halves of the recorded window differ by at most 2.97 of their SE
  (6 of the 97 values beyond 2, where 4.4 are expected).
- **Ground truth, tests/test_gibbs.py.**
  - Each conditional matches the Gaussian read off the Hessian of the repo's own loss
    (`compute_loss` on an `MLP`), within 5.5 SE entry by entry. This holds on both
    parametrisations, on the presets' identities (input and output kernels I, gain 1,
    weight_lambda 1), and on a general config: spatial input and output kernels, readout gain
    sqrt(D_out) = 2, weight_lambda 2.5.
  - A 6-weight posterior matches grid quadrature within 4 SE.
  - At beta = 0 the spectra are the prior's, and tau = 1.
  - The spectra equal the monitor's on the same weights.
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
mode 1, exact / predicted. "Outside" is the distance beyond the interval the two-digit recorded
value rounds from (+-0.005), in SE; 0 inside it.

| N | measured s_k^2 | outside | formula s_k^2 | outside | recorded |
|---|---|---|---|---|---|
| 16 | 0.52806 +- 0.00037 | 0 | 0.53361 +- 0.00038 | 0 | 0.53 |
| 32 | 0.68462 +- 0.00062 | 0.6 | 0.69203 +- 0.00063 | 0 | 0.69 |
| 64 | 0.81460 +- 0.00080 | 0 | 0.82343 +- 0.00081 | 10.4 | 0.81 |
| 128 | 0.8967 +- 0.0011 | 0 | 0.9065 +- 0.0011 | 1.4 | 0.90 |
| 256 | 0.9450 +- 0.0011 | 0 | 0.9553 +- 0.0011 | 9.1 | 0.94 |
| 512 | 0.9710 +- 0.0012 | | 0.9815 +- 0.0012 | | (none) |

- **Measured.** With the measured s_k^2, the repo's convention, every recorded value is matched
  within 0.6 SE of its rounding interval. N = 32 sits 0.6 SE below it and N = 256 on its edge.
- **Formula.** The formula misses N = 64 and 256 by 10.4 and 9.1 SE.
- **The recorded linear_ring table** (preset description, N 512, K 3) agrees too:
  - R(1)/R(0) 0.934349 / 0.891635 / 0.888943, recorded 0.9343 / 0.8916 / 0.8890;
  - R(2)/R(0) 0.773595 / 0.635223 / 0.626735, recorded 0.7736 / 0.6352 / 0.6268;
  - band share 0.66441 / 0.48303 / 0.47370, recorded 0.664 / 0.483 / 0.474;
  - band power ratio 25.701 +- 0.003, recorded 25.7. Its measured prediction is 25.64 (recorded
    25.6); the formula prediction would be 28.3.
  - Every digit agrees except R(1)/R(0) and R(2)/R(0) of mode 3, which lie 1.3 and 0.8 SE
    below the edge of their last recorded digit.
- **So** the off-repo sampler and this one sample the same posterior on the same data, and its
  ratios are against `predicted_spectra` as the repo computes it. The convention confound of
  W6a, an offset of about 0.01, is not in the recorded numbers.
- **Penalty check.** The penalty parametrisation gives 0.52844 +- 0.00039 (N 16) and
  0.81364 +- 0.00079 (N 64), within 0.7 and 0.9 SE of the whitened values.

## The mean field and what remains

| N | gamma | mean field / predicted | exact / mean field | share of the gap the mean field explains |
|---|---|---|---|---|
| 16 | 0.25 | 0.5975 | 0.88377 +- 0.00062 | 0.85284 +- 0.00067 |
| 32 | 0.125 | 0.7590 | 0.90201 +- 0.00082 | 0.7642 +- 0.0015 |
| 64 | 0.0625 | 0.8712 | 0.93508 +- 0.00092 | 0.6950 +- 0.0030 |
| 128 | 0.03125 | 0.9334 | 0.9607 +- 0.0011 | 0.6446 +- 0.0066 |
| 256 | 0.01562 | 0.9662 | 0.9781 +- 0.0012 | 0.616 +- 0.013 |
| 512 | 0.00781 | 0.9829 | 0.9878 +- 0.0012 | 0.588 +- 0.024 |

The remainder r(N) = 1 - exact / mean field, with its ratio per doubling of N (1/2 for a 1/N
remainder, 1 for an N-independent offset):

| N | r | N r | r(N) / r(N / 2) |
|---|---|---|---|
| 16 | 0.11623 +- 0.00062 | 1.860 +- 0.010 | |
| 32 | 0.09799 +- 0.00082 | 3.136 +- 0.026 | 0.8431 +- 0.0084 |
| 64 | 0.06492 +- 0.00092 | 4.155 +- 0.059 | 0.662 +- 0.011 |
| 128 | 0.0393 +- 0.0011 | 5.03 +- 0.14 | 0.606 +- 0.019 |
| 256 | 0.0219 +- 0.0012 | 5.60 +- 0.30 | 0.556 +- 0.034 |
| 512 | 0.0122 +- 0.0012 | 6.24 +- 0.62 | 0.557 +- 0.063 |

**Fits.** `fct.gibbs_scan.fit_remainder_cuts` fits every form, with and without an offset d, at
every cut N >= 16, 32, 64, 128. No cut is privileged, because which small widths are already
asymptotic is not known. The full table is in gibbs_ring_scan.md; the forms that fit (p > 0.05)
are:

| widths | form | d (offset) | p |
|---|---|---|---|
| 16-512 | (a + b ln N)/N + d | -0.0064 +- 0.0012 | 0.085 |
| 32-512 | (a + b ln N)/N | | 0.24 |
| 32-512 | (a + b ln N)/N + d | -0.0033 +- 0.0017 | 0.82 |
| 32-512 | a/N + b/N^2 + d | +0.0035 +- 0.0012 | 0.42 |
| 64-512 | a/N + b/N^2 | | 0.71 |
| 64-512 | a/N + b/N^2 + d | +0.0016 +- 0.0019 | 0.94 |
| 64-512 | (a + b ln N)/N | | 0.68 |
| 64-512 | (a + b ln N)/N + d | -0.0022 +- 0.0030 | 0.65 |
| 128-512 | a/N + d | +0.0035 +- 0.0015 | 0.66 |
| 128-512 | a/N + b/N^2, (a + b ln N)/N | | 0.64, 0.93 |
| 128-512 | a/N | | 0.052 |

Pure 1/sqrt(N) fails at every cut (p <= 2e-9).
- With all six widths only (a + b ln N)/N + d fits. With its offset negative (-0.006), it
  would make the remainder change sign.
- a/N + d fits only on the last three widths.

**What the remainder is, and what is not settled.**
- **It is not an artefact.**
  - The convention is the measured one, as above.
  - The Monte Carlo error is 0.0006-0.0012, a tenth or less of the remainder up to N = 256.
  - Both computations are exact for their objects. The sampler is checked against the loss's
    own Hessian (with non-trivial kernels, gain and weight_lambda) and against quadrature. The
    mean-field solve is checked against `predicted_spectra` at gamma = 0 to 6e-10 (W6a).
- **It is a finite-N property of the exact posterior** that the finite-gamma saddle point misses.
  At N <= 512 it is real and large: 0.116 at N = 16, 0.012 at N = 512.
- **An offset of 0.01 or more is excluded.** Every form that fits puts d below 0.0035 +- 0.0015,
  so no form that fits allows d >= 0.01 within 3 SE. W6a's offset of about 0.02 is ruled out.
- **A smaller offset is not excluded, and its sign is not stable.** Within 2 SE the fits allow
  offsets from -0.009 to +0.0065. On N >= 64 zero is within 1 SE in both forms with an offset.
  Elsewhere d moves with the form and the cut:
  - +0.0035 +- 0.0012 (a/N + b/N^2 + d, N >= 32) and +0.0035 +- 0.0015 (a/N + d, N >= 128),
    2.9 and 2.3 SE above zero;
  - -0.0064 +- 0.0012 under the log form on all six widths, 5 SE below zero.
- **Over 16 <= N <= 512 it falls more slowly than 1/N:** N r grows from 1.9 to 6.2. Pure 1/N is
  excluded on N >= 64 (p = 5e-13) and marginal on N >= 128 (p = 0.05).
- Two hypotheses, neither tested here:
  - **H1, the remainder vanishes as N -> infinity.** It would be a fluctuation correction
    around the finite-P saddle point. That correction is O(1/N) at fixed P, with coefficients
    large at P = 32, which would make the approach to 1/N slow over the widths run. Two
    observations are consistent with it:
    - the ratio per doubling drifts down from 0.84 towards 1/2 (0.56 +- 0.06 at the last two
      doublings);
    - the remainder is a strong-data effect. On the plan geometry at beta 0.25 it is zero
      within 0.0007, and on linear_ring every shape statistic is within 0.02-0.6% of the
      mean field against 1.1% for the q = 0 power.
  - **H2, an offset of a few 1e-3 survives at large N.** That would mean the finite-gamma
    saddle point is not the N -> infinity limit of this statistic at fixed P. The theory
    (linear_meanfield_iteration.tex, sec:spatial) says it is, so H2 would point to something
    missing from the action. The data allow it at the level above.

## The plan's geometry (N 64, P 256, m = n = 8, K 3, length scale 4 sites)

q = 0 power of mode 1:

| beta | exact / prior | predicted / prior | mean field / prior | exact / predicted | exact / mean field |
|---|---|---|---|---|---|
| 10 | 3.4490 +- 0.0036 | 6.0240 | 3.9231 | 0.57255 +- 0.00059 | 0.87916 +- 0.00091 |
| 0.25 | 0.96995 +- 0.00067 | 1.0081 | 0.9692 | 0.96211 +- 0.00066 | 1.00077 +- 0.00069 |

Under the formula convention the exact / predicted ratios are 0.56956 and 0.95855, and the
exact / prior ratios 3.4365 and 0.96641.
- **beta 10.** The recorded 0.57 is reproduced, 0.5726 +- 0.0006; both conventions round to it.
  The mean field explains (1 - 0.651) / (1 - 0.573) = 0.82 of the gap.
- **beta 0.25.** The exact posterior lies 3.00 +- 0.07% below the prior, where
  `predicted_spectra` is 0.81% above it, so the theory has the sign of the data effect wrong,
  as recorded.
  - The size of the miss is 3.8% of the prediction (4.1% under the formula convention), not
    5%. The plan does not name the statistic behind "about 5%"; it is not the exact / prior
    ratio, which is 3.0%.
  - The finite-gamma mean field accounts for all of it: exact / mean field = 1.0008 +- 0.0007
    on the q = 0 power, and within 0.01% on every other statistic.

## linear_ring (N 512, beta 10): the large-N regime holds

On every primary statistic the exact posterior is 0.49-0.78 of the preset's budget
(`budget_se` at B_max = 128) below `predicted_spectra`, the recorded "0.1 to 0.8 SE". The band
power ratio is +0.10 of its budget away. The Monte Carlo error is under 0.006 of the budget.
Its q = 0 power of mode 1 is 0.9730 +- 0.0013 of the predicted and 0.9892 +- 0.0013 of the mean
field, against 0.9710 and 0.9878 on the smoke geometry at the same N.

## Larger widths: what they would resolve (not run)

The table "What larger widths would resolve" in gibbs_ring_scan.md projects planned runs from
the measured SEs:
- **SE.** The remainder's SE grows by 1.14 per doubling of N at fixed chains and sweeps, and
  falls as 1/sqrt(chains).
- **Cost.** Scaled from the N = 512 run (571 s, 1024 chains) as N^2 times chains. That
  over-estimates a little: from N = 256 to 512 the cost grew 3.0x, not 4x.
- **Separation.** The two vanishing forms' extrapolations are compared, with their fit SEs
  (fitted on the same data, so combining them as independent is approximate).
- **Offset.** The SE of an offset d after adding the run is the Fisher covariance of the
  design (`design_cov`).

| plan | planned SE at N = 1024 | GPU hours | separation of the two forms, fitted on N >= 32 / 64 | SE(d), a/N + b/N^2 + d / (a + b ln N)/N + d, on N >= 64 |
|---|---|---|---|---|
| N = 1024, 4096 chains | 0.00069 | 2.5 | 3.4 / 1.6 sigma | 0.00086 / 0.00126 |
| N = 1024, 16384 chains | 0.00035 | 10.2 | 6.0 / 2.4 sigma | 0.00052 / 0.00086 |
| N = 1024 and 2048, 16384 chains each | 0.00035, 0.00039 | 51 | 4.0 / 2.1 sigma | 0.00037 / 0.00058 |
| N = 2048 and 4096, 16384 chains each | (0.00039, 0.00045 at N = 2048, 4096) | 203 | 2.3 / 1.4 sigma | 0.00034 / 0.00044 |

- **4096 chains at N = 1024 is not enough.** The forms' predictions there, fitted on N >= 64,
  are 0.00709 +- 0.00037 and 0.00577 +- 0.00021. The planned SE is 0.00069, so the separation
  is about 1.6 sigma, or 3.4 sigma if N = 32 is trusted to be asymptotic.
- **Wider runs separate the forms less.** Both forms approach zero there, so the gap between
  them shrinks faster than the SE does.
- **What would settle both questions: N = 1024 with 16384 chains.** That is about 10 GPU hours
  (an upper bound), in one job.
  - The forms would separate by 2.4 to 6 sigma, depending on the cut.
  - An offset of 0.003 would be seen at 3.5 to 6 sigma, since SE(d) would be 0.0005-0.0009.
  - The alternatives are worse buys. 4096 chains gives SE(d) 0.0009-0.0013. Adding N = 2048
    costs 5x more and separates the forms less, for an SE(d) only 0.7 of this one's.
- **SLURM-ready**, from the repo root, with the partition and exclusions of jobs/fct_exp.sh (not
  submitted; about 5 GB of GPU memory by the arrays' sizes):

      sbatch -J gibbs-n1024 -p gpu --gres=gpu:1 --exclude=gpu-380-10,gpu-380-12,gpu-380-14 \
        -N 1 --cpus-per-task=4 --mem=32G -t 1-00:00 --chdir="$PWD" \
        --output=gibbs-n1024-%j.out \
        --wrap "PYTHONPATH=$PWD .venv/bin/python scripts/gibbs_ring_scan.py --scan-n 1024 \
                --only 'scan N=1024' --chains 16384 --device cuda:0 \
                --out docs/results/gibbs_ring_scan_2026-11/n1024"

  It writes its own tables in `n1024/` (noise seed 10, independent of the others). Its
  remainder row is then fitted together with the six widths above.
