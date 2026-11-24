# The ring mean-field solve against `predicted_spectra` (2026-11)

This note compares the exact finite-data spatial mean-field solve (`fct.linear_meanfield`, built
from the config by `fct.meanfield.config_linear_problem`) with the ring theory's
`predicted_spectra` on the linear-ring presets. Reproduce it with

    uv run python scripts/ring_theory_vs_predicted.py

which writes `ring_meanfield_vs_predicted_2026-11/ring_meanfield_vs_predicted.{csv,md}`
(CPU, about 20 s). No SGLD ensembles enter here.

## How the solve is read as spectra

For each distinct hidden eigenvalue lambda_j, `spatial_solution` returns the second moment Phi_j
of the spatial modes with that eigenvalue, on the range basis V_r (P x r, with r = K here). The
spectrum monitor measures the tuning-map power at frequency q for latent direction u_k. That
power is

    D[k, q] = u_k^T V_r Phi_{j(q)} V_r^T u_k,    lambda_{j(q)} = lambda_q,

where U is the ring theory's frame (`theory_frame`) and lambda_q, in DFT order, comes from
`network_parameters`. That function takes lambda_q from the same `sampled_spectrum` as the solve,
so the match is exact (`fct.ring_meanfield.mode_power`, `theory_spectra`, `solve_spectra`).

Reading only the diagonal in U is the whole solution only if the solve is diagonal in U. That
requires its range to lie in span(U) and every Phi_j to be diagonal there, which holds for an
orthonormal teacher. `mode_power` checks both conditions and raises otherwise. On the presets
the off-diagonal part is about 4e-13 of the diagonal. A Gaussian teacher on the tiny ring is
refused (tests/test_ring_meanfield.py).

## gamma = 0: the identity holds

With the readout determinant term switched off (gamma = 0), the solve's spectra equal
`predicted_spectra` on every (mode, q) of every setting:

| setting | N | P | beta | max abs(D_solve / D_pred - 1) |
|---|---|---|---|---|
| linear_ring_tiny, all 4 settings (penalty and whitened) | 16 | 32 | 0.25 | 2.7e-11 |
| linear_ring (whitened) | 512 | 256 | 10 | 1.5e-12 |
| linear_ring_equivalence (penalty) | 512 | 256 | 10 | 1.5e-12 |
| smoke geometry at beta 10, N = 16 ... 256, both paths | 16-256 | 32 | 10 | at most 6.2e-10 |
| the plan's geometry, beta 0.25 and 10 (whitened) | 64 | 256 | 0.25, 10 | 1.5e-11, 7.5e-14 |

The plan's geometry is the one case with frequencies whose lambda_q is at round-off (below
1e-12 of the top, 27 of 64 on that smooth kernel). The solve takes those as exact zeros. Its
predicted power there is round-off too, at most 2.7e-13 of a mode's total. Those frequencies
are left out of the error (`fct.ring_meanfield.identity_error`).

The size of these errors is set by the solver's residual tolerance (linear_tol 1e-10). At
linear_tol 1e-13 the preset errors fall to 1e-14 or below. So `predicted_spectra` is exactly
the shared-basis, L = 1, gamma = 0 saddle point of the finite-P, finite-N action, as the note
linear_meanfield_iteration.tex (sec:spatial) states.

What the identity does not test: the solve and `predicted_spectra` share the spectrum
(`sampled_spectrum`, which fixes lambda_q and the DFT order) and the frame (`theory_frame`,
which fixes U). An error in either would appear on both sides and cancel. The per-mode equation
itself is already checked against `solve_mode` to 4.7e-16 by the note's check script. What this
identity adds is the config-level wiring: `config_linear_problem`'s constants (alpha, c,
prior_scale, the input and output kernels, the floored or exact spectrum per parametrisation)
against `theory_parameters`' (sX2, sY2, delta) on the real presets.

## The presets' own gamma = D_out / N: solve / predicted

| statistic | linear_ring_tiny (all 4) | linear_ring | linear_ring_equivalence |
|---|---|---|---|
| gamma | 0.25 | 0.0078 | 0.0078 |
| R(1)/R(0), mode 1 | 0.9972 | 0.9995 | 0.9995 |
| R(1)/R(0), mode 2 | 0.9996 | 0.9995 | 0.9995 |
| R(1)/R(0), mode 3 | | 0.9996 | 0.9996 |
| R(2)/R(0), mode 1 | 0.9875 | 0.9980 | 0.9980 |
| R(2)/R(0), mode 2 | 0.9982 | 0.9978 | 0.9978 |
| R(2)/R(0), mode 3 | | 0.9982 | 0.9982 |
| band share, mode 1 | 0.9918 | 0.9966 | 0.9966 |
| band share, mode 2 | 0.9988 | 0.9968 | 0.9968 |
| band share, mode 3 | | 0.9973 | 0.9973 |
| band power ratio, mode 1/2 | 0.9663 | 0.9967 | 0.9967 |
| q = 0 power, mode 1 | 0.9466 | 0.9836 | 0.9836 |

The statistics use only the frequencies the ring analysis keeps (`unfloored_frequencies`).

The readout term is a positive tilt, (gamma / D_out) sum_o mu_o A_o, on the last layer. It
lowers every mode's power, most at the coarse frequencies where lambda_q is largest:
- On linear_ring the shape statistics move by a fraction of a percent.
- On the tiny ring they move by up to 1.3% (R(2)/R(0) of mode 1) and 3.4% (the band ratio).

The two parametrisations give the same ratios. The floor changes only the floored frequencies,
which the statistics leave out and which carry almost no power. These are relative shifts.
Whether they matter for a run depends on their size against the runs' SEs, which W6b takes up
with the ensembles.

## N-scan on the smoke geometry at beta 10: the Gibbs gap

The geometry is linear_ring_tiny with beta 10 and box = N (length scale 2 sites), P = 32,
m = n = 4, K = 2, and the preset's data seed. The table gives the q = 0 power of mode 1 from the
solve at gamma = 4 / N, over `predicted_spectra`. Beside it are the exact (Gibbs-sampler,
off-repo) exact / predicted ratios of docs/issues/linear-ring-presets.md. The recorded ratios
have two digits, so the explained share is also given for the Gibbs value moved by +-0.005.

| N | gamma | mean field (penalty) | mean field (whitened) | Gibbs (exact) | 1 - MF | 1 - Gibbs | share explained | range (Gibbs +-0.005) |
|---|---|---|---|---|---|---|---|---|
| 16 | 0.25 | 0.5975 | 0.5975 | 0.53 | 0.402 | 0.47 | 0.86 | 0.85-0.87 |
| 32 | 0.125 | 0.7590 | 0.7590 | 0.69 | 0.241 | 0.31 | 0.78 | 0.77-0.79 |
| 64 | 0.0625 | 0.8712 | 0.8712 | 0.81 | 0.129 | 0.19 | 0.68 | 0.66-0.70 |
| 128 | 0.03125 | 0.9334 | 0.9334 | 0.90 | 0.067 | 0.10 | 0.67 | 0.63-0.70 |
| 256 | 0.01562 | 0.9662 | 0.9662 | 0.94 | 0.034 | 0.06 | 0.56 | 0.52-0.62 |

### Second data points: beta 0.25, and the plan's N 64, n 8 geometry

latex/notes/fct_experiment_plan.tex (D4 and sec:protocol (vi)) records two more exact results.
Both are on the plan's full geometry (N 64, P 256, m = n = 8, K 3, length scale 4 sites, so
gamma = 8/64), not the tiny one:
- at beta 10 the exact q = 0 power is 0.57 of the predicted;
- at beta 0.25 the theory "gets the sign of the data effect wrong (by about 5%)": the exact
  posterior lies about 5% below the prior, while the prediction lies above it.

The script solves that geometry as well (built from linear_ring, whitened, data seed 0). The
q = 0 power of mode 1 is:

| geometry | beta | gamma | predicted / prior | mean field / prior | mean field / predicted | recorded exact |
|---|---|---|---|---|---|---|
| plan, N 64, n 8 | 10 | 0.125 | 6.024 | 3.923 | 0.651 | 0.57 of predicted |
| plan, N 64, n 8 | 0.25 | 0.125 | 1.008 | 0.969 | 0.961 | about 5% below the prior |
| linear_ring_tiny, N 16, n 4 | 0.25 | 0.25 | 1.008 | 0.954 | 0.947 | (none recorded) |

- **beta 10.** The pattern is the same as the scan. The solve explains (1 - 0.651) / (1 - 0.57)
  = 0.81 of the gap, leaving 0.08.
- **beta 0.25.** The solve gets the sign of the data effect right (3.1% below the prior, where
  `predicted_spectra` is 0.8% above). It falls short of the recorded size of about 5%.
- **Caveats.** The plan does not say which statistic its "about 5%" is. Its seed and its
  denominator convention are not recorded either (see below). So these rows are a matched
  geometry but not a matched measurement.

### Checks of the assumed geometry

The repo records the Gibbs numbers in 7d925f7 (latex/notes/fct_experiment_plan.tex, D4 and
Section sec:protocol (vi)) and in bf807ec (the presets). Neither records the sampler's data
seed, its box rule, its chain count or its Monte Carlo error. Against that:
- **Geometry.** The plan's tiny geometry (N 16, length scale 2, P 32, K 2, latents U[0, 1]) and
  its rule box = N (length scale fixed in sites) are the ones assumed here.
- **Box.** Holding box = 16 fixed while N grows is ruled out. The mean-field ratio would then
  saturate (0.60, 0.63, 0.65, 0.66, 0.66 at N = 16 ... 256), against Gibbs 0.94 at N = 256.
- **Seed.** Data seeds 0-4 move the mean-field ratio by at most 0.021 at N = 16 and 0.0016 at
  N = 256 (0.5767-0.5975 and 0.9646-0.9662), so the seed is negligible at large N.

## What agrees and what does not

- **Agrees: the gamma = 0 identity.** The exact spatial solve reproduces `predicted_spectra` to
  within an error set by the solver's residual tolerance, on every setting of the three ring
  presets.
- **Agrees in sign and order: the readout term.** It pulls the q = 0 power of mode 1 below
  `predicted_spectra`, as the Gibbs sampler does. Its effect falls as 1/N at large N: 1 - MF is
  0.40, 0.24, 0.13, 0.067, 0.034, nearly halving per doubling.
- **Agrees in sign at beta 0.25, on the plan's geometry.** The solve reverses the sign of the
  data effect as the recorded exact result does (3.1% below the prior, against about 5%
  recorded). On the plan's geometry at beta 10 it explains 0.81 of the recorded gap.
- **Does not agree fully: the mean-field gap is smaller than the Gibbs gap at every N.** It
  explains 0.85-0.87 of the gap at N = 16, falling to 0.52-0.62 at N = 256. The remainder,
  MF minus Gibbs, is 0.068, 0.069, 0.061, 0.033, 0.026 (each +-0.005).
- **The remainder falls more slowly than 1/N.** A 1/N remainder starting from 0.068 at N = 16
  would be 0.004 at N = 256, against 0.026 +- 0.005 observed. If the remainder were O(1/N),
  like the gamma term, the explained share would tend to a constant; it falls from 0.86 to 0.56
  instead.
- **Hypothesis 1: fluctuations.** The remainder could be the Gaussian fluctuations around the
  saddle point. They are not in any mean-field solve and are nominally O(1/N) at fixed P and
  D_out. That account does not by itself explain a remainder falling more slowly than 1/N.
- **Hypothesis 2: an N-independent offset** of about 0.02, from the comparison rather than the
  physics, on top of a 1/N part. Neither form fits all five points within +-0.005: an offset
  plus a/N matched at N = 16 and 256 misses N = 32 and 64 by 0.02-0.03.
- **Confound: the denominator convention.** The plan states that its predicted numbers use the
  P -> infinity formula for s_k^2 (fct_experiment_plan.tex, "Theory side": P a^2 (3K + 1) / 12
  = 18.67 for mode 1 here), not the measured 18.82 that `predicted_spectra` uses. That lowers the predicted q = 0 power of mode 1 by 1.07% at every N. If the recorded
  ratios were formed against that prediction, each is about 1.1% too high against the measured
  one used here. The comparison would then carry an N-independent offset of about 0.01 (0.006
  at N = 16, 0.010 at N = 256), which widens the remainder.
- **Confound: the Gibbs sampler's Monte Carlo error is unknown.** It enters every row and could
  be comparable to the +-0.005 rounding.
- **Conclusion.** The finite-gamma saddle point explains most of the exact / predicted gap at
  small N, and a share that falls with N. What the rest is remains open. Settling it needs the
  exact sampler in the repo, with its denominator convention, more digits and an MC error.

## Unresolved

- The Gibbs sampler is off-repo. Its seed, box rule, denominator convention and Monte Carlo
  error are not recorded. The checks above rule out a fixed box and a seed effect, but not the
  other two.
- Whether the remainder is fluctuations, an N-independent offset, or both is open (see above).
