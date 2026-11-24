# The ring mean-field solve against `predicted_spectra` (2026-11)

The exact finite-data spatial mean-field solve (`fct.linear_meanfield`, built from the config by
`fct.meanfield.config_linear_problem`) compared with the ring theory's `predicted_spectra` on the
linear-ring presets. Reproduce with

    uv run python scripts/ring_theory_vs_predicted.py

which writes `ring_meanfield_vs_predicted_2026-11/ring_meanfield_vs_predicted.{csv,md}`
(CPU, about 20 s). No SGLD ensembles enter here.

## How the solve is read as spectra

`spatial_solution` returns, for each distinct hidden eigenvalue lambda_j, the second moment
Phi_j of the spatial modes with that eigenvalue, on the range basis V_r (P x r, r = K here). The
tuning-map power the spectrum monitor measures at frequency q, for latent direction u_k, is

    D[k, q] = u_k^T V_r Phi_{j(q)} V_r^T u_k,    lambda_{j(q)} = lambda_q,

with U the ring theory's frame (`theory_frame`) and lambda_q in DFT order from
`network_parameters`, which takes it from the same `sampled_spectrum` as the solve, so the match
is exact (`fct.ring_meanfield.mode_power`, `theory_spectra`, `solve_spectra`). Under the
orthonormal teacher every matrix of the solve is diagonal in U, so this is the full solution,
not a projection of it.

## gamma = 0: the identity holds

With the readout determinant term switched off (gamma = 0), the solve's spectra equal
`predicted_spectra` on every (mode, q) of every setting:

| setting | N | P | beta | max abs(D_solve / D_pred - 1) |
|---|---|---|---|---|
| linear_ring_tiny, all 4 settings (penalty and whitened) | 16 | 32 | 0.25 | 2.7e-11 |
| linear_ring (whitened) | 512 | 256 | 10 | 1.5e-12 |
| linear_ring_equivalence (penalty) | 512 | 256 | 10 | 1.5e-12 |
| smoke geometry at beta 10, N = 16 ... 256, both paths | 16-256 | 32 | 10 | at most 6.2e-10 |

The errors are the solver's residual tolerance (linear_tol 1e-10); at linear_tol 1e-13 the
preset errors fall to 1e-14 or below. So `predicted_spectra` is exactly the shared-basis, L = 1,
gamma = 0 saddle point of the finite-P, finite-N action, as the note
(linear_meanfield_iteration.tex, sec:spatial) states.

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

The statistics are over the frequencies the ring analysis keeps (`unfloored_frequencies`). The
readout term is a positive tilt (gamma / D_out) sum_o mu_o A_o on the last layer, so it lowers
every mode's power, most at the coarse frequencies where lambda_q is largest; the shape
statistics move by a fraction of a percent on linear_ring and by up to 1.3% (R(2)/R(0) of mode
1) and 3.4% (the band ratio) on the tiny ring. The two parametrisations give the same ratios: the
floor changes only the floored frequencies, which the statistics leave out and which carry
almost no power. These are relative shifts; whether they matter for a run is a question of
their size against the runs' SEs, which W6b takes up with the ensembles.

## N-scan on the smoke geometry at beta 10: the Gibbs gap

linear_ring_tiny with beta 10 and box = N (length scale 2 sites), P = 32, m = n = 4, K = 2, the
preset's data seed. q = 0 power of mode 1, solve at gamma = 4 / N over `predicted_spectra`,
beside the exact (Gibbs-sampler, off-repo) exact / predicted ratios of
docs/issues/linear-ring-presets.md:

| N | gamma | mean field (penalty) | mean field (whitened) | Gibbs (exact) | 1 - MF | 1 - Gibbs | (1 - MF) / (1 - Gibbs) |
|---|---|---|---|---|---|---|---|
| 16 | 0.25 | 0.5975 | 0.5975 | 0.53 | 0.402 | 0.47 | 0.86 |
| 32 | 0.125 | 0.7590 | 0.7590 | 0.69 | 0.241 | 0.31 | 0.78 |
| 64 | 0.0625 | 0.8712 | 0.8712 | 0.81 | 0.129 | 0.19 | 0.68 |
| 128 | 0.03125 | 0.9334 | 0.9334 | 0.90 | 0.067 | 0.10 | 0.67 |
| 256 | 0.01562 | 0.9662 | 0.9662 | 0.94 | 0.034 | 0.06 | 0.56 |

## What agrees and what does not

- Agrees: at gamma = 0 the exact spatial solve reproduces `predicted_spectra` to the solver
  tolerance on every setting of the three ring presets. The mapping from the solve's per-mode
  range blocks to the theory's D is exact.
- Agrees in sign and order: the readout term pulls the q = 0 power of mode 1 below
  `predicted_spectra`, as the Gibbs sampler does, and its effect falls as 1/N at large N (1 - MF nearly halves
  with each doubling of N: 0.40, 0.24, 0.13, 0.067, 0.034).
- Does not agree fully: the mean-field gap is smaller than the Gibbs gap at every N. It
  explains 86% of the gap at N = 16 and a falling share at larger N (56% at N = 256). The
  remainder, Gibbs minus mean field, is 0.07, 0.07, 0.06, 0.03, 0.03, which shrinks more slowly
  than 1/N on these numbers. The Gibbs ratios are given to two digits, so at N = 128 and 256 the
  remainder is known only to about +-0.005 and its rate cannot be fixed from them.
- So the finite-gamma saddle point explains most, but not all, of the 0.53-0.94 exact /
  predicted ratio. What it leaves out is beyond the saddle point: the Gaussian fluctuations
  around it, which are also O(1/N) at fixed P and D_out, are not in any mean-field solve.

## Unresolved

- The Gibbs sampler is off-repo and its geometry is recorded only as "the smoke geometry at
  beta 10". This comparison assumes linear_ring_tiny's data seed and P = 32 at every N with the
  length scale fixed at 2 sites (box = N). If the sampler used another seed or scaled the box
  differently, the remainder above is partly a geometry difference.
- Whether the remainder is the fluctuation (one-loop) correction needs either the exact sampler
  in the repo with more digits, or the one-loop term computed; neither is in this item.
