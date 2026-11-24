---
type: data-science
complexity: complex
status: in review
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# The spatial mean-field solve against predicted_spectra on the rings

W6a of docs/issues/spatial-linear-meanfield-program.md (the PI: "rings first"). The SGLD
comparison is W6b, after W5.

## Criteria
1. Ground truth first: at gamma = 0 the solve's tuning-map spectrum per (latent mode, spatial
   frequency) reproduces `predicted_spectra`'s D (K x N) to 1e-8 on linear_ring_tiny and
   linear_ring (every setting, penalty and whitened as the presets have them), through a small
   pure mapping from `spatial_solution`'s per-mode range blocks, tested first. If it does not,
   stop and report.
2. At the presets' own gamma = D_out / N: solve / predicted for lag1, lagl, band, ratio and the
   q = 0 power of mode 1, per setting; and an N-scan of the smoke geometry at beta 10
   (N = 16 ... 256) set against the Gibbs-sampler ratios 0.53, 0.69, 0.81, 0.90, 0.94.
3. Deliver a reproducible script writing a CSV and a markdown table, a results note, tests.

## What was built
- `fct/ring_meanfield.py` (new; no existing module changed):
  - `mode_power(solution, lam, U)`: D[k, q] = u_k^T V_r Phi_{j(q)} V_r^T u_k, each lambda_q matched
    to the solution's distinct value (relative 1e-12; a dropped round-off zero gets power 0; any
    other mismatch raises).
  - `theory_spectra(cfg, dataset, solution)`: the same in the ring theory's frame and spectrum.
  - `solve_spectra(cfg, dataset, gamma=None, tol=None)`: the solve, optionally at another gamma.
  - `compare_statistics(law, solved, predicted)`: the ring statistics as ratios.
- `tests/test_ring_meanfield.py`: the mapping on hand-built solutions (known answers, a rotated
  direction, a dropped zero, refusals), the gamma = 0 identity on all six preset settings
  (rtol 1e-8), the sign of the readout term, the comparison rows.
- `scripts/ring_theory_vs_predicted.py` writes
  `docs/results/ring_meanfield_vs_predicted_2026-11/ring_meanfield_vs_predicted.{csv,md}`.
- `docs/results/ring_meanfield_vs_predicted_2026-11.md`: the results note.

## Results
- gamma = 0 identity: max |D_solve / D_pred - 1| = 2.7e-11 (linear_ring_tiny, 4 settings),
  1.5e-12 (linear_ring, linear_ring_equivalence), at most 6.2e-10 on the N-scan; it is the
  solver tolerance (1e-10), and 1e-14 or below at tolerance 1e-13.
- At the presets' gamma, solve / predicted: linear_ring_tiny (gamma 0.25) q = 0 power of mode 1
  0.947, band ratio 0.966, R(2)/R(0) mode 1 0.988, the rest 0.99-1.00; linear_ring and its
  penalty twin (gamma 1/128) q = 0 power 0.984, every shape statistic 0.997-0.9996. The two
  parametrisations agree.
- N-scan, q = 0 power of mode 1: mean field 0.60, 0.76, 0.87, 0.93, 0.97 against Gibbs 0.53,
  0.69, 0.81, 0.90, 0.94. The readout term explains 86% of the gap at N = 16 and 56% at
  N = 256; the remainder (0.07 down to 0.03) is beyond the saddle point (fluctuations), or a
  difference in the off-repo sampler's geometry, which is not recorded precisely.

## What was run
- `pytest tests/test_ring_meanfield.py` (13 passed), `tests/test_linear_theory.py`,
  `tests/test_linear_ring.py`, `tests/test_linear_spatial.py`; `ruff check` and
  `ruff format --check` on the new files. The full suite was not run: no existing fct module
  changed.
- `python scripts/ring_theory_vs_predicted.py` (about 20 s on CPU).

## Unresolved
- The geometry of the off-repo Gibbs sampler (seed, box scaling) is assumed, not known.
- Whether the remaining gap is the one-loop fluctuation correction is open.
