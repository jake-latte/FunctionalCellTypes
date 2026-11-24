---
type: data-science
complexity: complex
status: done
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
  - `mode_power(solution, lam, U)`: D[k, q] = u_k^T V_r Phi_{j(q)} V_r^T u_k, with each
    lambda_q matched to one of the solution's distinct values (relative 1e-12). A round-off
    zero the solve dropped gets power 0; any other mismatch raises. It also raises unless the
    solve is diagonal in U, i.e. its range lies in span(U) and the moments are diagonal there
    (`DIAGONAL_RTOL` 1e-9; measured 4e-13 on the presets).
  - `theory_spectra(cfg, dataset, solution)`: the same mapping in the ring theory's frame and
    spectrum.
  - `solve_spectra(cfg, dataset, gamma=None, tol=None) -> RingSolve(D, gamma)`: the solve,
    optionally at another gamma, returned with the gamma it was solved at.
  - `identity_error(solved, predicted, lam)`: the relative error over the frequencies whose
    lambda_q is not at round-off, and the predicted power share on the ones that are.
  - `compare_statistics(law, solved, predicted)`: the ring statistics as ratios.
- `tests/test_ring_meanfield.py` (17 tests):
  - the mapping on hand-built solutions (a rotated frame, a dropped zero, refusals);
  - the diagonal-in-U check: off-diagonal moments, a range outside the frame, and a Gaussian
    teacher on the tiny ring;
  - `identity_error`;
  - the gamma = 0 identity on all six preset settings (rtol 1e-8);
  - the sign of the readout term and the returned gamma;
  - the comparison rows.
- `scripts/ring_theory_vs_predicted.py` (one function per table) writes
  `docs/results/ring_meanfield_vs_predicted_2026-11/ring_meanfield_vs_predicted.{csv,md}`.
- `docs/results/ring_meanfield_vs_predicted_2026-11.md`: the results note.

## Results
- **gamma = 0 identity**, max |D_solve / D_pred - 1|; its size is set by the solver's residual
  tolerance (1e-10) and falls to 1e-14 or below at tolerance 1e-13:
  - linear_ring_tiny, 4 settings: 2.7e-11;
  - linear_ring and linear_ring_equivalence: 1.5e-12;
  - the N-scan: at most 6.2e-10;
  - the plan's N 64 geometry: 1.5e-11, leaving out the 27 round-off eigenvalues, whose predicted
    power share is at most 2.7e-13.
- **What the identity does not test.** The solve and `predicted_spectra` share `sampled_spectrum`
  (lambda_q and the DFT order) and `theory_frame` (U), so an error in either cancels. The
  per-mode equation is already checked against `solve_mode` to 4.7e-16. What the identity adds
  is the config-level wiring.
- **Solve / predicted at the presets' gamma.**
  - linear_ring_tiny (gamma 0.25): q = 0 power of mode 1 0.947, band ratio 0.966, R(2)/R(0)
    of mode 1 0.988, the rest 0.99-1.00.
  - linear_ring and its penalty twin (gamma 1/128): q = 0 power 0.984, every shape statistic
    0.997-0.9996.
  - The two parametrisations agree.
- **N-scan, q = 0 power of mode 1.** The mean field gives 0.60, 0.76, 0.87, 0.93, 0.97 against
  Gibbs 0.53, 0.69, 0.81, 0.90, 0.94.
  - Share of the gap explained: 0.85-0.87 at N = 16, falling to 0.52-0.62 at N = 256 (the
    ranges are from the +-0.005 rounding of the Gibbs ratios).
  - The remainder (0.068 down to 0.026) falls more slowly than 1/N. A 1/N remainder would be
    0.004 at N = 256.
  - Its origin is open. The note states two hypotheses: Gaussian fluctuations, which are
    nominally O(1/N) and so in tension with the slow fall; and an N-independent offset.
- **Geometry checks.**
  - The repo records the Gibbs numbers (7d925f7, bf807ec) without seed, box rule, chain count
    or MC error.
  - The plan's tiny geometry and box = N rule match what this item assumes.
  - A fixed box = 16 is ruled out: the mean-field ratio would saturate at 0.66.
  - Data seeds 0-4 move the mean-field ratio by at most 0.021 at N = 16 and 0.0016 at N = 256.
- **Open confounds.**
  - The plan's formula-s_k^2 denominator lowers the prediction by 1.07% at every N, an
    N-independent offset of about 0.01.
  - The Gibbs MC error is unknown.
- **Second data points**, on the plan's N 64, n 8 geometry:
  - at beta 10 the solve explains 0.81 of the recorded 0.57 gap;
  - at beta 0.25 it reverses the sign of the data effect (3.1% below the prior) as the recorded
    exact result does (about 5%).
  - On linear_ring_tiny at beta 0.25 the solve is 4.6% below the prior, where
    `predicted_spectra` is 0.8% above.

## What was run (each round)
- `pytest tests/test_ring_meanfield.py tests/test_linear_theory.py tests/test_linear_ring.py
  tests/test_linear_spatial.py`: 146 passed in round 2.
- `ruff check` and `ruff format --check` on the new files.
- The full suite was not run: no existing fct module changed.
- `python scripts/ring_theory_vs_predicted.py` (about 25 s on CPU), with the outputs regenerated
  and committed.

## Review rounds
- **Round 1** (review of e3f318f: code correct, fix first; the fixes were mostly to the
  documents).
  - The note states the remainder's origin as hypotheses, with the 1/N tension and the offset
    alternative.
  - Geometry checks and confounds recorded; shares quoted with their rounding range.
  - Diagonal-in-U check added and tested, including a Gaussian teacher.
  - The note says what the identity does not test.
  - Wording: "set by the solver's residual tolerance"; one runtime throughout.
  - beta = 0.25 tables added: the tiny ring, and the plan's own N 64, n 8 geometry, where the
    recorded beta 0.25 and 0.57 results were measured.
  - The IDENTITY_RTOL comment now gives its reason; `markdown()` is split into one function per
    table; `solve_spectra` returns gamma, so the script does not rebuild the problem.
  - Found while adding the plan geometry: its smooth kernel has eigenvalues at round-off, which
    gave a NaN identity error (0/0). `identity_error` now leaves those frequencies out and
    reports their power share.
  - API note: `solve_spectra` now returns `RingSolve(D, gamma)`; the reviewer's
    tmp/review-w6a/geom.py and perq.py need `.D`.

## Unresolved
- The off-repo Gibbs sampler's seed, box rule, denominator convention and MC error are not
  recorded.
- Whether the remainder is fluctuations, an N-independent offset, or both is open. Settling it
  needs the sampler in the repo with more digits and an MC error.

## Merge (PM, 2026-11-24)
Review: adversarial, by a fresh reviewer. The code is correct, the outputs reproduce byte for
byte, and the γ=0 identity is a genuine check. Fix first, on the documents:
- the fluctuation account was stated as a finding although the note's own N-scan argues against a
  pure 1/N remainder;
- the geometry checks and confounds (denominator convention, Gibbs Monte Carlo error) were not
  recorded.
All were fixed in round 1 (ef43dbe), which also added a diagonal-in-U check and the plan geometry's
β=0.25/β=10 points. PM reran test_ring_meanfield and test_linear_ring: 36 passed. Only a new module
(fct/ring_meanfield.py) was added under fct/.
Open (for the PI): the off-repo Gibbs sampler's settings and Monte Carlo error. Distinguishing
fluctuations from an N-independent offset needs that sampler in the repo.
