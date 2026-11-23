---
type: data-science
complexity: complex
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# W1: note section on the spatially embedded linear mean-field solve (finite data)

Part of `docs/issues/spatial-linear-meanfield-program.md` (W1). Branch `spatial-mf-note`, from
`2228bb8` (spatial-linear-mf-plan = main 117473e plus the program file).

## What was asked
A new section of `latex/notes/linear_meanfield_iteration.tex`, after `sec:modes`, deriving in the
code's notation the finite-data mean-field iteration of the linear network with spatial priors,
with the PI's decisions: any symmetric PSD hidden kernel, general K_in and K_out, all depths with
the readout determinant term gamma = D_out/N, and the spectrum the run samples.

## What was done
- `sec:spatial` ("The spatially embedded linear network"): the prior and readout from the network
  (eq:prior-K, eq:readout-K), the action (eq:action-K, eq:Z-K), the eigenmode lemma
  (lem:modes, eq:mode-site, eq:moments-K), (a_K), (b_K), (c_K), per-mode normalisability
  (eq:normalisable-K), the range block and lift (cK-blocks, bK-blocks), the iteration (unchanged),
  the Y = 0 reference (eq:reference-K), the per-(data, spatial)-mode oracle (eq:scalar-K), the
  relations to (a)-(c), eq:master / ansatz_free_kernel and eq:linear-soln / predicted_spectra, and
  the spectrum-source rule (eq:spectrum-source). Abstract, symbols table and checks section
  extended.
- Check rows (`latex/notes/scripts/check_linear_meanfield_iteration.py`, `run_spatial`): a numpy
  reference written from the section alone (`SpatialProblem`, `mode_sites`, `sp_kernels`,
  `sp_tilts`, a damped Picard iteration on the range block, `sp_lift_tilts`), a torch version of
  the action for autograd, dense NP x NP references, and a scipy-root scalar oracle. No `fct`
  solver is called except `solve_linear` (lambda = 1 row), `ansatz_free_kernel` and `solve_mode`
  (the relations), read-only. The rows were written and passing before the prose.
- `tests/test_linear_meanfield_note_checks.py`: the coverage list names the new rows.
- One correction outside the new section, in `sec:learned`: it said that at Y = 0 "(c) gives
  Phi_hat_L = 0" and "for lambda_r = 0 the Y = 0 saddle is the prior". Both hold only at
  gamma = 0 (at Y = 0, (c) gives gamma A, and `reference_saddle` keeps gamma). Now stated so.

## Where the derivation differs from the program's sketch
1. Notation, not substance: Sigma_{l,q} in (a_K) must be lambda_{l,q} Sigma_l (the sketch's
   "lambda_q Sigma_{l,q}(I + T Sigma_{l,q})^-1" is right with that definition). The lambda in
   (b_K) is the spectrum of K_{l+1}, not K_l, and each hidden population has its own spectrum
   (random embeddings are seeded per population index), so lambda carries the layer index.
2. (c_K): y_o is the target rotated into K_out's eigenbasis, y_o = Y e_o, not a column of Y. With
   that, the sketch's (c_K) is right, including gamma/D_out (the readout term is
   (1/2N) sum_o ln det(I + mu_o C_L / alpha), checked against the exact Gaussian integral).
3. The Y = 0 closed form needs gamma = 0 as well as lambda_r = 0: with gamma > 0 the determinant
   term tilts the last layer without data. In general the Y = 0 reference is diagonal in C0's
   eigenbasis (any lambda_r, gamma) and is the scalar oracle at y = 0. The closed form is
   C_l = s0 s^(l-1) prod_k <lambda^2>_k C0, i.e. the K-weighted kernel grows by
   <lambda^2> = Tr K^2 / N per layer, not <lambda>^2.
4. With a general K_out the shared-basis (oracle) condition is stronger than "YY^T diagonal".
   A sufficient condition, the one the rows use, is that each rotated column y_o lies along a
   single data mode u_k. It is not necessary: within each group of equal mu_o the A_o coincide,
   so it is enough that sum_{o in group} y_o y_o^T is diagonal in {u_k}.
5. range(C0) = range(X K_in X^T), smaller than range X if K_in is singular (possible under
   "whitened", never under "penalty", whose floored kernels are positive definite).
6. The relation to eq:master holds for scalar K_out only (eq:master has k1 I), with
   delta = alpha / a_out, B = -Chat_1, Ctilde = C_1 + delta I. Its uniqueness proposition needs
   every lambda_q > 0 on the range block, and gives uniqueness among the normalisable fixed points
   (all Sigma_q > 0) only.
7. predicted_spectra is the L = 1, gamma = 0, shared-basis solution at the run's finite P and N;
   "N -> infinity" enters only through gamma = D_out/N -> 0 (and the validity of mean field).

Everything else in the sketch (per-mode reduction, normalisability per mode with lambda_q > 0,
lambda = 1 limit, iteration and Anderson unchanged) holds as written.

## Acceptance criteria
- [x] Every displayed equation of the new section has a passing row (table in `sec:checks`).
- [x] `tests/test_linear_meanfield_note_checks.py` passes (extended).
- [x] The note compiles.
- [x] ruff check and ruff format clean on the changed .py files.
- [x] No change under `fct/`.

## What was run
- `PYTHONPATH=$PWD python latex/notes/scripts/check_linear_meanfield_iteration.py`: 112/112 rows
  agree (48 new). New-row errors: dense mode reduction <= 4.6e-15; autograd stationarity at
  L = 1, 2, 3 (gamma = 0.3, general K_in, K_l, K_out, singular C0) <= 5.2e-14 in dS/dChat and
  <= 1.2e-15 in dS/dC; lift = full-space (b_K),(c_K) <= 1.3e-14; lambda = 1 vs solve_linear
  <= 1.3e-13; ring L = 1 gamma = 0 vs ansatz_free_kernel 2.7e-15 (penalty and whitened, N = 16,
  P = 8, 3 floored eigenvalues); scalar oracle vs matrix solve <= 9e-14; vs solve_mode 4.7e-16;
  Y = 0 closed form 8.4e-16.
- `pytest tests/test_linear_meanfield_note_checks.py`: 2 passed (69 s).
- `latexmk` with `latex/notes/.latexmkrc`: compiles, no undefined references; the two remaining
  overfull boxes (lines 130 and the old symbols-table row of ||Delta Phi||) predate this work.
- `ruff check`, `ruff format --check` on the two changed .py files: clean.

## For W2 / after merge
The rows compare the note with its own numpy reference. When W2's spectral `LinearProblem` lands,
point `check_spatial_stationarity`, `check_scalar_oracle` and `check_ring_master` at the code
(the numpy reference then becomes the oracle), as the program says.

## Review round 1 (review of 9910dc7: no errors in the equations; these fixes)
1. eq:spectrum-source was effectively untested: on the old ring (ell = 2, min_rel_eig = 1e-6)
   the floor moved C by about 3e-13, so a swapped rule passed at tol 1e-9. Now:
   - the ring has ell = 3 sites and min_rel_eig = 0.05 (11 of 16 hidden eigenvalues floored
     under the penalty), where the two spectra differ by 3.5e-3, and the tolerance is 1e-12;
   - two new rows solve each run with the other parametrisation's spectrum and require a miss
     above 1e-6 (they miss by 1.7e-3);
   - a new row checks that the penalty law is N(0, M^-1): `penalty_matrix(K)` times S_floored^2
     is I (1.4e-14), and another that Population.M is that matrix (exact);
   - the whitened row's label now reports 0 floored eigenvalues.
   Mutation (`sampled_kernel` with the rule swapped, `tmp/swapped_rule.txt`): both
   ansatz_free_kernel rows FAIL at 1.70e-3 (tol 1e-12), and both swap rows FAIL (the "swapped"
   solve then matches to 2e-15); the M and spectrum rows are unaffected, as they should be.
2. "The iteration": the error estimates and the learned part carry over as algorithms, but their
   constants (estimate/error ratio 0.85-5.4 behind LEARNED_ERROR_FACTOR, round-off behind
   LEARNED_FLOOR_EPS) were measured at lambda = 1; the note now says to re-measure them on
   spatial problems (W2).
3. New row: the x_k = 0 null-mode tilts of eq:scalar-K (closed-form recursion and oracle) against
   the lifted matrix solve, L = 1, 2, 3: <= 1.3e-15.
4. The table says the Y = 0, lambda_r = gamma = 0 closed-form rows are close to definitional (at
   zero tilt (a_K) is the prior), the independent content being the dense-prior row.
5. Wording: the abstract says the spatial rows compare with an independent numpy reference, not
   the code; prop:unique gives uniqueness among normalisable fixed points; item 4 above.
6. Naming: the ring's amplitudes are a_in, a_out (the theory's k0, k1 are these over lambda_w);
   alpha, c, s0 and the rate tilt come from fct.meanfield.network_constants.
7. Style: vectorised permutation; a comment on why sp_lift_tilts keeps its own looped (b_K);
   b_rr/b_rn/b_nn in the comprehension; sp_iterate raises if the prior is not normalisable; defs
   instead of assigned lambdas in the spatial code; the coverage list names the dS/dC, range(C0),
   swap, M, null-mode and Y = 0 (gamma > 0) rows.

Rerun: check script 119/119 (55 spatial rows); pytest tests/test_linear_meanfield_note_checks.py
2 passed (18 s); latexmk compiles, no undefined references, only the two older overfull boxes;
ruff check and ruff format --check clean; no change under fct/.

## Merge (PM, 2026-11-23)
Review: adversarial, by a fresh reviewer. Every equation was re-derived and checked against the
code's loss, prior, readout orientation and network_constants. Mutation tests break 6–13 rows
each. Found: the spectrum-source rule was untested (fixed: the swapped rule now fails 4 rows; a
penalty-law row was added), an overclaim about the empirical constants, a missing null-mode row,
and wording. All were fixed in round 1 (7822b0e). PM reran the check script: 119/119 agree.
Follow-ups go to W2: re-point the spatial rows at fct.linear_meanfield once the solver lands, and
re-measure the error-estimate ratio and LEARNED_FLOOR_EPS on spatial problems.
