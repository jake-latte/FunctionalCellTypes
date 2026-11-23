---
type: data-science
complexity: complex
status: in review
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
4. The shared-basis (oracle) condition with a general K_out is stronger than "YY^T diagonal":
   each rotated column y_o must lie along a single data mode u_k.
5. range(C0) = range(X K_in X^T), smaller than range X if K_in is singular (possible under
   "whitened", never under "penalty", whose floored kernels are positive definite).
6. The relation to eq:master holds for scalar K_out only (eq:master has k1 I), with
   delta = alpha / a_out, B = -Chat_1, Ctilde = C_1 + delta I. Its uniqueness proposition needs
   every lambda_q > 0 on the range block.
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
