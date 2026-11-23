---
type: infrastructure
complexity: simple
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Check the spatial note section against the solver code

Section sec:spatial of latex/notes/linear_meanfield_iteration.tex was checked only against an independent
numpy reference in latex/notes/scripts/check_linear_meanfield_iteration.py, because the solver did not exist.
The solver is now in fct/linear_meanfield.py (W2, merged 2026-11-23). Branch `spatial-mf-note-code`, from FCT main 064012f.

## Acceptance criteria
1. Add rows (the numpy rows stay as the reference) comparing fct.linear_meanfield's spatial solve
   (LinearProblem(spatial=SpatialKernels(...)), Spectrum.of, OutputKernel.of, input_kernel, spatial_solution,
   solve_linear) with the note's reference, to about 1e-10 or tighter:
   - the stationarity problem, L = 1, 2, 3 (general K_in, K_l, K_out, singular C0, gamma > 0): C, Chat and the plain Phi;
   - the scalar oracle, L = 1, 2, 3;
   - the ring eq:master rows, penalty and whitened, each with its own spectrum.
2. Update the note where it says no solver implements the spatial case; list the new rows in the check table.
3. Add the rows to the coverage list in tests/test_linear_meanfield_note_checks.py.
4. Run the script, the pytest file, latexmk, ruff check/format.
5. Record this item; mark W1 and W2 done and add W1b in the program file.

## Constants mapping
s0 = prior_scale, g = sqrt(s / s0), alpha, lam_r = rate_tilt, c = learning_prefactor, gamma; K_l -> Spectrum.of(eigenvalues of K_l),
K_out -> OutputKernel.of(K_out), K_in -> input_kernel(X, K_in) (the shared-basis problems give C0 directly as Phi0).
C = Point.Phi = spatial_solution.C; Chat = Point.Phi_hat_new; plain Phi = spatial_solution.Phi.
Reference plain Phi_l = (1/N) sum_q Phi_{l,q} from the reference's mode_sites at the reference solution.
The oracle's plain kernel is the mean over q of its per-mode variances.

## Measured errors (relative, `solve_linear` tol 1e-13; row tolerance 1e-10, ring 1e-12)
| row | L=1 | L=2 | L=3 |
|---|---|---|---|
| C = reference C (spatial_solution) | 9.1e-14 | 1.2e-13 | 1.3e-14 |
| Point.Phi = reference C | 9.1e-14 | 1.2e-13 | 1.7e-14 |
| Phi_hat_new = reference Chat | 1.2e-14 | 2.5e-14 | 1.5e-14 |
| plain Phi = reference | 3.5e-14 | 7.3e-14 | 8.2e-14 |
| scalar oracle c_(l,k) = C | 9.8e-14 | 2.2e-14 | 7.1e-15 |
| scalar oracle h_(l,k) = Phi_hat_new (live modes) | 7.4e-14 | 1.5e-14 | 2.7e-14 |
| scalar oracle mean_q phi = plain Phi | 9.2e-14 | 1.8e-14 | 6.6e-15 |

Ring (L = 1, gamma = 0, N = 16, P = 8) spatial_solution.C + (alpha/a_out) I = ansatz_free_kernel: 1.7e-16 penalty
(11 of 16 eigenvalues floored), 1.7e-16 whitened.

The code and the reference agree everywhere; no tolerance was loosened.

## Finding
At L = 3 the default eta = 1 is refused (LinearIterationError, damping below linear_eta_min) on both the
stationarity and the shared-basis problems; eta = 0.5 is refused on the stationarity problem too, while eta = 0.7
and eta = 0.3 converge. L = 1, 2 converge at eta = 1. The order is non-monotonic in eta, which suggests fragility in
the acceptance rule; depth is possibly the driver. The width of the spectrum is not the cause: lambda_max/lambda_min
of the hidden kernels is 3.4e4 at L = 1 (converges), 4.2e3 and 5.4e2 at L = 2 (converges), 1.1e3, 1.6e2 and 1.0e2 at
L = 3 (refused). The L = 3 rows use eta = 0.3 (`CODE_SETTINGS`); the saddle point is the same. The PI wants 1-2
hidden layers first, so the default path is exercised by separate rows at L = 1, 2 (default settings, eta = 1).

Scope note: the scalar-oracle rows hand the code the pre-rotated Y with K_out = diag(mu), so the output rotation is
exercised only by the stationarity rows (general K_out).

## Review round 1 (6711140; mutations A-E all caught)
Fixes: the wrong causal claim above; the stale "to be re-measured" sentence in the note (now the measured
error-estimate / true-error ratio: 0.89-2.65 on spatial problems under Anderson per W2's review, 1.09-2.99 on this
note's stationarity problems, inside the 0.85-5.4 band; LEARNED_FLOOR_EPS not re-measured on spatial problems); the
plain-kernel dictionary entry (1/N)<H H^T>; the script comment scoping; `code_problem` fails loudly when Y or K_out is
missing; `tt` renamed `as_f64`; `ring_problem` returns a `RingProblem` NamedTuple; the repeated sentence in the
note's spatial intro.
New rows (10): default settings (eta = 1) C and Chat at L = 1, 2: 4.0e-14, 5.9e-15 (L=1), 5.3e-14, 1.2e-14 (L=2);
scalar oracle, off-diagonal part of C, Chat, plain Phi in the U basis (normalised by the oracle): 7.0e-16, 6.9e-16,
4.6e-15 (L=1,2,3); plain Phi of the x_k = 0 mode: 9.2e-18, 1.6e-17, 1.4e-17.

## What was run
- `PYTHONPATH=$PWD .venv/bin/python latex/notes/scripts/check_linear_meanfield_iteration.py`: 152/152 agree (33 new rows).
- `pytest tests/test_linear_meanfield_note_checks.py`: 2 passed.
- `latexmk -pdf -outdir=build linear_meanfield_iteration.tex` in latex/notes: compiles, 0 undefined references.
- `ruff check` and `ruff format` on the script and the test: clean. fct/ unchanged.

## Merge (PM, 2026-11-23)
Review: a fresh reviewer found the code rows a genuine, independent comparison; five
mutations of the solver were each caught by 2–21 rows. Fixed in round 1 (7afc7b0):
- the η = 1 failure is stated as fact (the spectrum's width is not the cause);
- the stale re-measure sentence is replaced with the measured error-estimate ratios;
- the dictionary typo (⟨H_l H_lᵀ⟩/N) and a stale comment are fixed;
- code_problem now fails loudly when a raw input is missing;
- rows added: the default settings (η = 1) at L = 1, 2, and the off-diagonal and x_k = 0 checks.
PM reran the check script: 152/152 agree.
