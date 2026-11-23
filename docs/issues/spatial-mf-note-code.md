---
type: infrastructure
complexity: simple
status: in review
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
stationarity and the shared-basis problems (spectra span 3-4 decades; the limit is documented in docs/design.md).
eta = 0.5 is refused on the stationarity problem too, while eta = 0.7 and eta = 0.3 converge; the rows use eta = 0.3
(`CODE_SETTINGS`). L = 1, 2 converge at eta = 1. The reference's own iteration (no acceptance rule) converges at eta = 1.
The saddle point is the same; the default damping is the thing a later item may want to improve.

## What was run
- `PYTHONPATH=$PWD .venv/bin/python latex/notes/scripts/check_linear_meanfield_iteration.py`: 142/142 agree (23 new rows).
- `pytest tests/test_linear_meanfield_note_checks.py`: 2 passed.
- `latexmk -pdf -outdir=build linear_meanfield_iteration.tex` in latex/notes: compiles, 0 undefined references.
- `ruff check` and `ruff format` on the script and the test: clean. fct/ unchanged.
