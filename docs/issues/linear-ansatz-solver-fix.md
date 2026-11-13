---
type: data-science
complexity: simple
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Fix the linear-ansatz solver notebook (unique physical root, correct normalisation and q-grid)

`notebooks/linear_ansatz_solutions.ipynb` solves eq:linear-soln of `latex/sections/02_renormalisation_group.tex` for each data mode mu, with a feedback-strength parameter gamma multiplying the target:

    1 - delta/c = (1/N) sum_q c h_q / (c^2 - gamma^2 sY2hat h_q),   h_q = lam_q^2 sX2hat / (1 + r lam_q sX2hat)   (sigma = 0)
    d_q = (c^2 h_q / lam_q) / (c^2 - gamma^2 sY2hat h_q),   delta = P n / (k beta)

and plots c^mu against gamma. The PI sees "massively degenerate" solutions for c. Diagnosis:

1. **Wrong physical-branch criterion (the degeneracy).** f(c) has a pole at c = gamma sYhat sqrt(h_q) for every q, and a root between every pair of adjacent poles. The code accepts any root with c > 0. The physical branch is d_q > 0 for all q, i.e. c > gamma sYhat sqrt(max_q h_q); there f is strictly increasing from -inf to 1, so the root is UNIQUE (and exists for delta > 0). Under the ansatz the modes are decoupled, so there are no bifurcations: the multistart is unnecessary.
2. **Normalisation.** The tex has (1/N) sum_q, N = number of neurons = number of Fourier modes = Nd^d. The code divides by V = (Nd a)^d. (1/N) sum_q -> a^d int_BZ d^dq/(2 pi)^d.
3. **q-grid.** Fourier modes of a periodic lattice of Nd sites, spacing a, are q = 2 pi n / L in FFT ordering: `2 pi fftfreq(Nd, d=a)` per dimension, covering [-pi/a, pi/a).
4. **h uses sY instead of sX** in its denominator; it must be sX.
5. **Newton has no iteration cap and no bracket**; replace with `fct.linear_theory.physical_root` (bisection on the physical branch).
6. **Plot bugs:** the data-spectrum panel draws sx for both bars; the 3D scatter had mismatched shapes and drew only 3 gamma values.
7. **lam(q) convention (flag only):** lam_q = lam0 exp(-q^2 / (2 l^2)) is kept; the real-space Gaussian kernel of width l has spectrum lam0 exp(-l^2 q^2 / 2). They agree at l = 1.

## Plot requirements
PI's layout kept; every gamma drawn as a curve; 3D box aspect with gamma as the long axis; the pole gamma sYhat sqrt(max h) shown per mode.

## Acceptance criteria
- Isotropic ground truth (lam_q constant): the solver recovers the closed-form root to relative 1e-10, for several (gamma, sX, sY, r, delta) incl. gamma = 0 and sX != sY.
- Uniqueness: c above the pole, residual ~0, d_q > 0, for gamma in {0, 0.5, 1, 2} on the notebook lattice.
- q-grid: Nd^d modes, symmetric, (1/N) sum_q lam_q equals the real-space kernel diagonal.
- Notebook executes headless in well under a minute; figure saved to `tmp/linear_ansatz_solutions.png`; ruff clean.

## Findings

What the fix changed in `notebooks/linear_ansatz_solutions.ipynb`, and why (the seven points above):

1. The root is the unique physical one: `fct.linear_theory.ansatz_solution` solves each mode and gamma with the bracketed `physical_root` above the pole gamma sYhat sqrt(max h). Roots between poles exist (a test shows one) but are not physical. The multistart is gone.
2. The sum is (1/N) with N = Nd^d modes; the continuum limit is a^d int_BZ d^dq/(2 pi)^d.
3. `lattice_q` gives the FFT-ordered grid 2 pi fftfreq(Nd, a) per dimension.
4. h uses sXhat^2 in its denominator (hidden while sX = sY).
5. Newton, with no cap or bracket, is replaced by bisection.
6. Plots: the data panel draws sY for the second bar; the 3D panel draws every gamma as a curve with the pole dashed; the layout went from 2x2 to 2x3 with a new top-right panel of c minus the pole on a log axis, because c sits within 1e-3 of the pole and the two curves overlap on a linear axis. The 3D axes are placed explicitly so gamma uses the figure width.
7. Flag, unchanged: lam = lam0 exp(-q^2 / (2 l^2)) is the spectrum of a real-space Gaussian of width 1/l (a test checks this); the width is l only if written exp(-l^2 q^2 / 2). The two agree at l = 1.

With sx = sy = [1, 1] the two modes coincide, so c^1 = c^2 and the 3D curve is the diagonal.

## Review

A correctness and style review found 11 findings: a merge collision with the PI's untracked notebook (handled by the PM with a backup); the 3D panel not full-width; c indistinguishable from the pole; unvalidated helper inputs; vacuous uniqueness and q-grid tests; format; the changelog cell; a relative tmp path; a weak notebook test; and module conventions. All are fixed. A confirmation review verified that the tests fail on deliberately broken code (the old spurious-root solver, sY in h, the wrong lam convention, 1/V, a missing 2 pi) and found 3 low edge cases (empty inputs, non-finite r, delta = 0 at the boundary), fixed in this commit series.
