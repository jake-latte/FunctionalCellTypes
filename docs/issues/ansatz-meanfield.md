---
type: data-science
complexity: complex
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# The ansatz-restricted mean-field solve: Φ diagonal in a fixed basis, and its distance from the general solve

Item 3 of `linear-variants-program`. For the iid prior and phi = id, restrict every layer's kernel
Φ_l (and conjugate Φ̂_l) to be diagonal in a fixed orthonormal basis U of the P-dimensional data
space. PI decision Q4: the basis is the eigenbasis of XXᵀ (which carries the prior); YYᵀ's
eigenbasis is reported as an alternative. The action is the solver's current one, including the
readout gain c_r and the determinant term (γ/2) log det(αI + Φ_L).

## Interfaces
- `fct/ansatz_meanfield.py` (pure): the per-mode equations (`mode_kernel`, `mode_inner_tilt`,
  `mode_last_tilt`, `first_layer_kernel`), the bases (`ansatz_basis`, `eigenbasis`, `decouples`),
  `solve_ansatz(prob, U, settings) -> AnsatzResult` (per-layer per-mode φ and h, the reconstructed
  Φ_l = U diag(φ_l) Uᵀ, the history), `ansatz_distance(general, ansatz, prior=None)` and
  `compare_bases(prob, settings)`.
- `fct.meanfield.linear_problem(...)` and `config_linear_problem(cfg, dataset)`: the exact solve's
  `LinearProblem` built by the exact solve's own code (`_make_problem`, `solve_settings`), so α_eff,
  c, γ, the points and the gain are identical by construction. `run_meanfield`'s refusals moved into
  `_run_settings`, which both use.
- `scripts/ansatz_meanfield_table.py`: the distance table on a preset.

## The restricted problem
With Φ_l = U diag(φ_l) Uᵀ, Φ̂_l = U diag(h_l) Uᵀ the gradient of the action in (φ, h) is the
diagonal (in U) of the general gradient. So the restricted stationary point solves, per mode,
(a_k) φ_l = σ_l / (1 + t_l σ_l), (b_k) h_l = s t_{l+1} / (1 + s φ_l t_{l+1}),
(c_k) h_L = -2c y / (α + φ_L)² + γ / (α + φ_L), with t = h + λ_r, σ_1 = s0 x, σ_l = s φ_{l-1},
x = diag(UᵀΦ0U), y = diag(UᵀYYᵀU). These are the note's per-mode equations
(`linear_meanfield_iteration.tex`, Section sec:modes) with the targets' diagonal in U.

- **The XXᵀ basis**: U diagonalises Φ0, so the modes decouple completely. That is 2L scalar
  equations per mode (one scalar equation in φ_L by shooting, which is how the test checks them).
- **The YYᵀ basis**: Φ0 is not diagonal there, so the first layer couples the modes. Its (a) is the
  diagonal of the general site kernel, φ_1 = diag(Uᵀ Σ_1 (I + T_1 Σ_1)⁻¹ U), with T_1 = U diag(t_1) Uᵀ,
  evaluated on Φ0's range. Layers 2..L and (b), (c) stay per mode. So "one equation per mode" holds
  exactly only in the XXᵀ basis. In the YYᵀ basis this is still the stationary point of the
  restricted action, not an approximation to it.
- **The YYᵀ basis is a modelling choice beyond YYᵀ**: YYᵀ has rank at most D_out, and its null
  span is completed by Φ0's eigenvectors there (the tie-break below). Another rotation of that span
  is another ansatz. On a random problem with range Y not inside range X, rotating it moved Φ_L by
  27–29% (review probe p3). When range Y ⊆ range X the span carries no kernel and the choice is
  immaterial. That is the case for every linear teacher, where both ranges are range Z: on
  linear_variants_finite (rank 3) the effect is about 7e-16.
- **Degenerate spectra**: eigh's basis of a degenerate span is arbitrary. The null space of an
  orthonormal teacher's XXᵀ (P − K zeros) is one, and so is any repeated eigenvalue. Inside such a
  span, U is rotated to diagonalise the other matrix (`eigenbasis`, DEGENERATE_RTOL = 1e-10), so
  that commuting matrices get a shared basis.
- **Iteration**: the exact solver's rules (start at h = 0, halve η, the residual window, the
  infinite-residual guard), on (L, P) vectors. Where the general iteration stays diagonal, the two
  take the same path. A sweep costs O(L P).

## Acceptance criteria (synthetic first)
- [x] When XXᵀ and YYᵀ commute, the ansatz solve equals the general exact solve to 1e-8 relative in
  every layer, at L 1, 2, 3, γ 0, 1/8, 1, both readouts (and both bases).
- [x] The per-mode equations are checked per mode against an independent scalar root solve
  (brentq on a backward shooting from φ_L).
- [x] On non-commuting data (Gaussian teacher), the distance from the general solve is > 0 for both
  bases, and the ansatz is a stationary point of the restricted action (autograd).
- [x] The table on `linear_variants_finite` (below).
- [x] The slow regime is reported (below).
- [x] design.md section; full suite green; ruff adds no errors.

## Results

### Commuting data (tests/test_ansatz_meanfield.py)
Data: P = 10, D_in = 6, Y Yᵀ diagonal in XXᵀ's eigenbasis, with targets on four modes that carry no
input. λ_r = 0.2, g = 1.1, β = 40, and α and c derived from the network with each readout. Tolerance
1e-13 for both solves. Worst relative distance over the 18 (L, γ, readout) cases, the larger of the
kernel (any layer) and the predictor:

| basis | L = 1 | L = 2 | L = 3 |
|---|---|---|---|
| xx | 4.9e-16 | 2.4e-15 | 2.6e-13 |
| yy | 2.0e-15 | 3.0e-15 | 2.6e-13 |

A repeated XXᵀ eigenvalue (three equal) is resolved by YYᵀ, and then the solves agree to 1e-8 too.

**Per mode**: every mode with input is a root of the shooting function, which runs backwards
through (c), (a) solved for σ and (b) and is root-found by brentq in [0.999, 1.001] φ_L. They agree
to 1e-10 relative at L 1, 2, 3 (γ = 1/8, sqrt_D_over_N). Modes without input carry φ = 0. Their
tilts follow the null recursion h_L = -2cy/α² + γ/α, h_l = s(h_{l+1} + λ_r), to 1e-12.

### Non-commuting data
Gaussian teacher, P 12, D_in 4, D_out 3, K 3, β 10, γ 1/8, ‖[Φ0, YYᵀ]‖ above 1e-2 of
‖Φ0‖‖YYᵀ‖. Both bases are more than 1e-6 from the general solve in every layer and in the
predictor (L 1, 2). The autograd gradient of the restricted action, written with P × P matrices and
slogdet, is below 1e-10 of the kernels' scale (∂/∂h) and of the tilts' scale (∂/∂φ) at the solution.

### linear_variants_finite (`scripts/ansatz_meanfield_table.py`)
Config per setting from `setting_config`. Data from `make_dataset` in the run's dtype (float32,
the data the networks train on), solved in float64 on all P = 256 points with the preset's solver
settings (linear_tol 1e-10). Columns:
- "dist": max over layers of ‖Φ_a − Φ_g‖ / ‖Φ_g‖ (L = 1 here);
- "of learned": ‖Φ_a − Φ_g‖ / ‖Φ_g − Φ_prior‖, where Φ_prior is the Y = 0 saddle point;
- "predictor": ‖f_a − f_g‖ / ‖f_g‖, with f = Φ(αI + Φ)⁻¹Y on the training points;
- "commutator": ‖[XXᵀ, YYᵀ]‖ / (‖XXᵀ‖‖YYᵀ‖).

The data do not depend on N, so only γ = 16/N changes along N. Each setting takes 0.1 to 0.2 s.
The table is abridged from the script's output: task labels shortened, numbers to two
significant figures (the MSEs as printed).

| task | N | γ | commutator | sweeps g / xx / yy | dist xx | dist yy | of learned xx | of learned yy | predictor xx | predictor yy | mse g | mse xx | mse yy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (i) | 128 | 0.125 | 3.2e-08 | 33 / 33 / 33 | 5.3e-08 | 1.9e-07 | 1.9e-07 | 6.7e-07 | 1.6e-08 | 6.3e-08 | 0.033601 | 0.033601 | 0.033601 |
| (i) | 256 | 0.0625 | 3.2e-08 | 36 / 36 / 36 | 5.2e-08 | 1.9e-07 | 1.9e-07 | 6.9e-07 | 1.6e-08 | 6.3e-08 | 0.032268 | 0.032268 | 0.032268 |
| (i) | 512 | 0.03125 | 3.2e-08 | 37 / 37 / 37 | 5.1e-08 | 1.9e-07 | 1.9e-07 | 7.1e-07 | 1.5e-08 | 6.2e-08 | 0.031622 | 0.031622 | 0.031622 |
| (i) | 1024 | 0.01562 | 3.2e-08 | 38 / 38 / 38 | 5.1e-08 | 1.9e-07 | 1.9e-07 | 7.1e-07 | 1.5e-08 | 6.2e-08 | 0.031304 | 0.031304 | 0.031304 |
| (ii) | 128 | 0.125 | 0.11 | 78 / 50 / 80 | 0.088 | 0.18 | 0.32 | 0.66 | 0.029 | 0.058 | 0.033723 | 0.034624 | 0.031572 |
| (ii) | 256 | 0.0625 | 0.11 | 89 / 55 / 93 | 0.085 | 0.18 | 0.32 | 0.69 | 0.027 | 0.058 | 0.032464 | 0.033316 | 0.030277 |
| (ii) | 512 | 0.03125 | 0.11 | 96 / 58 / 100 | 0.084 | 0.18 | 0.32 | 0.70 | 0.027 | 0.058 | 0.031853 | 0.032681 | 0.029650 |
| (ii) | 1024 | 0.01562 | 0.11 | 100 / 59 / 105 | 0.083 | 0.18 | 0.32 | 0.71 | 0.026 | 0.057 | 0.031552 | 0.032369 | 0.029341 |
| (iii) | 128 | 0.125 | 4.6e-08 | 29 / 29 / 29 | 1.2e-08 | 6.9e-08 | 4.5e-08 | 2.5e-07 | 5.4e-09 | 3.8e-08 | 0.036698 | 0.036698 | 0.036698 |
| (iii) | 256 | 0.0625 | 4.6e-08 | 32 / 32 / 32 | 1.2e-08 | 6.9e-08 | 4.5e-08 | 2.6e-07 | 5.2e-09 | 3.8e-08 | 0.035834 | 0.035834 | 0.035834 |
| (iii) | 512 | 0.03125 | 4.6e-08 | 33 / 33 / 33 | 1.2e-08 | 6.9e-08 | 4.5e-08 | 2.7e-07 | 5.1e-09 | 3.8e-08 | 0.035410 | 0.035410 | 0.035410 |
| (iii) | 1024 | 0.01562 | 4.6e-08 | 34 / 34 / 34 | 1.2e-08 | 6.9e-08 | 4.5e-08 | 2.7e-07 | 5.0e-09 | 3.8e-08 | 0.035200 | 0.035200 | 0.035200 |

Reading:
- **Every task is rank 3**: X = Z W_Xᵀ and Y = Z W_Yᵀ with K = 3, so XXᵀ, YYᵀ and every kernel
  live in range Z, a 3-dimensional subspace. The two bases share it, and they differ only by a
  rotation inside it; the other P − 3 modes carry no kernel in either.
- **(i) and (iii)**: XXᵀ and YYᵀ commute mathematically. Their float32 data leave a commutator of
  3e-8 to 5e-8, and the ansatz sits 1e-8 to 2e-7 from the general solve, at the level of that
  rounding. With `--dtype float64` (another draw of the same tasks: the generator's draws depend on
  the dtype) the commutator is 1e-16 and the distance 4e-16 to 1e-15 in every setting, both bases.
- **(ii)**: the XXᵀ basis is 8.3–8.8% off the general Φ in Frobenius norm. That is 32% of what the
  data moved (Φ_g − Φ_prior). The predictor is 2.6–2.9% off, and the train MSE is 2.6% higher than
  the general solve's. The YYᵀ basis is twice as far in Φ (18%, 66–71% of the learned part) and in
  the predictor (5.8%), yet its train MSE is 6–7% *lower* than the general saddle point's. The
  saddle point does not minimise the train MSE, so this is not a contradiction. The distances are
  almost constant in N: γ is small here, and the data do not change with N. The float64 draw of (ii)
  has a smaller commutator (0.02) and distances of 4.0–4.3% (xx) and 6.5–6.6% (yy). So the numbers
  depend on the teacher draw, and one draw is all the preset has.

### Slow regime (γ = 1, α ≪ Φ, L ≥ 2)
Measured on the synthetic problems of the tests, with s0 = 1, c = 0.5, λ_r = 0, γ = 1,
linear_tol 1e-10, a cap of 20000 sweeps, and the general solve without its Y = 0 reference:
- "commuting": `commuting_data(P = 10, D_in = 6, X_EIG, Y_EIG, seed 3)`, Y of width 10;
- "Gaussian teacher": `gaussian_teacher(P = 12, D_in = 4, D_out = 3, K = 3, seed 11)`.
Probe: tmp/slow_regime.py in the worktree, not committed.

At g = 1:

| data | α | L | general | ansatz (xx) |
|---|---|---|---|---|
| commuting | 0.1 | 2 / 3 | 186 / 194 sweeps | 186 / 194 sweeps |
| commuting | 0.01 | 2 / 3 | 6275 / 6119 sweeps (4.8 / 6.5 s) | the same sweeps (0.7 / 0.9 s) |
| commuting | 0.001 | 2 / 3 | cap, residual 3e-4 | cap, residual 3e-4 (same) |
| Gaussian teacher | 0.1 | 2 / 3 | infinite-residual guard | infinite-residual guard |
| Gaussian teacher | 0.01 | 2 / 3 | infinite-residual guard | 446 / 457 sweeps |
| Gaussian teacher | 0.001 | 2 / 3 | infinite-residual guard | 393 sweeps / infinite-residual guard |

At g = 1.1 (the tests' g; s = 1.21):

| data | α | L | general | ansatz (xx) |
|---|---|---|---|---|
| commuting | 0.1 | 2 / 3 | 146 / 192 sweeps | the same |
| commuting | 0.01 | 2 / 3 | 410 / 418 sweeps | the same |
| commuting | 0.001 | 2 / 3 | 843 / 771 sweeps | the same |
| Gaussian teacher | 0.1 | 2 / 3 | guard / guard | 205 sweeps / guard |
| Gaussian teacher | 0.01 | 2 / 3 | 424 sweeps / guard | guard / guard |
| Gaussian teacher | 0.001 | 2 / 3 | 475 sweeps / guard | 1010 sweeps / damping floor |

How slow it gets depends strongly on g: at g = 1.1 the commuting α = 0.01 case takes about 410
sweeps, against about 6200 at g = 1.

- **Same rules, same slowness**: on commuting data the per-mode iteration *is* the general
  iteration, so it is as slow, sweep for sweep. Each sweep is about 7 times cheaper at P = 10, and
  the gap widens with r.
- **The slowness sits in one mode, which a scalar root solve finds at once**: it is the mode with
  input but no target (x = 1.3, y = 0). There only the determinant term's γ / (α + φ_L) tilts the
  last layer, and it pushes φ_L far below the prior's. For α = 1e-2 and 1e-3 at L = 2, and
  1e-3 at L = 3, each of the six modes' shooting function has exactly one sign change within a
  factor e of the Picard iterate (taken at residual 3e-3), and brentq finds it at once. The other
  five modes are already at their roots. The slow mode is 20–100% off: at α = 1e-3, L = 2, the
  iterate has φ_L = 0.0218 and the root is 0.0103. So in the decoupled (XXᵀ) basis the per-mode
  equations do converge more easily, by a scalar root solve per mode, though not by the shared
  Picard iteration. This is not built into `solve_ansatz` (choosing the root needs a bracket rule
  and a branch argument for L ≥ 2). It is a candidate for `linear-meanfield-convergence`.
- **The Gaussian teacher at γ = 1: neither iteration dominates.** At g = 1 the general solve stops
  at the infinite-residual guard in all six cases, and the ansatz converges in three. At g = 1.1
  the general solve converges where the ansatz stops (α = 0.01, L = 2), and the reverse happens
  too (α = 0.1, L = 2). Either way the ansatz's answer is only the restricted saddle point.

## Unresolved / for the PI
- **Choice: the completion of the YYᵀ basis.** Its null span is completed by Φ0's eigenvectors
  (above). This is immaterial for linear teachers, where range Y ⊆ range X, but it is a modelling
  choice on other data.
- The YYᵀ basis has coupled first-layer equations (above). If "the ansatz in YYᵀ's basis" was
  meant to also replace Φ0 by its diagonal in that basis (a different action, fully per mode),
  that is a one-line change to `mode_problem`. It was not done, because it changes the problem
  rather than restricting it.
- The table has one teacher draw per task (the preset's fixed data seed). The (ii) distances
  change by a factor of about two between the float32 and float64 draws.

## Record

### Implementation (worker, 2026-11-21)
Branch `ansatz-meanfield` from main dc9876e. Tests first (`tests/test_ansatz_meanfield.py`, 36
tests). They failed at collection without the module, then all passed on the module's first
version, apart from a brentq rtol below scipy's minimum in the test itself. ruff: no new errors.
Full suite at 60ca62c (OMP_NUM_THREADS=4, CPU): 3558 passed, 2 skipped, 12.5 min. The one later
commit (1e6a6df) narrows an except clause in the module and parametrises one test over both
bases; tests/test_ansatz_meanfield.py passes after it (37 tests). ruff: the three pre-existing
errors only.

### Review round 1 (final, 2026-11-21): found / fixed
The reviewer confirmed the maths, the non-triviality of the commuting test, the refactor (bitwise
unchanged) and the table. Fixed:
- MEDIUM: the yy basis's null-span completion is a modelling choice. Now stated in the module
  docstring, design.md, "The restricted problem" and "Unresolved", with the rank-3 note in the
  Reading.
- MEDIUM: the slow-regime table now states g, the seeds and the sizes, and adds g = 1.1. "Sometimes
  more robust" became "neither iteration dominates", with the g = 1.1 counter-case.
- LOW: `ansatz_distance` returns `learned_resolved`. Where the learned part is at or below
  `lin.learned_floor()` its `of_learned` is NaN, and a PriorToWorkingPrecisionWarning is raised.
  `Comparison.reference_failure` is new, and the table script raises a RuntimeError naming the
  setting and the reason when the Y = 0 solve fails.
- LOW, tests: the coupled first-layer branch equals the per-mode branch on the xx basis;
  config_linear_problem is checked against run_meanfield at n_points 9 < P and with float32 data;
  its refusals (tanh, sampled, n_points > P, wrong P) and `linear_problem`'s sampled refusal are
  tested; the shooting oracle's docstring says it proves a root, not uniqueness.
- LOW: a test pins the duplicated iteration rules. On commuting data at γ = 1, α = 0.05, the
  ansatz and lin take the same sweeps with identical η and halvings, and residuals to 1e-6 (L 1, 2,
  3). `linear_problem` calls `require_exact_linear`. `linear_meanfield.NotNormalisable` is now
  public (renamed in the module, the note and its check script), and the ansatz module raises it
  rather than a copy. `phi_below` is annotated, the setitem lambda is replaced by a counter closure,
  and the issue table is marked as abridged.
