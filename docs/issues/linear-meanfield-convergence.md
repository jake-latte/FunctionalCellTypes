---
type: infrastructure
complexity: complex
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Anderson acceleration for the exact linear mean-field solve

Plan CONFIRMED by the PI 2026-11-22, including: Anderson ON BY DEFAULT (every exact-solve hash
moves; accepted).

## Background
`docs/issues/meanfield-readout-determinant.md` ("Open for the PI"), `fct/meanfield.py` (`solve`),
`fct.linear_meanfield`: the exact solve is a damped Picard iteration from the prior with damping
halving and a sweep cap (linear_tol, linear_eta, linear_eta_min, linear_max_sweeps);
UnconvergedSolveError on the damping floor / the cap. At γ ≈ 1 with α ≪ Φ and L ≥ 2, γA feeds Φ_L
back into the last tilt with gain ≈ γ(Φ_L/(α+Φ_L))² per sweep, so the iteration crawls to the cap
(reference solve, then data solve): slow and loud. An implicit last-layer update was tried and
reverted (L = 2 slower, P = 2048 52 sweeps instead of 10). At L = 1 the per-mode root is unique
for every γ.

## Plan
Anderson acceleration (type II, depth m ≈ 5, configurable) on the fixed-point map of the kernels
(all layers stacked, in whatever parametrisation the Picard map uses, preserving symmetry/PSD —
project or fall back if an extrapolated iterate is not PSD / not normalisable). Safeguard: if the
Anderson step's residual is not below the previous one (or not finite), discard it and take the
existing damped Picard step (with its halving logic), and reset the history. New SolverConfig
fields linear_accel: "anderson" | "none" (default "anderson") and linear_anderson_depth; these
enter the solve hash. Record per sweep in the history whether the accelerated step was accepted.
Keep the convergence criterion and the error estimate (residual/(1-ρ)) honest: define what ρ
means under Anderson or estimate it from a final plain Picard step, and explain.

## Acceptance criteria (TDD, failing tests first)
- A synthetic slow-regime case (γ ≈ 1, α ≪ Φ, L = 2, small sizes) that hits the cap with
  linear_accel="none" converges with "anderson" in far fewer sweeps (record both counts).
- Wherever both converge, "anderson" and "none" agree to 1e-8 relative (Frobenius) on the
  kernels, on several cases incl. L = 1 (where the root is unique), L = 2, the commuting/ansatz
  cases, and with the readout determinant term.
- No regression in sweeps or wall time on large_data-like settings (P = 2048 case: was 10 sweeps)
  and on every shipped preset's exact solve (table before/after here; CPU timings ok).
- "none" reproduces current main results bitwise (same history), so the old behaviour is
  available.
- All exact-solve hashes move (bump the relevant version/field per the repo's convention —
  explain the choice); train hashes do NOT move; pinned hashes updated in a separate commit,
  old -> new listed here.
- Docstrings/design.md updated: the "follow-up item linear-meanfield-convergence" references
  replaced by the new behaviour.
- ruff clean; full suite passes serially (record the count).

## Record

### Design (worker, 2026-11-22)
- **Where.** `fct.linear_meanfield._iterate`, on the r × r range block, in the parametrisation the
  Picard map already uses: the iterate is the tilts Φ̂ (all layers stacked, Frobenius inner
  product), the fixed-point residual G(Φ(Φ̂)) − Φ̂. A memory of the last `depth + 1` pairs gives the
  type-II Anderson iterate x + βf − (ΔX + βΔF)θ, θ = argmin ||f − ΔFθ|| by a truncated SVD
  (`ANDERSON_RCOND` = 1e-10 of the largest singular value), with the mixing β = the current
  damping η, so θ = 0 is exactly the damped sweep (`anderson_extrapolate`).
- **Symmetry / PSD.** The iterate is a linear combination of symmetric tilts, so symmetric. The
  tilts need not be PSD, only normalisable, and the kernels (a) of normalisable tilts are positive
  definite by construction: nothing is projected. An extrapolated iterate whose tilts are not
  finite or not normalisable is refused (`anderson_trial` returns None).
- **Safeguard (the PI's rule).** An extrapolation is taken only if its residual is finite and
  strictly below the current point's (`improves`). Otherwise the memory restarts at the current
  point and the existing damped sweep is taken, with its halving and window rules (`restart`,
  `damped_sweep`). One refinement of "reset the history", measured below: the refused point
  is kept in the restarted memory when its residual is finite. It was evaluated anyway; without
  it the memory holds a single difference after every refusal, and at a contraction close to 1
  the one-difference (secant) extrapolation keeps missing by a little, is refused again, and the
  memory never grows (tiny-like L = 2: 567 sweeps with 31 extrapolations, against 131 with it).
- **Convergence criterion.** Unchanged: the residual max_l ||Φ^a_l − Φ_l|| / ||Φ_l|| < linear_tol
  is a property of the point, whichever kind of sweep reached it.
- **Error estimate.** Under "none" unchanged (ρ̂ from successive residual ratios). Under Anderson
  the residuals fall at the accelerated rate, not at the Picard map's ρ, so those ratios would
  understate the error. The estimate is residual / min|μ| (`picard_amplification`), μ the Ritz
  values of J − I (J the Jacobian of the Picard map) on the span of the memory's iterate
  differences, from ΔF ≈ (J − I)ΔX: with ΔX = USVᵀ, the eigenvalues of UᵀΔF V S⁻¹. To first
  order the error of a point with residual r is (I − J)⁻¹ r, so the estimate is r ||(I − J)⁻¹||
  on the explored subspace, and r / (1 − ρ) for one real slow eigenvalue ρ (the "none"
  definition). It needs no extra Picard sweep. Measured on the slow L = 3 oracle problem
  (contraction 0.91): estimate 9.6e-10 against the oracle error 8.3e-10 (under "none":
  1.11e-9 against 1.11e-9). Test: within a factor 3 below and 5 above (the ratio is 1.15 there, and
  0.85 to 5.4 over the agreement problems). The estimate is diagnostic only (it is read by
  history["exact_error_estimate"] and by the learned part's resolution below); it is not a bound: min|Ritz| can
  understate for a non-normal J and after a restart. It is not NaN at the first sweep under Anderson (the memory
  already holds two steps then); only the damped estimate is NaN before three sweeps.
- **The learned part.** Its cancellation (data and Y = 0 solves stopping at the same point of a
  common geometric convergence) is no longer guaranteed. With weak data the two accelerated
  solves take nearly the same path and much of it survives: on the weak-data oracle problem
  (learned part 1e-7) the learned part's relative error was measured in the review round at 8.4e-7
  under Anderson (1, 8, 16 and 32 BLAS threads; 1.9e-6 at 4 and 4.5e-6 at 2, the reduction order moves where
  the two solves stop; kernel error 1.4e-11, 31 sweeps) against 3.4e-8 under "none" (kernel error 1.1e-9,
  232 sweeps). The first session's 4.5e-6 was a 2-thread value, quoted as if it were the value. The "none" tests of
  the cancellation in tests/test_linear_meanfield.py pin linear_accel "none"; the Anderson test bounds the relative
  error by 1e-5 (more than twice the largest value over thread counts) and the absolute one by the kernels' error.
  Since the cancellation is not guaranteed, whether a learned part is resolved no longer rests on round-off alone
  (PI decision, option (a)): `learned_floor(error)` = max(100 eps, k * error) with error = the error estimates of the
  data and Y = 0 solves added (`solver_error`; the residual where the damped estimate is still NaN) and
  k = `LEARNED_ERROR_FACTOR` = 10. The estimate is 0.85 to 5.4 times the true error on the agreement
  problems, so k = 10 leaves a resolved learned part known to about 10 % (1/k) even at the worst understatement seen.
  Unresolved still warns (PriorToWorkingPrecisionWarning). Test: weak data (true learned part ~1e-13, solver noise
  2e-13 to 2e-12, error estimate 4e-11) passes the old floor of 2.2e-14 and is now flagged; it is resolved at
  Y x 1e-3. `ansatz_distance` takes the same error (`solver_error`), and `compare_bases` runs both general
  solves with accel "none" (like the ansatz solve), so that its distance on commuting data is round-off (< 1e-13;
  under an Anderson general solve it was ~1e-10).
- **History.** New key `exact_accel` (bool per sweep): False for a damped sweep, i.e. always
  under "none", and under "anderson" the first sweep and every sweep after a refusal. An
  extrapolated sweep has n_halved 0 and eta = its mixing β. The log line says "(Anderson)".
- **Settings.** `SolverConfig.linear_accel: "anderson" | "none"` (default "anderson") and
  `linear_anderson_depth: PosInt = 5`; `IterationSettings.accel` / `.depth` with the same
  defaults, validated (ValueError for another accel or a depth < 1).
- **Hash.** Both fields are added to `config.EXACT_LINEAR_FIELDS`, the convention for the exact
  solve's settings: every exact-solve payload gains `linear_accel` (and `linear_anderson_depth`
  under "anderson", the only iteration that reads it), so every exact-solve hash moves, also
  for a config set to "none" (it gains the key). Not `MEANFIELD_ACTION_VERSION`: the action is
  unchanged, and that version is in every hash holding the meanfield section, so a bump would
  move the sampled-solve hashes too. Train hashes and sampled-solve hashes do not move (tested).
  `EXP_JSON_OMITTED_AT_DEFAULT` takes `EXACT_LINEAR_FIELDS`, so exp.json texts and experiment
  hashes do not move either.
- **Not changed.** `fct.ansatz_meanfield` keeps its own damped iteration and is never
  accelerated (`settings.accel` is not read; documented). Where XXᵀ and YYᵀ commute the
  accelerated general solve stays diagonal (its iterates are combinations of diagonal ones) and
  reaches the ansatz solution (tested at L = 2, 3).

### Sweeps on synthetic problems (data solve only, linear_tol 1e-10, cap 10 000)
"tiny-like": the tiny preset's sizes and constants on a linear net (N = D_out = 8, γ = 1, Adam,
weight_lambda 2e-4, so prior scale 5000 and α = 0.05; P = 32, linear_teacher with 8 features),
`slow_config` in tests/test_linear_anderson.py. The other rows are the agreement problems of the
same file (and the slow L = 3 oracle problem of tests/test_linear_meanfield.py, "slow3").
Columns: "none" = damped Picard (= main); A = Anderson with the PI's rule taken literally (memory
reset to the current point after a refusal); T = the shipped rule (the refused point kept when
its residual is finite); CT = T with the damped sweep's non-monotone window acceptance for the
extrapolation too (not shipped). Entries: sweeps (extrapolated sweeps).

| problem | none | A | **T (shipped)** | CT |
|---|---|---|---|---|
| tiny-like L=1, r=0 | 5322 | 29 (18) | **26 (16)** | 32 (26) |
| tiny-like L=2, r=0 | cap (10 000) | 567 (31) | **131 (38)** | 230 (115) |
| tiny-like L=2, r=1e-3 | 7472 | 395 (24) | **142 (27)** | 115 (110) |
| tiny-like L=3, r=1e-3 | cap (10 000) | 1643 (32) | **797 (29)** | 157 (146) |
| L=1, γ=1/2 | 107 | 29 (27) | **31 (28)** | 35 (33) |
| L=1, γ=1, α=1e-3 | 6777 | 725 (21) | **434 (17)** | 317 (99) |
| L=2, no det | 14 | 8 (7) | **8 (7)** | 8 (7) |
| L=2, γ=1 | 1321 | 59 (38) | **59 (45)** | 137 (132) |
| L=3 slow (picard fixture) | 232 | 79 (10) | **64 (13)** | 41 (39) |
| L=2 halving | 204 | 13 (9) | **13 (9)** | 13 (10) |
| commuting L=2 | 36 | 17 (16) | **17 (16)** | 17 (16) |
| commuting L=3, γ=1/2 | 70 | 19 (18) | **19 (18)** | 19 (18) |
| slow3 (oracle) | 226 | 59 (15) | **56 (14)** | 49 (47) |

Also measured and not shipped: a weighted least squares (tilt differences mapped by
Φ δT Φ / ||Φ||, the linearised kernel change) helped some rows and broke others (L = 2, γ = 1
ended at the damping floor); requiring 2 or 5 differences before extrapolating after a restart
made tiny-like L = 1 take 271-317 sweeps; depth 2 was no better than 5. The tiny-like L = 3
case (797 data sweeps, 763 for its Y = 0 reference solve) is the weakest: converged and far
below the cap, but slow. CT would take it to 157 at the cost of the L = 2 rows. PI decision: slow convergence on deep networks (tiny-like
L = 3, ~800 sweeps) is ACCEPTED; no CT variant.

The acceptance test `test_the_slow_regime_reaches_the_cap_without_acceleration_and_converges_with_it`
uses tiny-like L = 2, r = 1e-3: "none" hits a 2000-sweep cap (it needs 7472), Anderson converges
in 142 (bound in the test: < 400).

### Preset table (scripts/linear_accel_table.py; partial, stopped at the session's end)
Every exact (phi id) setting of the presets in `preset_names()` order, reference + data sweeps,
wall seconds of both solves on the CPU. The machine was heavily oversubscribed by other jobs
(load average 130-200 on 32 cores), so the seconds are noisy; the sweep counts are exact.
Measured: large_data (all 5, P = 2048 included: none 15 + 10, anderson 7 + 5), large_data_tiny,
linear_variants_extensive (all 15), linear_variants_extensive_tiny. The linear_ring presets are
refused by the solve stage as before (spatial prior; n_points 100 > P = 32). NOT yet measured:
linear_variants_finite(_tiny), phase_transition, spatial_exp's id axis. Every measured setting:
fewer sweeps with Anderson (data and reference), kernels within 1e-10 of "none"; wall time lower
in most rows, within the load noise in the others (worst: 611 s vs 530 s at P = 2048, one run).

| preset | setting | P | L | γ | none sweeps (ref + data) | anderson sweeps (extrapolated) | none s | anderson s | dist |
|---|---|---|---|---|---|---|---|---|---|
| large_data | linear_teacher/s0000_N64 | 128 | 1 | 1 | 17 + 6 | 7 + 6 (5) | 9.33 | 8.82 | 8.7e-11 |
| large_data | linear_teacher/s0001_N128 | 256 | 1 | 1 | 15 + 12 | 6 + 6 (5) | 27.79 | 20.69 | 7.0e-11 |
| large_data | linear_teacher/s0002_N256 | 512 | 1 | 1 | 16 + 10 | 7 + 5 (4) | 75.08 | 53.80 | 5.2e-12 |
| large_data | linear_teacher/s0003_N512 | 1024 | 1 | 1 | 15 + 11 | 6 + 6 (5) | 134.18 | 79.33 | 1.3e-11 |
| large_data | linear_teacher/s0004_N1024 | 2048 | 1 | 1 | 15 + 10 | 7 + 5 (4) | 588.24 | 452.32 | 7.0e-12 |
| large_data_tiny | linear_teacher/s0000_N8 | 16 | 1 | 1 | 15 + 20 | 7 + 9 (8) | 3.27 | 1.50 | 5.3e-11 |
| large_data_tiny | linear_teacher/s0001_N16 | 32 | 1 | 1 | 13 + 9 | 6 + 5 (4) | 1.62 | 1.06 | 3.3e-11 |
| linear_ring | linear_teacher/s0000_beta10 | 256 | 1 |  | refused: the mean-field solver has no spatial prior; unset `spatial` in the config |  |  |  |  |
| linear_ring_equivalence | linear_teacher/s0000_beta10 | 256 | 1 |  | refused: the mean-field solver has no spatial prior; unset `spatial` in the config |  |  |  |  |
| linear_ring_tiny | linear_teacher/s0000_parametrisationpenalty_lr3.75e-05 | 32 | 1 |  | refused: meanfield.n_points=100 exceeds the dataset size P=32 |  |  |  |  |
| linear_ring_tiny | linear_teacher/s0001_parametrisationpenalty_lr0.0003125 | 32 | 1 |  | refused: meanfield.n_points=100 exceeds the dataset size P=32 |  |  |  |  |
| linear_ring_tiny | linear_teacher/s0002_parametrisationwhitened_lr3.75e-05 | 32 | 1 |  | refused: meanfield.n_points=100 exceeds the dataset size P=32 |  |  |  |  |
| linear_ring_tiny | linear_teacher/s0003_parametrisationwhitened_lr0.0003125 | 32 | 1 |  | refused: meanfield.n_points=100 exceeds the dataset size P=32 |  |  |  |  |
| linear_variants_extensive | linear_teacher/s0000_ortho+vm+center+latent_min-1_-1_-1+latent_max1_1_1_N64+lr0.0002 | 128 | 1 | 1 | 16 + 13 | 9 + 7 (6) | 13.34 | 11.30 | 6.6e-11 |
| linear_variants_extensive | linear_teacher/s0001_ortho+vm+center+latent_min-1_-1_-1+latent_max1_1_1_N128+lr0.0001 | 256 | 1 | 1 | 16 + 13 | 9 + 7 (6) | 32.44 | 33.88 | 3.3e-11 |
| linear_variants_extensive | linear_teacher/s0002_ortho+vm+center+latent_min-1_-1_-1+latent_max1_1_1_N256+lr5e-05 | 512 | 1 | 1 | 16 + 13 | 9 + 7 (6) | 60.82 | 28.60 | 2.4e-11 |
| linear_variants_extensive | linear_teacher/s0003_ortho+vm+center+latent_min-1_-1_-1+latent_max1_1_1_N512+lr2.5e-05 | 1024 | 1 | 1 | 15 + 11 | 9 + 7 (6) | 148.42 | 144.45 | 4.3e-11 |
| linear_variants_extensive | linear_teacher/s0004_ortho+vm+center+latent_min-1_-1_-1+latent_max1_1_1_N1024+lr1.25e-05 | 2048 | 1 | 1 | 15 + 11 | 9 + 6 (5) | 652.90 | 380.72 | 3.5e-11 |
| linear_variants_extensive | linear_teacher/s0005_gauss+unit+center+latent_min-1_-1_-1+latent_max1_1_1_N64+lr0.0002 | 128 | 1 | 1 | 18 + 17 | 9 + 8 (7) | 12.04 | 8.25 | 3.8e-11 |
| linear_variants_extensive | linear_teacher/s0006_gauss+unit+center+latent_min-1_-1_-1+latent_max1_1_1_N128+lr0.0001 | 256 | 1 | 1 | 17 + 18 | 9 + 8 (7) | 35.92 | 27.91 | 7.0e-11 |
| linear_variants_extensive | linear_teacher/s0007_gauss+unit+center+latent_min-1_-1_-1+latent_max1_1_1_N256+lr5e-05 | 512 | 1 | 1 | 16 + 13 | 9 + 8 (7) | 42.03 | 46.68 | 5.5e-11 |
| linear_variants_extensive | linear_teacher/s0008_gauss+unit+center+latent_min-1_-1_-1+latent_max1_1_1_N512+lr2.5e-05 | 1024 | 1 | 1 | 15 + 13 | 9 + 7 (6) | 92.37 | 96.94 | 4.5e-11 |
| linear_variants_extensive | linear_teacher/s0009_gauss+unit+center+latent_min-1_-1_-1+latent_max1_1_1_N1024+lr1.25e-05 | 2048 | 1 | 1 | 15 + 12 | 9 + 7 (6) | 364.41 | 321.26 | 5.1e-11 |
| linear_variants_extensive | linear_teacher/s0010_ortho+vm+center+latent_min-1_-0.7_-0.4+latent_max1_0.7_0.4_N64+lr0.0002 | 128 | 1 | 1 | 15 + 11 | 7 + 6 (5) | 8.94 | 9.92 | 2.5e-11 |
| linear_variants_extensive | linear_teacher/s0011_ortho+vm+center+latent_min-1_-0.7_-0.4+latent_max1_0.7_0.4_N128+lr0.0001 | 256 | 1 | 1 | 16 + 12 | 8 + 6 (5) | 29.15 | 29.28 | 1.6e-11 |
| linear_variants_extensive | linear_teacher/s0012_ortho+vm+center+latent_min-1_-0.7_-0.4+latent_max1_0.7_0.4_N256+lr5e-05 | 512 | 1 | 1 | 15 + 11 | 8 + 6 (5) | 53.94 | 47.83 | 9.0e-11 |
| linear_variants_extensive | linear_teacher/s0013_ortho+vm+center+latent_min-1_-0.7_-0.4+latent_max1_0.7_0.4_N512+lr2.5e-05 | 1024 | 1 | 1 | 15 + 11 | 7 + 6 (5) | 97.07 | 84.81 | 3.5e-11 |
| linear_variants_extensive | linear_teacher/s0014_ortho+vm+center+latent_min-1_-0.7_-0.4+latent_max1_0.7_0.4_N1024+lr1.25e-05 | 2048 | 1 | 1 | 15 + 11 | 7 + 6 (5) | 529.79 | 611.34 | 3.6e-11 |
| linear_variants_extensive_tiny | linear_teacher/s0000_ortho+vm+center+latent_min-1_-1_-1+latent_max1_1_1_N8+lr0.00625 | 16 | 1 | 1 | 15 + 10 | 8 + 6 (5) | 1.19 | 1.13 | 7.9e-11 |
| linear_variants_extensive_tiny | linear_teacher/s0001_ortho+vm+center+latent_min-1_-1_-1+latent_max1_1_1_N16+lr0.003125 | 32 | 1 | 1 | 16 + 12 | 8 + 6 (5) | 1.81 | 1.23 | 2.7e-11 |
| linear_variants_extensive_tiny | linear_teacher/s0002_gauss+unit+center+latent_min-1_-1_-1+latent_max1_1_1_N8+lr0.00625 | 16 | 1 | 1 | 23 + 16 | 8 + 8 (7) | 3.24 | 1.50 | 4.7e-11 |
| linear_variants_extensive_tiny | linear_teacher/s0003_gauss+unit+center+latent_min-1_-1_-1+latent_max1_1_1_N16+lr0.003125 | 32 | 1 | 1 | 15 + 12 | 8 + 7 (6) | 2.27 | 1.54 | 8.3e-11 |
| linear_variants_extensive_tiny | linear_teacher/s0004_ortho+vm+center+latent_min-1_-0.7_-0.4+latent_max1_0.7_0.4_N8+lr0.00625 | 16 | 1 | 1 | 14 + 9 | 6 + 5 (4) | 1.76 | 1.13 | 7.4e-12 |
| linear_variants_extensive_tiny | linear_teacher/s0005_ortho+vm+center+latent_min-1_-0.7_-0.4+latent_max1_0.7_0.4_N16+lr0.003125 | 32 | 1 | 1 | 14 + 9 | 7 + 6 (5) | 2.37 | 1.26 | 2.7e-11 |

### Status at the end of the session (2026-11-22, worker)
Acceptance criteria:
- MET: slow regime (tiny-like L = 2, γ = 1, α = 0.05 ≪ prior 5000): "none" hits a 2000-sweep
  cap (needs 7472), Anderson 142 (tests/test_linear_anderson.py); table of synthetic counts above.
- MET: "anderson" vs "none" agree to 1e-8 (relative Frobenius) at tol 1e-12 on L = 1 (two),
  L = 2 (three, incl. γ = 1), L = 3, commuting L = 2 / L = 3 with γ; accelerated general solve =
  ansatz solution on commuting data (L = 2, 3); oracle agreement with learned part.
- MET: "none" bit-for-bit against the pinned Picard histories (tests/fixtures/linear_picard_history.pt,
  written by main's code at 20f6fb3).
- MET: hash moves via EXACT_LINEAR_FIELDS (not MEANFIELD_ACTION_VERSION; explained in Design);
  train / experiment / sampled-solve hashes unchanged; pins in a separate commit, old -> new below.
- MET: docstrings, design.md, README, config comment, latex note (new subsection) updated; the
  "follow-up item linear-meanfield-convergence" references removed.
- MET (for the changed files): ruff check / format clean; remaining repo ruff errors are the
  pre-existing ones (fct/exp.py TRY004, a notebook and test_large_data_exp I001) that branch
  preset-points-and-lint fixes.
- PARTLY: no-regression table measured for large_data, large_data_tiny, linear_variants_extensive(_tiny);
  the remaining presets not yet run (see above).
- NOT MET: full suite. The targeted files (ansatz, linear_meanfield, readout_determinant,
  readout_gain, exp_hashes, config, note checks, linear_ansatz, linear_without_ansatz,
  phase_transition_preset: 354 tests) passed except the 3 sweep-for-sweep ansatz tests, since
  fixed (pinned to accel "none", commit b0aec9f) but not re-run; tests/test_linear_anderson.py
  39 passed before its last two edits (weak-learned-part assertion rewritten, large_data test
  moved to P = 512), which are not re-run. A full run was started as four serial pytest processes
  on disjoint file sets (the machine made one serial run project to ~17 h) and was stopped at the
  session's end with 5 failures seen in its progress output, not yet identified (logs were in
  the git-ignored tmp/suite_g*.txt). Next: run the full suite serially and fix what fails.
Also open for the PI: the tiny-like L = 3 case still takes ~800 sweeps (data and reference);
the non-monotone acceptance variant (CT) takes it to 157 but slows L = 2 cases. The ansatz
iteration is not accelerated.

### Hash moves (commit "Re-pin the exact-solve hashes ...")
Every exact (net.phi "id") solve hash moves, and no other: `scripts/regenerate_meanfield_fixtures.py`
checked that no experiment hash, setting count, directory or train hash of any preset moved, and
the 327 sampled-solve (tanh / relu) preset solve hashes are unchanged. `PINNED_DEFAULT_ID_HASH`
(tests/test_linear_meanfield.py, `Config(net=NetConfig(phi="id"))`): e14dcc2627e5 -> 51824c645aef.
`tests/fixtures/meanfield_exact_linear_readout_n.pt` is re-solved by the accelerated iteration:
hash fe855a4620cd -> 5471d05bfc66, kernels moved by 1.1e-10 (relative Frobenius, largest layer). The 80 preset solve hashes
(tests/fixtures/preset_hashes.json), old -> new:

| preset | setting | old | new |
|---|---|---|---|
| spatial_exp | linear_teacher/s0000_phiid_n_latents2_length_scale0.05 | 7cb5c5ece68e | 85a7a7b65e09 |
| spatial_exp | linear_teacher/s0001_phiid_n_latents2_length_scale0.1 | cd2c5adc664d | 4cf4935e6f89 |
| spatial_exp | linear_teacher/s0002_phiid_n_latents2_length_scale0.15 | 1f93fcee1035 | f24a7b7cfa18 |
| spatial_exp | linear_teacher/s0003_phiid_n_latents2_length_scale0.2 | a933c2657390 | 3a99708b0bce |
| spatial_exp | linear_teacher/s0004_phiid_n_latents4_length_scale0.05 | b3c68b0e316c | 377128c3f214 |
| spatial_exp | linear_teacher/s0005_phiid_n_latents4_length_scale0.1 | 43a17253e2ea | 8431a4b4a489 |
| spatial_exp | linear_teacher/s0006_phiid_n_latents4_length_scale0.15 | 1fe42a3dd9e3 | 5ee9b64c9218 |
| spatial_exp | linear_teacher/s0007_phiid_n_latents4_length_scale0.2 | a448f0738438 | 25c0d1dc1041 |
| phase_transition | linear_teacher/s0000_d1_lambda_max0.1 | 2b6be9fdca2c | e5611122ce5e |
| phase_transition | linear_teacher/s0001_d1_lambda_max0.5 | 3774b96b3a4d | 113b7891e2f7 |
| phase_transition | linear_teacher/s0002_d1_lambda_max0.75 | 13c2d4e462c1 | 444df60b39dd |
| phase_transition | linear_teacher/s0003_d1_lambda_max0.9 | afc8aba4bc5c | e8168714961c |
| phase_transition | linear_teacher/s0004_d1_lambda_max0.99 | 12f83d9c393b | 735d3da4cd79 |
| phase_transition | linear_teacher/s0005_d2_lambda_max0.1 | 6cbb63a7d7fb | 03879e420bc6 |
| phase_transition | linear_teacher/s0006_d2_lambda_max0.5 | a9622ae0c4b7 | 93932ea9f91a |
| phase_transition | linear_teacher/s0007_d2_lambda_max0.75 | 6ea022148b5c | fe8f6b4d3d41 |
| phase_transition | linear_teacher/s0008_d2_lambda_max0.9 | c4634d7625cb | 3224a95b2365 |
| phase_transition | linear_teacher/s0009_d2_lambda_max0.99 | ad16609d5c21 | 89cc130f5ef2 |
| phase_transition | linear_teacher/s0010_d3_lambda_max0.1 | 8e5e028d3456 | 1f1a67814263 |
| phase_transition | linear_teacher/s0011_d3_lambda_max0.5 | 06b8f87c31bc | e2dd9dcdcc4f |
| phase_transition | linear_teacher/s0012_d3_lambda_max0.75 | 07733049770a | a06c6d462374 |
| phase_transition | linear_teacher/s0013_d3_lambda_max0.9 | 651c2dbeb7b0 | 1631eabe836b |
| phase_transition | linear_teacher/s0014_d3_lambda_max0.99 | d11bbbabcd2c | 750dbcb0cd6d |
| phase_transition | linear_teacher/s0015_d4_lambda_max0.1 | 63db308d7d7f | 0b6c01d20fad |
| phase_transition | linear_teacher/s0016_d4_lambda_max0.5 | 74079c792bb6 | 76d6fafa9c50 |
| phase_transition | linear_teacher/s0017_d4_lambda_max0.75 | 289595bca897 | 82eaa9788910 |
| phase_transition | linear_teacher/s0018_d4_lambda_max0.9 | e97d7513334f | 41a914b42976 |
| phase_transition | linear_teacher/s0019_d4_lambda_max0.99 | a5b2049963c3 | 38d719d3433d |
| linear_ring | linear_teacher/s0000_beta10 | 2404c54f18db | 4ce50ba1de6a |
| linear_ring_tiny | linear_teacher/s0000_parametrisationpenalty_lr3.75e-05 | 2491ab7b8a2c | 7f5cdf6a5e4c |
| linear_ring_tiny | linear_teacher/s0001_parametrisationpenalty_lr0.0003125 | 0a48f2a54dbc | 773f73bd4e68 |
| linear_ring_tiny | linear_teacher/s0002_parametrisationwhitened_lr3.75e-05 | eede1f826e50 | 54f0fc3dafe1 |
| linear_ring_tiny | linear_teacher/s0003_parametrisationwhitened_lr0.0003125 | 3349b69ae780 | c95fbcc371fc |
| linear_ring_equivalence | linear_teacher/s0000_beta10 | 5de30211422b | f4523da6b008 |
| large_data | linear_teacher/s0000_N64 | 707da3f5f5bc | 29ed21f2b233 |
| large_data | linear_teacher/s0001_N128 | 4446892edf8e | 5d730bcfa553 |
| large_data | linear_teacher/s0002_N256 | b76970424d88 | b67c574a917c |
| large_data | linear_teacher/s0003_N512 | 2020fbf30e9d | 52bb322269b7 |
| large_data | linear_teacher/s0004_N1024 | 177085cb2c51 | 1971db567590 |
| large_data_tiny | linear_teacher/s0000_N8 | 5fad17199c46 | fa22376ec0f8 |
| large_data_tiny | linear_teacher/s0001_N16 | 80ef1d1c2ef2 | ec9f299562fc |
| linear_variants_finite | linear_teacher/s0000_ortho+vm+center+latent_min-1_-1_-1+latent_max1_1_1_N128+lr0.0001 | ad47d0a6d700 | 9926cca120ad |
| linear_variants_finite | linear_teacher/s0001_ortho+vm+center+latent_min-1_-1_-1+latent_max1_1_1_N256+lr5e-05 | d63d45ab00f4 | 19d50ab0d144 |
| linear_variants_finite | linear_teacher/s0002_ortho+vm+center+latent_min-1_-1_-1+latent_max1_1_1_N512+lr2.5e-05 | 288abd6bf3bc | b88816ee502b |
| linear_variants_finite | linear_teacher/s0003_ortho+vm+center+latent_min-1_-1_-1+latent_max1_1_1_N1024+lr1.25e-05 | 502d70db4a62 | 876535844080 |
| linear_variants_finite | linear_teacher/s0004_gauss+unit+center+latent_min-1_-1_-1+latent_max1_1_1_N128+lr0.0001 | a12fbb048d93 | f35cff858a96 |
| linear_variants_finite | linear_teacher/s0005_gauss+unit+center+latent_min-1_-1_-1+latent_max1_1_1_N256+lr5e-05 | caac2cf31e3f | f4e50a1b5856 |
| linear_variants_finite | linear_teacher/s0006_gauss+unit+center+latent_min-1_-1_-1+latent_max1_1_1_N512+lr2.5e-05 | 964de9411745 | deea669f4f76 |
| linear_variants_finite | linear_teacher/s0007_gauss+unit+center+latent_min-1_-1_-1+latent_max1_1_1_N1024+lr1.25e-05 | 9ae81b18f35a | d8c27a4c43b5 |
| linear_variants_finite | linear_teacher/s0008_ortho+vm+center+latent_min-1_-0.7_-0.4+latent_max1_0.7_0.4_N128+lr0.0001 | cf2b3e233bd6 | f74949e9edb0 |
| linear_variants_finite | linear_teacher/s0009_ortho+vm+center+latent_min-1_-0.7_-0.4+latent_max1_0.7_0.4_N256+lr5e-05 | 8d8435fcf55e | b1c303ba5275 |
| linear_variants_finite | linear_teacher/s0010_ortho+vm+center+latent_min-1_-0.7_-0.4+latent_max1_0.7_0.4_N512+lr2.5e-05 | 572642620646 | a5632c1b0919 |
| linear_variants_finite | linear_teacher/s0011_ortho+vm+center+latent_min-1_-0.7_-0.4+latent_max1_0.7_0.4_N1024+lr1.25e-05 | 5e1ef4dd1c28 | a7d9c3c2c090 |
| linear_variants_finite_tiny | linear_teacher/s0000_ortho+vm+center+latent_min-1_-1_-1+latent_max1_1_1_N8+lr0.00625 | 93fe68fcf217 | c0d988e012ce |
| linear_variants_finite_tiny | linear_teacher/s0001_ortho+vm+center+latent_min-1_-1_-1+latent_max1_1_1_N16+lr0.003125 | 305b6953cd8f | 33e8e198da33 |
| linear_variants_finite_tiny | linear_teacher/s0002_gauss+unit+center+latent_min-1_-1_-1+latent_max1_1_1_N8+lr0.00625 | 856df03e21f3 | 0c81befaaea1 |
| linear_variants_finite_tiny | linear_teacher/s0003_gauss+unit+center+latent_min-1_-1_-1+latent_max1_1_1_N16+lr0.003125 | c1c06876abd9 | f203d0461348 |
| linear_variants_finite_tiny | linear_teacher/s0004_ortho+vm+center+latent_min-1_-0.7_-0.4+latent_max1_0.7_0.4_N8+lr0.00625 | 2b216506d8a8 | ac047c041a60 |
| linear_variants_finite_tiny | linear_teacher/s0005_ortho+vm+center+latent_min-1_-0.7_-0.4+latent_max1_0.7_0.4_N16+lr0.003125 | 336aedce7dcb | 09a281d96946 |
| linear_variants_extensive | linear_teacher/s0000_ortho+vm+center+latent_min-1_-1_-1+latent_max1_1_1_N64+lr0.0002 | 3df01b78c6e6 | cee5b617aee2 |
| linear_variants_extensive | linear_teacher/s0001_ortho+vm+center+latent_min-1_-1_-1+latent_max1_1_1_N128+lr0.0001 | c2fd2ad90f73 | ae4c5c3c113b |
| linear_variants_extensive | linear_teacher/s0002_ortho+vm+center+latent_min-1_-1_-1+latent_max1_1_1_N256+lr5e-05 | 9dddd902a337 | 96d7011712fe |
| linear_variants_extensive | linear_teacher/s0003_ortho+vm+center+latent_min-1_-1_-1+latent_max1_1_1_N512+lr2.5e-05 | 21d185079551 | bcfdd58258c3 |
| linear_variants_extensive | linear_teacher/s0004_ortho+vm+center+latent_min-1_-1_-1+latent_max1_1_1_N1024+lr1.25e-05 | 5aa2ee381f19 | 4e2d06c7835c |
| linear_variants_extensive | linear_teacher/s0005_gauss+unit+center+latent_min-1_-1_-1+latent_max1_1_1_N64+lr0.0002 | 938c54146462 | 42937e96a8ef |
| linear_variants_extensive | linear_teacher/s0006_gauss+unit+center+latent_min-1_-1_-1+latent_max1_1_1_N128+lr0.0001 | 6d68dd07a016 | 0e194088a704 |
| linear_variants_extensive | linear_teacher/s0007_gauss+unit+center+latent_min-1_-1_-1+latent_max1_1_1_N256+lr5e-05 | ff49f169da74 | beb327bf9c48 |
| linear_variants_extensive | linear_teacher/s0008_gauss+unit+center+latent_min-1_-1_-1+latent_max1_1_1_N512+lr2.5e-05 | 150869bc5ca2 | 139d4b7a9731 |
| linear_variants_extensive | linear_teacher/s0009_gauss+unit+center+latent_min-1_-1_-1+latent_max1_1_1_N1024+lr1.25e-05 | 242497182a84 | 90d411ede76a |
| linear_variants_extensive | linear_teacher/s0010_ortho+vm+center+latent_min-1_-0.7_-0.4+latent_max1_0.7_0.4_N64+lr0.0002 | fbd11e15554a | 364b822c7be7 |
| linear_variants_extensive | linear_teacher/s0011_ortho+vm+center+latent_min-1_-0.7_-0.4+latent_max1_0.7_0.4_N128+lr0.0001 | 1c385cd25e35 | 9521bdc2a9d8 |
| linear_variants_extensive | linear_teacher/s0012_ortho+vm+center+latent_min-1_-0.7_-0.4+latent_max1_0.7_0.4_N256+lr5e-05 | ea36a289407f | 65ef43b355ae |
| linear_variants_extensive | linear_teacher/s0013_ortho+vm+center+latent_min-1_-0.7_-0.4+latent_max1_0.7_0.4_N512+lr2.5e-05 | 5ae8f0d15866 | 50b044fa7b1e |
| linear_variants_extensive | linear_teacher/s0014_ortho+vm+center+latent_min-1_-0.7_-0.4+latent_max1_0.7_0.4_N1024+lr1.25e-05 | 28776ee36eb3 | 4022d00c381c |
| linear_variants_extensive_tiny | linear_teacher/s0000_ortho+vm+center+latent_min-1_-1_-1+latent_max1_1_1_N8+lr0.00625 | a3edc2bcea81 | 6d43caf5e1cc |
| linear_variants_extensive_tiny | linear_teacher/s0001_ortho+vm+center+latent_min-1_-1_-1+latent_max1_1_1_N16+lr0.003125 | 14bb8853c6ea | 43500f7f1c98 |
| linear_variants_extensive_tiny | linear_teacher/s0002_gauss+unit+center+latent_min-1_-1_-1+latent_max1_1_1_N8+lr0.00625 | 103808cb5e5d | e7a82e408621 |
| linear_variants_extensive_tiny | linear_teacher/s0003_gauss+unit+center+latent_min-1_-1_-1+latent_max1_1_1_N16+lr0.003125 | 96f0738b6f8a | abb159cf48c4 |
| linear_variants_extensive_tiny | linear_teacher/s0004_ortho+vm+center+latent_min-1_-0.7_-0.4+latent_max1_0.7_0.4_N8+lr0.00625 | 0a0ff843e0fa | fadade25fdf1 |
| linear_variants_extensive_tiny | linear_teacher/s0005_ortho+vm+center+latent_min-1_-0.7_-0.4+latent_max1_0.7_0.4_N16+lr0.003125 | e42e8c5f24d6 | de87dde4aa66 |

### Review round 2 (worker, 2026-11-23; branch linear-meanfield-convergence-2 from 7b79c40)
PI decisions recorded:
- MED-1: option (a). The learned part is resolved only above max(100 eps, 10 x the two solves' error estimates
  added) (Design, "The learned part"). k = 10: the estimate is 0.85 to 5.4 times the true error, so a resolved
  learned part is known to about 10 %.
- Slow convergence on deep networks (tiny-like L = 3, ~800 sweeps) is accepted; no CT variant.
What the no-regression evidence is, stated plainly:
- It is counted in sweeps, not in wall time. The seconds in the preset table are single runs on a machine at load
  130-200; several rows are within that noise and one (P = 2048, linear_variants_extensive s0014) is slower
  with Anderson (611 s against 530 s).
- A refused extrapolation costs an extra `evaluate()` (the trial point is evaluated before it is refused), which the
  sweep counts do not show: the refused sweeps are counted once, as the damped sweep that follows.
- The finite, phase_transition and spatial_exp presets were not measured (linear_variants_finite(_tiny),
  phase_transition, spatial_exp's id axis); nor were the linear_ring presets, which the solve stage refuses.
Other findings fixed: compare_bases compares like with like (both general solves accel "none"; the distance on
commuting data is round-off, < 1e-13); the weak-data learned-part value (8.4e-7, thread-dependent) corrected in the
module docstring (which now states behaviour only), the note and Design, and checked by a new row
(eq. anderson and its numbers) of latex/notes/scripts/check_linear_meanfield_iteration.py; the "NaN at the first
sweep" claim removed (false under Anderson; the damped-estimate test pins accel "none"); a non-finite step is
refused before it enters the Anderson memory (LinearIterationError, so `reference_saddle` warns instead of
crashing); exact_step of an extrapolated sweep documented (the jump divided by its mixing, not comparable with a
damped sweep's).
Final checks (head of linear-meanfield-convergence-2 before this line): full suite, run serially, `3619 passed, 16 warnings
in 3481.56s (0:58:01)`; no exact-solve pin moved (no hash or fixture re-pinned in this round). `ruff check .` and
`ruff format --check .` report only the pre-existing findings in files this branch does not touch (fct/exp.py TRY004,
tests/test_large_data_exp.py and a notebook I001, latex/notes/scripts/{check_a1_test_gaussian,check_large_data_saddle_point,
check_rg_linear_soln,large_data_realised_teacher}.py, scripts/large_data_step_bias.py, the notebooks' formatting); every
file this branch changes is clean. Status stays `in review`.

### Confirmation round (worker, 2026-11-23)
Fixed: `learned_floor` raises ValueError on a NaN error (inf stays fail-safe); `Reference` validates in `__post_init__` that
kernels come with an error estimate; `ansatz_distance`'s `solver_error` is keyword-only and its default is documented as a
round-off-only floor; the config comment, warning text ("resolution floor"), `solve_linear` and `solver_error` docstrings
state the new rule (the residual fallback is a stand-in, not a bound); the weak-data value is documented as moving with the
thread count and with how the problem is assembled (about 2e-7 to 4.5e-6; the check script's 3.6e-6 is the Anderson solve's
real error on its own problem construction, the tight reference agrees with the oracle to 3.2e-9); the reviewer's empty .venv
was removed.
- Known consequence of option (a), for the PI to decide (the rule is NOT changed): under accel "none" it discards a real
  cancellation. On a slow L = 3 problem at Y x 1e-4 the "none" learned part is accurate to about 5e-7 relative, but it is
  flagged unresolved, because the floor is about 10 x 1.1e-9. `compare_bases` forces "none", so it inherits this. No shipped
  preset is affected: their learned parts are 0.2-0.57 against floors <= 9e-10.
Tests of this round: test_linear_anderson, test_linear_meanfield, test_ansatz_meanfield, test_linear_meanfield_note_checks,
test_exp_hashes, test_meanfield_pins, test_config, test_config_constraints: `396 passed in 32.97s`; ruff clean on the changed
files. Status stays `in review`.

## Merge (PM, 2026-11-23)
Reviews:
- First review: MED-1 (learned floor), MED-2 (Ritz estimate), LOW-1 to LOW-3.
- Second review: MED-A (compare_bases floor), MED-B (the 4.5e-6 figure and the eq. anderson check), MED-C (the NaN claim), LOWs.
- Confirmation review: the NaN floor path, the config comment, wording.
All were fixed on linear-meanfield-convergence-2. Item 4 of the confirmation review (under "none" the rule discards a real cancellation) is documented and left for the PI. The PI chose MED-1 option (a) and accepts slow deep-L convergence (no CT variant).

main 17548d8 was merged in:
- fct/config.py: both rules kept.
- preset_hashes.json: the solve lists were regenerated, so 119 exact-linear solve hashes move, including the linear_variants presets. No experiment, train or directory hash moved. Cached exact solves read stale and are re-solved on the next `exp run --stage solve`.

Full suite on the merge: 3725 passed, EXIT 0.
