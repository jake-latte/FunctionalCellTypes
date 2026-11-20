---
type: infrastructure
complexity: complex
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Solve the linear mean field exactly; raise for every other activation

PI request, 2026-11-20. `relu-tilt-rule` is deferred: the mean-field solver raises whenever
`phi` is not `id`. For `phi = id` the single site is Gaussian, so no sampling is needed: the
solver iterates the saddle-point equations to convergence. A switch keeps the sampling route
for linear networks as a future cross-check (exact vs sampled single site, once trained
networks are compared to the mean field), but that route raises deliberately for now; its
correctness is out of scope.

## The equations (from the action in `fct/meanfield.py`)

S = -½ Σ_l Tr Φ_l Φ̂_l + c Tr[Yᵀ(αI + Φ_L)⁻¹Y] - Σ_l ln Z_l, layers l = 1..L,
Σ_1 = prior_scale·Φ0, Σ_l = s Φ_{l-1} (s = prior_scale·g²), tilt T_l = Φ̂_l + λ_r I.
With φ = id the site density is N(0, Σ_l) · exp(-½ hᵀT_l h), so ln Z_l = -½ ln det(I + T_l Σ_l) exactly, and:

- (a) Φ_l = ⟨hhᵀ⟩_l = Σ_l (I + T_l Σ_l)⁻¹, evaluated as S(I + S T_l S)⁻¹S with S = Σ_l^{1/2},
  which is finite when Σ_l is singular (P > D_in makes Φ0 singular). Normalisable iff
  I + S T_l S ≻ 0.
- (b) l < L: Φ̂_l = s · T_{l+1}(I + Σ_{l+1} T_{l+1})⁻¹. This is the existing "direct" form
  s(Σ⁻¹ - Σ⁻¹⟨hhᵀ⟩Σ⁻¹) rewritten without Σ⁻¹ (Woodbury), so no Φ_l is inverted.
- (c) Φ̂_L = -2c A Y Yᵀ A, A = (αI + Φ_L)⁻¹ (unchanged, `_last_stein_target`).

## Iteration (confirmed by the PI, 2026-11-20)
- Start at Φ̂ = 0 (the prior; always normalisable).
- One sweep: forward through (a) for l = 1..L, then back through (c), (b) to get Φ̂_new. Damped
  update Φ̂ ← (1-η)Φ̂ + η Φ̂_new, η from `solver` settings (start 1).
- Convergence: max_l ||Φ_l^new - Φ_l|| / ||Φ_l|| < tol (default 1e-10, float64).
- If a sweep loses normalisability or the residual grows, revert and halve η. Below a floor,
  raise `UnconvergedSolveError`, as the solver does now. A cap on sweeps raises the same way.
- Returns the same `SolveResult` (Φ, Φ̂, history), with `samplers = []`, and a short history
  (residual and η per sweep). `run_meanfield` and `load_meanfield` work on it and cache it, and
  `exp run --stage solve` and `jobs/fct_solve.sh` run it unchanged.

## Interface
- `solve(...)` and `run_meanfield(...)` raise `NotImplementedError` (a named subclass,
  for example `NonlinearMeanFieldDeferred`), naming `relu-tilt-rule`, whenever phi is not
  `fct.activations.identity` / `net.phi != "id"`. They raise before any work is done.
- New field `meanfield.linear_single_site: Literal["exact", "sampled"] = "exact"`. "sampled"
  raises `NotImplementedError("sampled linear single site: deliberately disabled until ...")`.
  The field enters the result hash only at its non-default value, under the existing
  conventions for hashed fields.
- The exact result's hash covers the problem constants and the iteration's tolerances, and not
  the sampler fields. No existing cache can be a linear exact solve. (Correction, review round 1:
  a sampled solve of a phi = id setting cached before this change does go stale: it reads
  `stale` and `exp run --stage solve` refuses it with a StaleCacheError advising a fresh ROOT.)
- The sampling code stays in the module, unreachable from the public API. The existing tests of
  the sampled solver call a private entry (for example `_solve_sampled`), the old body of
  `solve`, so that the machinery keeps being tested and does not rot.
- Out of scope: the scaled readout (`net.readout = "sqrt_D_over_N"`, the large_data presets) is
  still refused by the solver. Comparing large_data networks with the mean field later needs
  the readout gain in the action, which is a follow-up item.

## Acceptance criteria (tests written first)
- tanh, relu and sigmoid each raise the deferral error from `solve`, `run_meanfield` and the
  CLI solve stage. `id` with "sampled" raises its own error.
- L = 1 against an independent oracle: with an orthonormal teacher (XXᵀ ∝ YYᵀ, a shared
  eigenbasis), (a)+(c) reduce per eigenmode to the scalar equation
  φ = σ / (1 + (λ_r - 2c y/(α+φ)²)σ), with σ = prior_scale·x-eigenvalue. Solve it by scalar
  root-finding on the physical branch. The matrix iteration must match it to 1e-8 relative,
  including modes with σ = 0 (P > D_in).
- Any L (test L = 1, 2, 3, with g ≠ 1 and λ_r > 0): at the returned point, autograd of the
  closed-form Gaussian action S(Φ, Φ̂) gives ∂S/∂Φ and ∂S/∂Φ̂ ≈ 0 (relative 1e-8). This is
  an oracle independent of how (a) and (b) are coded.
- The prior limit: Y = 0 gives Φ_l = the prior kernels exactly (c = 0 also).
- Normalisability: a strong data term that makes the undamped step non-normalisable is cured by
  halving η and still converges. One with no normalisable fixed point raises
  `UnconvergedSolveError` and does not return garbage.
- Cache round trip through `run_meanfield` / `load_meanfield`, and the hash of a default
  config is pinned.
- The full suite passes. The sampled-solver tests are moved to the private entry and still pass.
- Notebooks and docs that call the solve on tanh networks (modularity etc.) are listed in the
  report. Their cells now raise by design, and they are not edited unless trivial.

## Follow-ups
- `linear-meanfield-convergence` (review round 3): a stopping rule on a step-based error estimate
  (linear_tol bounds the residual, and at slow contraction the kernels' error is up to 300 times
  it); and the Y = 0 reference solve, which doubles the runtime at λ_r > 0, depends only on
  (Φ0, L, s0, g, λ_r), so it could be cached or reused across settings that share those.
  Found while writing the note (code unchanged):
  - `_iterate` runs `_check_infinite_residuals` before the convergence test, so a sweep with a
    finite residual below tol could still raise if 50 of the last 100 were infinite.
  - The lifted `Point.Phi_hat` (the iterate) has zero null blocks, while `Phi_hat_new` has the
    exact ones from `lift_tilts`; only `Phi_hat_new` is the saddle tilt, and consumers of a lifted
    point could mix them up.
  - For 10 sweeps after an infinite residual is accepted the window bound is inf, so no finite
    residual is rejected: halving gives no divergence protection there.
- `linear-meanfield-note`: the latex note on this iteration.
- `relu-tilt-rule`: deferred, still blocked.

## Implementation (branch `linear-meanfield-solver`)
- `fct/linear_meanfield.py` (pure): (a) as S(I+STS)⁻¹S (Cholesky decides normalisability), (b) as
  s(I+TΣ)⁻¹T, (c); tilts G(Φ) by a backward Gauss–Seidel pass ((c), then (b) from the tilt just
  computed), so (b) and (c) hold exactly at (Φ, G(Φ)), which is what is returned.
- Convergence: max_l ||Φ_l^a − Φ_l||/||Φ_l|| < linear_tol, Φ^a = (a) at G(Φ) and the prior of the
  returned Φ (∂S/∂Φ̂ = ½(Φ^a − Φ)); η-independent. The Φ̂ fixed-point residual was rejected: at the
  network's prior scales (s = g²/λ_w in the thousands) the deep sweep map has an eigenvalue near 1
  along which Φ moves while Φ̂ changes by 1e-8 of its norm.
- Damping: start linear_eta, halve on loss of normalisability or when the residual exceeds the
  largest of the last 10 accepted sweeps (non-monotone; a strict comparison with the last sweep
  hit the floor on converging iterations whose residual falls like 1/k). η does not grow back
  (regrowth to 2η made several problems oscillate, also at L = 1). [Superseded in review round 1
  by the range-block iteration: ] Tilts are projected onto
  range(Φ0) before (a): with P > D_in and small α, (c) is ~ −2cYYᵀ/α² in null(Φ0), whose
  round-off otherwise floors the residual near 1e-6.
- Hash: `MeanFieldConfig.hash_payload(phi)`; the exact payload is the problem fields +
  `EXACT_LINEAR_FIELDS`. Non-id hashes unchanged; 41 linear preset solve pins recomputed.
  `exp.json` omits the new fields at their defaults.
- Oracles: L = 1 per-mode bisection 6e-11 (Φ), 1e-12 (Φ̂), σ = 0 modes 1e-15 absolute; autograd
  stationarity ≤ 5e-11 (∂S/∂Φ̂) and ≤ 1e-16 (∂S/∂Φ) for L = 1, 2, 3 (g 1.3, λ_r 0.2, D_in < P too).

## Limits found (superseded by the review-round-1 survey below)
The damped Picard iteration from the prior is not globally convergent. Synthetic (P 8, L 1–3,
Y scale 0.2–0.8): 19 of 20 converge (fails: scale 0.8, L 3, D_in 12). Modularity grid with
phi = id (preset constants, λ_w 2e-4): 12 of 18 converge — every L = 1; L = 3 and 5 at λ_r = 0
except object_action; L = 3, λ_r = 1e-3 for linear_teacher / what_where (~5000 sweeps, 30 s).
Fail (damping floor): object_action L 3 / 5, and L 5 with λ_r = 1e-3. At a fixed point the sweep
Jacobian is benign (e.g. eigenvalues in (−4.6, 0.13)); the failure is global (the flow from the
prior leaves the basin) or a slow direction. Candidate follow-ups: continuation in the data
strength (scale YYᵀ from 0 to 1, each stage from the last), or Anderson acceleration / Newton.

## Review round 1 (fixes, 2026-11-20)
- (1) The iteration runs on the r × r range block of Φ0 (`linear_meanfield.reduce`; rank by
  `RANK_RTOL = 1e-12` of λ_max, boundary tested). (b) was computed on the full space, where the
  null blocks (−2cYYᵀ/α², times s per layer) leaked round-off into the range block. Φ is lifted
  as V_r Φ_r V_rᵀ; Φ̂'s null blocks come from the closed-form block solution of (b), (c)
  (`lift_tilts`; ∂S/∂Φ = 0 holds there, checked by the autograd oracle at P 12, rank 4, α 1e-3,
  L 2, 3, to the oracle's own round-off ~3e-8 at ‖Φ̂_L‖ 1e6; the code before this round hit the
  damping floor on those problems).
- (2) Infinite residuals (G(Φ) not normalisable): taken only while the window holds one, and more
  than `MAX_INF_RUN = 100` in a row raise [superseded in round 2: the rule is now
  `MAX_INF_IN_WINDOW` = 50 infinite residuals among the last `INF_WINDOW` = 100 accepted sweeps].
  A stricter rule (inf only from inf, and only with a
  better margin) refused four converging synthetic problems; runs of consecutive infinite
  residuals on converging problems are ≤ 39 sweeps, on non-converging ones 594–3000.
- (3) Config comment and module docstring describe the rule run (saddle residual against the
  largest of the last 10 accepted sweeps, no η regrowth).
- (4) History: `exact_learned` = ‖Φ − Φ_prior‖/‖Φ‖ (Φ_prior: kernels at Φ̂ = 0, the rate tilt
  and no data) and `exact_resid_learned`. linear_tol does not resolve a learned part at
  round-off level; tol is unchanged.
- (5) Stale caches: a SAMPLED solve of a phi = id setting cached before this branch now reads
  `stale` (its hash moved with the 41 pins); `exp run --stage solve` refuses it with a
  StaleCacheError advising a fresh ROOT. Recorded here and in tests/test_exp_hashes.py.
- (6) η never grows back (tried: regrowth to 2η made L = 1 problems oscillate); left for
  `linear-meanfield-convergence`.
- (7) `kernels` reuses `prior_cov`; long `_solve_sampled(...)` calls in tests formatted.

### Survey after the round (tol 1e-10, cap 10000 sweeps; its learned column measured the rate tilt at L ≥ 2, see round 2)
Modularity grid with phi = id (preset constants, λ_w 2e-4; "learned" = ‖Φ − Φ_prior‖/‖Φ‖ max over
layers, "res/learned" = residual relative to it):

| setting | result | sweeps | learned | res/learned |
|---|---|---|---|---|
| L1 r0 (lt / oa / ww) | converged | 1 | 2e-6 / 2e-6 / 2e-6 | 5e-6 / 4e-5 / 3e-5 |
| L1 r1e-3 (lt / oa / ww) | converged | 2 | 2e-4 / 5e-6 / 5e-6 | 1e-7 / 3e-9 / 2e-9 |
| L3 r0 (all three) | converged = the prior | 1 | 2e-13 – 3e-13 (round-off) | not resolved |
| L3 r1e-3 (all three) | converged | 4459–5623 (11–18 s) | 4e2 – 6e2 | 2e-13 |
| L5 r0 (all three) | converged = the prior | 1 | 3e-15 – 7e-15 (round-off) | not resolved |
| L5 r1e-3 (all three) | sweep cap, still falling | 10000 | — | residual 3e-6 – 8e-6 |

So 15 of 18 converge, but 6 of those (L ≥ 3, λ_r = 0) are the prior: the data term is below
round-off at prior scale (g²/λ_w)^L, and nothing is learned to resolve. The earlier failures of
object_action L3 / L5 (damping floor) were numerical (the null-block leak) and are gone.
Synthetic (P 8, Y 0.2–0.8, L 1–3, D_in 5 / 12, α 0.4): 19 of 20 converge (Y 0.8, L 3, D_in 12
raises after 100 sweeps at infinite residual). P 12, α 1e-3: D_in 4, L 2 / 3 converge; D_in 12,
L 2 / 3 raise after 100 sweeps at infinite residual (no null space there: not a round-off case).

## Review round 2 (fixes, 2026-11-20)
- (1) The learned part is measured against the saddle point without data, Φ_prior = the same
  iteration at Y = 0 in the same reduced basis, solved first (`_prior_saddle`). Round 1 used
  the kernels at Φ̂ = 0, which under a rate tilt are not that point ((b) carries λ_r back:
  Φ̂_{L−1} = sλ_r(I + λ_rΣ_L)⁻¹ at Y = 0), so its "learned 4e2–6e2" at L3 λ_r 1e-3 was the rate
  tilt. If the Y = 0 solve does not converge, `exact_prior_converged` is False and the learned
  part NaN; the data solve returns or raises as before. Tests: against the Y = 0 saddle; Y = 0
  gives learned = 0 at L 2, 3 with λ_r > 0; the undefined case.
  The slow convergence at L ≥ 3, λ_r > 0 is the rate-tilt chain: the Y = 0 solve takes exactly
  as many sweeps as the data solve (5623 / 4459 / 4767 at L3).
- (2) `exact_resid_learned` is removed (the saddle residual sits far below Φ's round-off, so it
  counted digits of round-off). The learned part is resolved only above
  `learned_floor = max(linear_tol, 1e4 eps)` [superseded in round 3: the floor is round-off alone,
  `LEARNED_FLOOR_EPS` = 100 eps] (Φ and Φ_prior are each converged to linear_tol
  relative to ‖Φ‖; the eps term covers a linear_tol set below round-off, see LEARNED_FLOOR_EPS).
  Below it: `PriorToWorkingPrecisionWarning` and `exact_learned_resolved` False per layer.
- (3) design.md describes `_acceptable` as run; the round-0 projection note above is marked
  superseded.
- (4) The infinite-residual guard counts 50 of the last 100 accepted sweeps
  (`_check_infinite_residuals`, names the layers); converging problems have at most 39 in any
  100, non-converging ones 100. Alternating case tested.
- (5) The autograd oracle runs in an eigenbasis of Φ0 with exact zero null blocks; the small-α
  stationarity test holds at 1e-9.
- (6) The learned-part test reuses its solve; `solve_linear` is split into `_start`,
  `_iterate`, `_prior_saddle`, `_warn_if_unresolved`.

### Survey after round 2 (modularity grid, phi = id, tol 1e-10)
Cap 10000 sweeps, except L5 λ_r 1e-3 capped at 3000 (each would take up to ~1.5 h at 10000 now
that the Y = 0 solve runs too; at 10000 in round 1 the residual was still 3e-6 – 8e-6).

| setting | result | sweeps (Y = 0 solve) | learned (data only, per layer) | resolved |
|---|---|---|---|---|
| L1 r0 (lt / oa / ww) | converged | 1 (1) | 2.1e-6 / 2.3e-6 / 1.6e-6 | yes |
| L1 r1e-3 (lt / oa / ww) | converged | 2 (1) | 1.5e-4 / 4.8e-6 / 4.5e-6 | yes |
| L3 r0 (all three) | converged | 1 (1) | 6e-14 – 3e-13 | no: warned, the prior to working precision |
| L3 r1e-3 lt | converged | 5623 (5623) | 3.9e-5, 7.7e-5, 1.5e-4 | yes |
| L3 r1e-3 oa / ww | converged | 4459 / 4767 (same) | 5e-7 – 1.7e-6 | yes |
| L5 r0 (all three) | converged | 1 (1) | 1e-22 – 7e-15 | no: warned, the prior to working precision |
| L5 r1e-3 (all three) | sweep cap (3000) | — (cap) | undefined (Y = 0 solve capped) | no |

So 15 of 18 converge; the data-learned part is resolved in 9 (all L1, and L3 with λ_r 1e-3); 6
return the prior to working precision (L ≥ 3, λ_r = 0: the data term is below round-off at
prior scale (g²/λ_w)^L); 3 hit the cap with their Y = 0 reference.

## Review round 3 (fixes, 2026-11-20)
- (1) linear_tol is a threshold on the saddle residual, not on the kernels' error: at slow
  contraction the error is about residual / (1 − ρ). New history key `exact_error_estimate`
  (ρ̂ = mean ratio of the last 10 residuals; NaN before three sweeps, inf if they did not fall;
  unreliable while η is halved, for oscillating residuals, at round-off). It tracks the error
  within a factor 3 on a slow per-mode-oracle problem (ρ ≈ 0.91, error 11 × tol). The
  learned-part floor is now round-off alone, `LEARNED_FLOOR_EPS = 100` eps (2.2e-14; the largest
  round-off of the learned part seen against 50-digit oracles up to L = 5 was about 30 eps); the
  learned part relies on the two solves' errors cancelling, which is tested (learned 1e-7 known
  to 1e-6 relative while the kernels are off by 1e-9). Comments in the module, config.py and
  design.md say so; the warning says "round-off floor".
- (2) The Y = 0 reference solve (`reference_saddle`) warns with its reason when it fails
  (`ReferenceSolveFailedWarning`), is logged at start and end, and runs before
  `history["time"]` starts.
- (3) Its cost and reuse are in Follow-ups.
- (4) Per-mode oracle for any L (2L scalar equations per eigenmode, scipy root-finding with
  continuation in λ_r and Y); the self-referential test is gone. Tested: the Y = 0 saddle
  (L 2, 3, λ_r 0.2) to 1e-8, the learned part to 1e-6 relative, the cancellation, the estimate.
- (5)–(8) Floor comment rewritten; `_check_infinite_residuals` in the docstrings and design.md;
  the INF_WINDOW comment states the rule (measurements here: converging problems had at most
  39 infinite residuals in any 100 sweeps, non-converging ones 100); `_iterate` returns its last
  sweep; the guard test asserts at most INF_WINDOW sweeps.

### Survey after round 3 (modularity grid, phi = id; L5 λ_r 1e-3 not re-run, capped in round 2)

| setting | sweeps | residual | error estimate | learned (per layer) | resolved |
|---|---|---|---|---|---|
| L1 r0 (lt / oa / ww) | 1 | ≤ 9e-11 | — (1 sweep) | 2.1e-6 / 2.3e-6 / 1.6e-6 | yes |
| L1 r1e-3 (lt / oa / ww) | 2 | ≤ 2e-11 | — (2 sweeps) | 1.5e-4 / 4.8e-6 / 4.5e-6 | yes |
| L3 r0 (all three) | 1 | ≤ 4e-25 | — | 6e-14 – 3e-13 | yes (above 2.2e-14) |
| L3 r1e-3 lt / oa / ww | 5623 / 4459 / 4767 | 1e-10 | 3.1e-8 / 2.6e-8 / 2.7e-8 | 4e-5 – 1.5e-4 / 6e-7 – 1.7e-6 / 6e-7 – 1.7e-6 | yes |
| L5 r0 (all three) | 1 | ≤ 6e-33 | — | 0 – 6e-15 | no: warned, the prior to working precision |
| L5 r1e-3 (all three) | cap (round 2) | — | — | undefined | no |

Converged 15 of 18; learned part resolved in 12 (all L1, all L3), the prior to working precision
in 3 (L5, λ_r = 0), undefined in 3 (L5, λ_r = 1e-3, cap). At L3 λ_r 1e-3 the kernels' error is
about 3e-8, 300 times linear_tol, while their learned parts are accurate through cancellation.
