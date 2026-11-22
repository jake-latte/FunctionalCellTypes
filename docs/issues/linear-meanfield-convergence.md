---
type: infrastructure
complexity: complex
status: in progress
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
