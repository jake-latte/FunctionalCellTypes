---
type: infrastructure
complexity: complex
status: in progress
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Put the readout determinant term into the mean-field action, and solve on all P points

Follow-up to `meanfield-readout-gain` (its review, 2026-11-21). PI decisions, 2026-11-21: include
the term in the solver, **globally** (every solve, with a hash bump), and the exact linear solve
uses **all P training points by default**.

## Why
Integrating out the D_out readout columns gives, per N, the term
S_det = (D_out / 2N) log det(I + Φ_L / α_eff) = (γ/2) log det(α_eff I + Φ_L) + const, with
γ = D_out / N (`latex/notes/large_data_saddle_point.tex` eq. 4.2; the review confirmed the
coefficient by integrating V out of fct's own `MLP.forward` and `compute_loss`). The action of
`fct/meanfield.py` omits it, so the solver equals the note's saddle only as γ → 0. The size of
the error (relative, in Φ): with readout "N", about 0.07·γ at β = 10 (0.1–0.9% for the
linear_variants finite preset, 3% at β = 1e3); with sqrt_D_over_N, about 0.45·γ (63–67% at the
large_data ratio γ = 1, where it flips tr Φ from 1.3× to 0.82× the prior's). So without it the
solver is unusable on the large_data and linear_variants extensive presets.

Separately, `_make_problem` solves on `meanfield.n_points` (default 100) points, with α from that
n, not from the network's `data.P`; on large_data (P = 128…2048) the solve is a 100-point problem,
and nothing warns.

## Plan
1. **The term.** ∂S/∂Φ_L gains +(γ/2) A, where A = (α_eff I + Φ_L)⁻¹ is already computed, so the
   last layer's conjugate becomes Φ̂_L = −2c A YYᵀ A + γ A. Equations (a), (b), the hidden layers
   and the tilts below L do not change. In the range basis, A = blockdiag((αI + Φ_r)⁻¹, α⁻¹ I):
   the range block gains γ(αI + Φ_r)⁻¹ and the null block of Φ̂_L gains (γ/α) I, which the
   closed-form `lift` must carry. The same term goes into the sampled path's last-layer gradient
   so the two paths keep one action, though the sampled path stays unreachable for now
   (deferred). Report the term in the history (e.g. `s_det`) and, if the solver reports an
   action value, include it.
2. **γ.** γ = D_out / net.N, read from the config (net.N is already hashed in `net`).
3. **Points.** For the exact phi = id solve, n_points defaults to `data.P` (all training points),
   so α_eff = λ P D_out / (β c_r²) matches the network. An explicit smaller `meanfield.n_points`
   is still allowed; then log one line that it is a subset problem with α from that subset.
   Check that the cost at P = 2048 is fine (measure).
4. **Hashes.** A hashed action version moves every solve hash deliberately; regenerate the pinned
   meanfield/solve hashes (presets, fixtures) in one commit that says why. Old caches must become
   *stale*, never silently loaded. The train/data/net hashes do not move.
5. **Docs.** design.md (the action, the hash version, the points rule), the module docstrings,
   and a short addition to the notes giving the modified equation (c) and the null-block lift.

## Acceptance criteria (tests first)
- Per-mode oracle at finite γ: an independent solve of the note's per-mode saddle *with* the
  +γ R term agrees with the exact solve to 1e-8 relative, at several γ (1, 1/2, 1/8, 1/64),
  c² ∈ {1, D}.
- Large data: on the large_data constants (P = 2N, D = N, β = 10, λ = 1) the solve now equals
  `scripts/large_data_theory.py`'s finite-γ saddle (with γR) to 1e-6 relative at N = 16…128; the
  previous O(1) gap test is replaced.
- γ → 0: with N → ∞ at fixed D, the solve tends to the old action's (difference ∝ γ).
- Null-block lift: the lifted Φ̂_L's null-space block equals (γ/α) I plus the old term to
  round-off.
- n_points defaults to P for the exact solve; an explicit subset logs its line; the α recorded in
  the payload is from the points used.
- Every solve hash moved, and is pinned anew; an old-version cache is reported stale, not loaded.
- Full suite green; ruff adds no errors.

## Also fold in (low findings of the readout-gain confirmation review, same code)
1. `_check_provenance` refuses a cache when the cfg overrides both alpha and learning_prefactor
   even though the gain then has no effect: compare the effective constants (and now gamma /
   action version / points used), and the gain only when it affects them.
2. `load_meanfield` reads final.pt with only the hash check: run the same provenance check there.
3. The `solve` docstring says the hash does not cover D_out — wrong. State the real gaps.
4. The fixture provenance: commit a small script under scripts/ that regenerates any fixture
   this item creates.
5. `_checked_gain_squared`: reject bool, convert to float first, and check the derived constants
   are normal floats, not just c_r².
6. Add one test of provenance on the sampled checkpoint payload path.

## Record
