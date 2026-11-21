---
type: infrastructure
complexity: complex
status: in review
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Put the readout gain of `net.readout = "sqrt_D_over_N"` into the mean-field action

Item 2 of `linear-variants-program`. `linear-meanfield-solver` left the scaled readout out of
scope: `run_meanfield` raises `ReadoutUnsupportedError` for every `net.readout != "N"`, so the
exact linear solve refuses the `large_data` and linear-variants presets. This item puts the gain
into the action and removes that refusal for `sqrt_D_over_N`. Any other readout value is still
refused, with an error naming it.

## Derivation

The network's output is Z = c Vᵀ φ(h^L) / N, with c = `fct.model.readout_gain(readout, D_out)`:
c = 1 for "N", c = sqrt(D_out) for "sqrt_D_over_N" (so c² = D, the convention of
`scripts/large_data_theory.py` and of Section 6.6 of `latex/notes/large_data_saddle_point.tex`).

Integrating out the readout (note, Lemma 1 and eq. 3.4) with F → cF: each output column
f = c F V / N is Gaussian with covariance c² Φ / (λ N), Φ = F Fᵀ / N unchanged. So Φ is replaced
by c² Φ in the data (and determinant) term and nowhere else: the hidden layers, their priors
Σ_l, the tilts and the definition of Φ do not change. The data term of the note is

  (N/2) Σ_α y_αᵀ (c² Φ/λ + I/κ)⁻¹ y_α = (N/2) λ Tr[Yᵀ (c² Φ + α I)⁻¹ Y],   α = λ/κ = λ P D / β,

and, per N, the solver's data term c_lp Tr[Yᵀ(α_eff I + Φ)⁻¹ Y] is the same expression with

  **α_eff = α / c² = λ P D_out / (β c²),     c_lp = λ / (2 c²).**

So the gain rescales two constants of the action together, the ridge α and the learning
prefactor, both by 1/c², and no other. The solver's equations (a)-(c) of
`linear-meanfield-solver` are unchanged: they read α and c_lp from the constants. For
c² = D: α_eff = λ P / β and c_lp = λ / (2 D). The kernel predictor with the gain,
f̄ = c² Φ (c² Φ + α)⁻¹ Y = Φ (Φ + α_eff)⁻¹ Y, is the one `_learning_pieces` already computes, so
the history's `train_mse_theory` needs no change. The map from (β, λ_w, N, D) is that of
`network_constants` with the two divisions by c²; N does not enter (it never did: the action is
per N).

## What the action does not contain (stated, not fixed here)

The action of `fct/meanfield.py` is the paper's: it has no determinant term. The note's action
(eq. 4.2, `S_det`) carries (D / 2N) log det(I + κΦ/λ) from integrating out the D outputs. That
term is O(D/N) relative to the others: negligible when D ≪ N, and an O(1) correction at the
`large_data` ratio γ = D/N = 1 (it enters the note's saddle equation as + γ R, with
R = (Q + τ_eff Σ_z⁻¹)⁻¹). So the solve is **the note's saddle point with the γ R term dropped**:
equal to the limit theory of `scripts/large_data_theory.py` only as γ → 0, and different from it
at γ = 1 by a finite amount, not a vanishing one: that script's saddle point (and the large_data
results, which agree with it) include the term. The tests pin exactly this (see below).
Whether to add `S_det` to the solver's action is a decision for the PI (a follow-up item).

## Hashing

`net.readout` is already hashed (the `net` section, omitted at its default "N"), and
`meanfield_hash` covers `net`, so a solve of a scaled-readout config already has its own hash
and the hashes of "N"-readout configs are unchanged. The gain itself is a function of the
hashed `net.readout` and of D_out, so it gets no field of its own. `network_constants` takes it
as a keyword, `readout_gain`, default 1.0, which divides by 1.0 exactly: the "N" constants are
bitwise those of before.

## Acceptance criteria (tests first)
- Per-mode oracle at large N: an independent solve of the readout-scaled saddle equation of the
  note per latent mode (orthonormal teacher, shared eigenbasis; the equation at large N, where
  the determinant term vanishes) against the exact solve to 1e-8 relative, at several P, D, β
  and λ (N does not enter the action).
- Large-data consistency on the `large_data` constants against `scripts/large_data_theory.py`,
  at a few N, testing the relationship derived above: equal to the theory without the γ R term,
  and off the finite-γ theory by an amount that vanishes linearly in γ.
- "N"-readout results bitwise unchanged; all pinned hashes unchanged; `exp run --stage solve`
  works on a `large_data_tiny`-like config; any other readout value is refused clearly.
- The full suite passes.

## Result (tests in `tests/test_meanfield_readout_gain.py`)
- Per-mode oracle (brentq on the note's per-latent saddle equation at large N, orthogonal-column
  teacher): the solve agrees to better than 1e-8 relative at c² = D for four (P, D, beta, lambda)
  cases (N does not enter the action), and at c² = 1, 4, 9.
- Large data (`large_data` constants, P = 2N, D = N, beta 10, lambda 1, N = 16, 32, 64, 128, one
  teacher draw per N): the solve equals the note's saddle point without the determinant term
  to 3.5e-9, 3.8e-9, 7.4e-9 and 2.0e-8 relative in Phi. Against the full finite-gamma theory of
  `scripts/large_data_theory.py` (gamma = 1) it is off by 0.63, 0.78, 0.67 and 0.60: tr Phi is
  1.29 to 1.36 times the prior's in the solve and 0.74 to 0.88 times in the theory. At fixed D = 32
  the gap to the theory falls with gamma = D/N as 0.78, 0.32, 0.146, 0.070, 0.034 for gamma = 1,
  1/2, 1/4, 1/8, 1/16 (halving from gamma = 1/2 on).
- **Consequence for the large_data presets.** The solve now runs on them, but its Phi is not the
  Phi the large_data runs measure (which agree with the theory including the determinant term):
  comparing a large_data network with it needs the term `(D/2N) log det(I + kappa Phi / lambda)`
  in the action. Not done here; it is a follow-up for the PI to decide (it is also what makes
  the saddle point of the solver and of the note coincide at every gamma).
- The solve runs on `meanfield.n_points` points, with alpha computed from that n (not from
  `data.P`); whether that is the right P for the large_data presets, like the determinant term,
  is left to the follow-up item `meanfield-readout-determinant`.

## Record

### Review round 1
The reviewer verified the maths independently; the findings were robustness, tests and docs.
Found and fixed, each with its test first:
- **`readout_gain` was unvalidated** (silent failure): `network_constants` (so `solve` and
  `_make_problem`) now raises a ValueError naming the value unless the gain is finite, positive
  and has a finite positive square (inf, nan, 0, negative, 1e200 that overflows c², 1e-200 that
  underflows it).
- **Provenance**: the config hash sees `net.readout` but not D_out, which sets the gain, so a
  final.pt of another D_out under the same hash used to be returned silently. final.pt (exact
  payload and the sampled checkpoint payload) now records `readout_gain`, the effective `alpha`
  and `learning_prefactor`; `solve` raises StaleCacheError when they differ from the call's. A
  payload written before the record counts as gain 1.0 (the only gain of the "N" readout), its
  constants uncompared. No hash changed.
- **Lint/format** of the test file (RUF007 -> `itertools.pairwise`, one over-long line).
- **Docs**: the module docstring's data-term prefactor is 1/(2 prior_scale c_r²); the readout
  gain is `c_r` throughout, `c` only the learning prefactor; over-long lines wrapped.
- **Tests that claimed too much**: the unused `N_over_D` parameter and the "N/D = 1, 2, 8" claim
  are gone. The old "default readout is bitwise what it was" test compared the code with itself;
  it is replaced by `test_the_n_readout_solve_is_bitwise_the_one_before_the_gain_existed`, which
  compares with torch.equal against `tests/fixtures/meanfield_exact_linear_readout_n.pt` (Phi,
  Phi_hat and the hash of a small exact-linear "N"-readout config, produced by commit e994620's
  tree, extracted with `git archive e994620`, running the same config).
- **One source of truth**: `READOUTS` stays the action's own set (a readout is refused until its
  action is derived), now said in a comment; the `ReadoutUnsupportedError` docstring says "the
  readouts whose action is derived".
Left to follow-up items: the determinant term and the n_points vs data.P question
(`meanfield-readout-determinant`).
