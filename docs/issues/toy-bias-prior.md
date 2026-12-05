---
type: infrastructure
complexity: complex
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# The output bias's scale and a prior on the biases (T2b)

Work item T2b of `toy-program.md`, before T5 runs the toy preset with SGLD. It implements the PI's
decisions of 2026-12-05, which resolve MED-1 and MED-2 of `toy-net-bias.md` and supersede item 2
("no prior") of the program's first PI decisions.

## PI decisions (2026-12-05)
1. The output bias enters as c / sqrt(N): Z += c / sqrt(N), N the width of the last hidden layer.
2. A Gaussian prior with O(1) variance on every bias (each hidden b_l and the output c), with the
   weight prior's β convention: the loss term 1 / (2 β_law bias_var) ‖b‖², β_law = β under SGLD
   and 1 under Adam. A separate loss part, `bias_l2`, present only with `net.bias`; `weight_l2`
   stays bias-free.
3. SGLD stays allowed for relu and tanh with biases, so the refusal of SGLD + bias with
   rate_lambda = 0 goes. The SGLD start check covers the bias prior's curvature.

## Acceptance criteria
1. Z = c_r Vᵀ φ(h^L) / N + c / sqrt(N) for `MLP` and `EnsembleMLP`.
2. The prior term and its gradient match a hand computation; its β scaling leaves the law
   N(0, bias_var) under SGLD and is the ridge under Adam.
3. bias = false is bit for bit unchanged: pins, fixtures, test_exp_hashes, test_train_pins.
4. `bias_l2` is a loss part and a history key exactly when the net has biases.
5. SGLD with relu (or tanh, or id) and biases and rate_lambda = 0 is accepted.
6. The SGLD prior check covers the biases.
7. A resumed run with biases equals an uninterrupted one.
8. The hash of every config with biases moves; no bias-free hash moves.
9. ruff is clean and the full suite passes.

## Design
- **Forward pass.** `fct.model._output_bias(c, N)` returns c / sqrt(N), used by both forward
  passes. N is `self.N`, the width the readout's 1/N uses. The readout gain c_r does not
  multiply it.
- **Where bias_var lives: `train.bias_var: PosFloat = 1.0`, beside weight_lambda.** The prior is
  a coefficient of the loss, and the loss's coefficients are built from the train section alone
  (`loss_coefficients(tc)`, called from train, lrtune and large_data_view). In `net` it would
  have needed a second argument at every call. It is a variance, as the PI stated it, not a
  precision like weight_lambda: the biases are O(1) numbers, and `bias_var = 1` says so directly.
  It is not a shared `ExpConfig` field; an experiment axis can name `train.bias_var`.
- **Coefficient.** `fct.train.bias_prior_coefficient(tc) = 1 / (2 law_beta(optimizer, beta) bias_var)`,
  the same form as `prior_coefficient`. `LossCoefficients` gains `bias: float = 0.0`, so the
  tests' hand-built coefficients without it keep their meaning.
- **Loss.** `compute_loss` adds `coefficients.bias * net.bias_l2()` and the part `bias_l2` when
  `net.has_bias`, after `neg_l2` and before `loss`. `MLP.bias_l2` and `EnsembleMLP.bias_l2`
  (per member) sum the squares of b and c through `fct.model.bias_items`, which raises for a net
  without biases rather than returning a silent 0. `_history_keys(tc, bias)` adds `bias_l2` after
  `rate_l2` (and `neg_l2`) exactly when `net.bias`, so the history and the loss parts agree
  (`_record` checks it).
- **SGLD check.** `make_weight_penalty` calls `_check_sgld_step_resolves_the_bias_prior` for a
  net with biases under SGLD: N lr / (2 β bias_var) >= 1 diverges on the bias prior alone and is
  refused, naming bias_var. The bias prior is iid, so its stiffness is 1; spatial priors refuse
  biases, so only the plain path needs it. `prior_stiffness` (the spatial factors) is unchanged.
- **Validators.** `_sgld_confines_the_hidden_bias` is removed. New: `_bias_var_needs_biases`
  refuses bias_var off its default when net.bias is false, since it would be silently ignored
  (and is not hashed there). An experiment that crosses a `train.bias_var` axis with
  `net.bias = [false, true]` therefore fails loudly on its bias-free settings with a value off 1.
- **Hashes.** `BIAS_VERSION = 2` in fct/config.py, folded into `section_hash` as
  `bias_version` when `net.bias` is true and "net" or "train" is among the sections: both the
  forward pass (c / sqrt(N)) and the loss (the prior) changed. Version 1 is the absence of the
  key, as for SGLD_STEP_VERSION. `train.bias_var` is hashed at any value when net.bias is true
  (it changes the law even at its default, relative to version 1) and deleted from the hashed
  train section otherwise. It is therefore not in `HASH_OMITTED_AT_DEFAULT`, whose rule is
  "omitted at the default" rather than "omitted without biases". A bias-free hash has neither
  key, so it is unchanged. LOSS_VERSION and MODEL_VERSION do not move, because no bias-free loss
  or forward pass changed.
- **Test-side payloads.** The four hand-built train payloads (test_config_constraints, test_sgld,
  test_sgld_step_scale, test_spatial_prior) delete `train.bias_var` by name, with a comment, and
  do not read the production table. `test_the_net_hash_of_a_biased_config_carries_the_bias_version`
  builds a biased net hash by hand, with `bias_version: 2`, and checks that the version-1 payload
  gives a different hash.
- **Initialisation.** The biases still start at 0 under both `net.init` laws, the prior's mode,
  and draw nothing, so a seed gives the same weights with or without biases. Under
  `net.init = "prior"` they are not drawn from N(0, bias_var). That would need a draw from a
  generator separate from the weights' to keep this property. Not asked for; left as is.
- **toy_analysis.** It reads `net.b` (L = 1) and never `c`, so the c scaling does not touch it.
  See "Open for the PI" for b.

## Measurements
- **Curvature probe** (the reviewer's tmp/review_probe_bias.py, copied to tmp/probe_bias.py: L = 1, φ = id,
  P = 64, D_in = 8, D_out = 2, β = 100, weight_lambda = 1, rate_lambda = 1e-2, lr = 1e-3/N; the
  largest loss-Hessian eigenvalue at the initial net, by Lanczos):

  | N | no bias | bias, c unscaled (before) | bias, c / sqrt(N) and prior (after) |
  |---|---|---|---|
  | 64 | 3.123 | 32.62 | 3.139 |
  | 256 | 3.389 | 128.6 | 3.398 |

  Before, the bias top eigenvalue was N / D_out (32, 128). After, c's data curvature is
  1 / D_out = 0.5, below the weights', and the top eigenvalue is the bias-free net's to 0.5%.
- **SGLD smoke** (tmp/smoke_toy.py; task toy, sectors [2, 2] with radii [1, 0.5], P = 64,
  N = 32, L = 1, bias on, β = 100, weight_lambda = 1, rate_lambda = 1e-2, bias_var = 1,
  3000 epochs, lr = 0.05 / (N λ_max) at the initial net):

  | setting | λ_max(init) | lr | step N lr | final mse | max \|c\| | max \|c_r Vᵀb/N\| | rates ≥ 0 |
  |---|---|---|---|---|---|---|---|
  | id, neg_lambda 10 | 4.118 | 3.79e-4 | 0.0121 | 0.072 | 1.06 | 0.20 | 0.976 |
  | relu | 0.3563 | 4.39e-3 | 0.140 | 0.037 | 0.70 | 0.13 | 1.000 |
  | tanh, neg_lambda 10 | 3.387 | 4.61e-4 | 0.0148 | 0.115 | 0.95 | 0.23 | 0.953 |

  Every history entry is finite in all three. The chains move b to O(1) means (0.82, 0.46,
  0.73), and c reaches O(1), within the prior's scale: c / sqrt(N) cancels the readout's offset
  c_r Vᵀ b / N, which is about 1/sqrt(N) for a V not aligned with b.
- **c under Adam on the toy** (tmp/smoke_adam.py, library priors weight_lambda = 2e-4 and
  rate_lambda = 1e-3, 4000 epochs at lr 1e-2, N = 32 and 128): max |c| is 0.0007 to 0.007. The fit
  makes Vᵀ b nearly vanish instead (max |c_r Vᵀb/N| ≤ 0.015). The toy target is zero-mean, so
  it needs no large c.

## Tests (tests/test_bias_prior.py, written first, 24 tests after review round 1)
- c / sqrt(N) in the forward pass for MLP (L = 1, 3; N = 4, 9) and EnsembleMLP.
- The coefficient for Adam and SGLD. The bias_var default and its positivity.
- The term and its gradient against a hand computation. The ensemble part is per member.
- β · (bias term) = ‖b‖² / (2 bias_var) at β = 1, 10, 300.
- `bias_l2` in the history only with biases; the bias-free loss parts unchanged.
- SGLD + bias + rate_lambda = 0 accepted for id, relu and tanh. bias_var without biases refused.
- bias_var in the hash with biases; the hand-built biased net hash with bias_version.
- The SGLD prior check trips on the bias prior alone (bias_var 0.4) and passes at 1.
- A resumed SGLD run with biases and no rate penalty, relu and tanh, equals an uninterrupted
  one bit for bit, history included.
- The fit of an offset through c, with b frozen: at a law β of 1e4 c reaches the predicted
  fraction (mse < 1e-8); under Adam with bias_var = 1 it reaches the ridge optimum
  offset sqrt(N) / (1 + D_out).

Updated: tests/test_net_bias.py (the forward test's c / sqrt(N); the old refusal test removed, its
acceptance is in the new file), and the four hand-built train payloads.

## What I ran
See the report for the targeted tests, ruff, and the full suite line.

## For T5: online learning (T6)
With online learning (T6, PI-chosen: the loss is the batch mean, not the sum over P), the rate
term's pull on b no longer grows with P: the prior-to-rate curvature ratio on b becomes
1 / (rate_lambda bias_var), with P dropping out. For relu it is larger, since only the samples on
which a neuron is active give the rate term curvature in its b. The PI keeps bias_var = 1, so T5
must choose rate_lambda so that this ratio is much less than 1, or report the shrinkage of b
relative to toy.tex's b* (T4's bias ratios).

## Open for the PI
- **Under Adam the unit prior on c is not weak.** The data curvature in c is β / D_out in the
  law against the prior's 1 / bias_var. At Adam's β = 1, with D_out = 2, an offset carried by c
  alone is fitted only to a third (test
  `test_under_adam_the_unit_prior_shrinks_c_to_the_ridge_optimum`). y = M z + const with an O(1)
  const needs c = const · sqrt(N), far beyond the prior's scale. Under SGLD at β = 100 the same
  fit reaches 98%. The toy's targets are zero-mean, and its c stays at 0.007 or less under Adam
  (above), so T5 is not affected. A task with a mean offset under Adam would be, unless
  bias_var is raised.
- **The bias prior competes with the rate term on b.** For φ = id the rate term pulls b with
  (rate_lambda P / 2) ‖b‖², and the prior with ‖b‖² / (2 bias_var), at every β: a ratio of
  1 / (rate_lambda P bias_var). At the smoke's settings (P = 64, rate_lambda = 1e-2) it is 1.6. At
  the library's rate_lambda = 1e-3 it is 16, so the prior dominates b. toy.tex's b* = s_S(−u)
  comes from the energy and the positivity alone. T5 should choose rate_lambda P bias_var ≫ 1
  for b to follow it, or T4's bias ratios should be read with the prior in mind. `prior_shift`
  in fct/toy_analysis.py covers the weight prior on U, not this.

## Review round 1 (verdict: merge)
Fixed on this branch:
- MED-1: the ensemble's c / sqrt(N) at a non-unit gain (readout "sqrt_D_over_N"), checked
  against `member(j)`. A mutant that multiplies c by the gain fails it.
- LOW-1: a bias-free SGLD config at step N lr = 5 >= 2 beta = 4 is accepted, while the same
  config with biases is refused. This pins the `net.has_bias` guard.
- LOW-2: the bias step check at beta = 4.
- LOW-3: a hand-built biased train-only payload pins bias_version and bias_var at its default.
- LOW-4: the `make_net_from_config` docstring gives the real reason the biases start at 0.
- LOW-5: the `LossCoefficients` docstring says that bias = 0 means no bias prior.
- LOW-6: the bias_var axis crossed with net.bias (Design, Validators).
- The online-learning ratio for T5 (section above).

## Merge (2026-12-05)
Review: merge (no production bugs), after a round of test tightenings. PM full suite at 74d40a3: 4162 passed.
Fast-forwarded to main.
