---
type: data-science
complexity: complex
status: in progress
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Verify the toy model's predictions (latex/article/appendix/toy.tex) in the fct pipeline

PI brief (todo.md, 2026-12-04):
1. Add the functionality the toy model needs:
   a) a penalty on negative firing rates;
   b) a task 'toy': like linear_teacher but with W_X = I, and latents symmetric with bounded support in
      each symmetry sector (restricting to Gaussians with degenerate spectra is acceptable).
   The fixed variance of V is taken to be implemented by the L2 penalty.
2. A new experiment preset covering different latent spectra, and three activation settings:
   phi = id with the negativity penalty; relu without it; tanh with it.

## The toy model, in pipeline terms

| toy.tex | fct |
|---|---|
| h = U z + b, f = V h + c (one hidden layer) | net.L = 1; **biases b and c are new** (the MLP has none) |
| energy E‖h‖² | the rate penalty rate_lambda · Σ φ(h)² (exactly ‖h‖² for φ = id) |
| positivity h ≥ 0 | **new negativity penalty** (soft) |
| ‖V‖²_F = v | the weight prior weight_lambda (it also acts on U: a deviation from the toy) |
| f = M z, M with orthonormal columns (D × K) | MSE against y = M z |
| Σ = S Λ Sᵀ, M sectors of dimension d_α, variance λ_α | **new task 'toy'** |

Why the biases are required: with z symmetric and zero-mean and no bias, h_i = u_iᵀz ≥ 0 for every z
forces u_i = 0. The toy's mechanism is the bias b_i = s_S(−u_i), which shifts each neuron to
positive. An output bias c is needed to cancel V b, because the targets are zero-mean.

Predictions to test (toy.tex, "Introducing Symmetry"):
- Q = Uᵀ U is block-diagonal in the sector (irrep) basis. Neurons mix loadings within a sector, not
  across sectors.
- Q⋆ ∝ Σ_α q_α P_α with q_α = 1/√(λ_α + a_α²): the sector weights follow the spectrum.
- Within a degenerate sector the solution is not unique (any rotation), so different seeds break the
  symmetry differently.

## Work items (proposed)

### T1. Negativity penalty
- infrastructure; simple.
- Adds `train.neg_lambda ≥ 0` (default 0). The loss gains neg_lambda/(2β) · Σ min(φ(h), 0)² over
  samples, neurons and hidden layers, with the same β scaling as the rate penalty.
- Adds a history key.
- The field enters the hash only when it is > 0, so no existing hash moves.
- With relu the penalty is identically 0.
- Acceptance:
  - the term matches a hand computation;
  - its gradient is right;
  - it is zero for relu;
  - no hash moves;
  - SGLD and Adam both apply it.

### T2. Optional biases
- infrastructure; complex (touches the model, init, the loss/prior, ensembles, samples).
- Adds `net.bias: bool = False`, hashed only when true. Adds a hidden bias b per hidden layer and an
  output bias c to MLP and EnsembleMLP. Init, the prior on biases, SGLD noise, samples and analysis
  readers handle them.
- The mean-field theory and spatial priors refuse `bias = true`, clearly.
- Acceptance:
  - bias = false is bit-for-bit unchanged (pins, fixtures);
  - with bias = true, a linear net with Adam fits y = M z + const;
  - the bias prior follows the PI's choice;
  - mean-field and spatial configs with bias = true are refused.

### T3. The 'toy' task
- infrastructure; simple.
- `data.task = "toy"`. Latents z ~ the chosen law with Σ = S Λ Sᵀ, built from sectors (d_α, λ_α).
- x = z (W_X = I, D_in = K = Σ d_α); y = M z, with M (D_out × K) orthonormal columns, seeded.
- S is the identity (sectors are coordinate blocks) or a seeded random rotation, per the PI.
- Factors are the latents; MIR groups are the sectors.
- Acceptance:
  - the sample covariance matches Σ (within MC error), with the stated degeneracy;
  - the support and law are as chosen;
  - D_in = K;
  - y = M z exactly;
  - the existing tasks and hashes are unchanged.

### T4. Toy analysis: the predicted quantities
- data-science; complex.
- From a trained net (U, b):
  - Q in the sector basis, and its off-block mass ‖Q_off‖/‖Q‖ (should be about 0);
  - each neuron's cross-sector mixing, Σ_{α≠β} ‖ũ_{α,i}‖‖ũ_{β,i}‖ normalised;
  - the per-sector weights against q_α = 1/√(λ_α + a_α²), using the empirical support a_α;
  - the fraction of non-negative rates;
  - across seeds, the within-sector rotation (symmetry breaking).
- Synthetic ground truth first: a hand-built disentangled U and a mixed U with known values.
- Acceptance: the hand-built cases recover their known values.

### T5. Preset 'toy' (+ 'toy_tiny') and a local pipeline run
- data-science; complex.
- Axes:
  - latent spectra, e.g. isotropic (one sector), two sectors of different λ, sectors of different d;
  - linked activation settings {id + neg, relu, tanh + neg}.
- Also: seeds; L = 1; bias = true; optimiser and β per the PI.
- toy_tiny runs locally; SLURM commands for the full preset are written for the PI, never submitted.
- A short results note on toy_tiny with T4's measures. The full-run note follows the PI's run.

Order: T1 and T3 in parallel, then T2, then T4, then T5. T2 can start with T1 if confirmed.

## PI decisions (2026-12-04)
1. Biases: an opt-in `net.bias` with a hidden bias b and an output bias c (T2), hashed only when on.
   The mean-field theory and spatial priors refuse it.
2. Bias prior: none. b is penalised through the rate term E‖h‖², as in toy.tex; c is free, so under
   SGLD it has a flat, improper prior that the MSE confines. **Superseded on 2026-12-05**, see below.
3. Latent law: uniform in a ball per sector (radius a_α, dimension d_α), the exact bounded support of
   toy.tex. Per coordinate the variance is λ_α = a_α²/(d_α + 2).
4. Sector basis: always a seeded random rotation S (Σ = S Λ Sᵀ), so the net must find the irrep
   basis rather than the coordinate axes.
The plan is confirmed with these decisions. T1, T2 and T3 start in parallel. T5's axes (spectra values,
optimiser, β) are proposed to the PI when T5 starts.

## PI decisions (2026-12-05), before T5 (item T2b, `toy-bias-prior.md`)
These supersede decision 2 above and resolve MED-1 and MED-2 of `toy-net-bias.md`.
1. The output bias enters as c / sqrt(N): Z += c / sqrt(N), N the width of the last hidden layer.
   Unscaled, c's data curvature was about N / D_out, N times a weight's under SGLD.
2. A Gaussian prior with O(1) variance on every bias (each hidden b_l and the output c):
   `train.bias_var = 1.0`, the loss term 1 / (2 β bias_var) ‖b‖², with β as for weight_lambda, so
   the SGLD law carries exp(−‖b‖² / (2 bias_var)) at every β; under Adam it is the ridge.
3. SGLD stays allowed for relu and tanh with biases: with the prior the law in b is proper, so the
   refusal of SGLD + bias + rate_lambda = 0 is removed.

T6 online learning (PI 2026-12-05): T5 uses online learning, batch 256, independent member streams; the fresh-sample control is dropped.
(docs/issues/online-learning.md.)

T5b (PI 2026-12-06: neg_lambda 1e5 with beta 1e5, rate_lambda 1e3, weight_lambda 1, h 0.2): the final preset (4e6 steps,
from a 1e6-step confirmation run), the SLURM commands and the results-note plan. (docs/issues/toy-preset-final.md.)
