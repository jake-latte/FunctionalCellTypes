---
type: data-science
complexity: complex
status: in progress
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Mean-field solve for the spatially embedded linear network (finite data)

PI request (2026-11-23): "implement the mean field solver for the spatially embedded linear network.
Add a section to the latex note about the linear solver iteration, and begin implementing this section of
the solver. (this is all for the finite-data regime)". Here "finite" means P and D are fixed while N
grows, as in `linear_variants_finite`.

This file is the program. W1 and W2 are this request; W3 to W7 are the later slices, listed so the
scope is visible. Each W becomes its own work item when it starts.

## Theory (plan; W1 verifies it)

The prior factorises as K^(l) = K^post ⊗ K^pre (01_setup.tex:56). Consecutive layers share one
population, so hidden population l has a single symmetric PSD kernel K_l, with eigenvalues λ_q.

Rotate each hidden layer into the eigenbasis of K_l. The layer then splits into N independent
P-dimensional Gaussians, one per spatial mode q, with prior λ_q Σ_l and tilt T_{l,q} = λ_q Ĉ_l + λ_r I.
The order parameter stays one P × P kernel per layer, the K-weighted C_l = (1/N)⟨φᵀ K_l φ⟩
(02_renormalisation_group.tex:47).

- (a_K) C_l = (1/N) Σ_q λ_q Σ_{l,q} (I + T_{l,q} Σ_{l,q})⁻¹
- (b_K) Ĉ_l = (1/N) Σ_q s λ_q (I + T_{l+1,q} Σ_{l+1,q})⁻¹ T_{l+1,q}
- (c_K) Ĉ_L = Σ_o μ_o [ −2c A_o y_o y_oᵀ A_o + (γ/D_out) A_o ], with A_o = (αI + μ_o C_L)⁻¹, for a
  general output kernel K_out with eigenvalues μ_o
- Normalisable per mode: I + S_q T_q S_q ≻ 0 for every q with λ_q > 0.
- Checks:
  - λ ≡ 1 recovers the existing equations (a), (b), (c).
  - At L = 1, γ = 0 it is `eq:master` of linear_without_ansatz.tex, already coded as
    `linear_theory.ansatz_free_kernel`.
  - At λ_r = 0 the Y = 0 reference has a closed form.
- The reduction needs only a symmetric K_l. It does not need translation invariance, so random
  embeddings (`phase_transition`) are covered too.
- The range block, the Picard/Anderson iteration, the error estimate, the Y = 0 reference and the
  learned-part floor all carry over.
- What is new beyond the existing notes: L ≥ 2, the readout term γ, a general K_out, the code's
  constants, per-mode normalisability, the reduction and lift.

## Work items

### W1. Note section: the linear solver iteration for the spatially embedded network
- type: data-science; complexity: complex; status: done (merged 2026-11-23).
- A new section of latex/notes/linear_meanfield_iteration.tex, after `sec:modes`, containing:
  - the action with spectra;
  - a lemma reducing a layer to its eigenmodes (general symmetric K);
  - (a_K), (b_K), (c_K);
  - per-mode normalisability;
  - the range block;
  - the iteration (Anderson unchanged);
  - the closed-form Y = 0 reference;
  - the scalar per-(data-mode, spatial-mode) equations, used as an oracle;
  - the relation to eq:master, eq:linear-soln and `predicted_spectra`;
  - which prior spectrum the solve uses (the one the run actually samples).
- Acceptance:
  - Every displayed equation has a passing row in latex/notes/scripts/check_linear_meanfield_iteration.py, built from independent numpy references, so W1 does not wait for W2:
    - the mode reduction against a dense NP × NP Gaussian for a random non-circulant K (N = 6, P = 4);
    - autograd stationarity of the spatial action at L = 1, 2, 3;
    - λ ≡ 1 against `lin.solve_linear`;
    - L = 1, γ = 0 against `ansatz_free_kernel` on a ring;
    - the scalar oracle;
    - the Y = 0 closed form.
  - The note compiles, and tests/test_linear_meanfield_note_checks.py passes.

### W2. First solver slice: a spectral LinearProblem
- type: data-science; complexity: complex; status: done (merged 2026-11-23).
- In fct/linear_meanfield.py:
  - add optional per-layer hidden spectra and input/output kernels to `LinearProblem`;
  - implement (a_K), (b_K), (c_K), the residual, the range-block reduction and the lift.
- Pure computation: no config and no I/O.
- Returns: C_l, the plain Φ_l, and the per-mode range blocks.
- Cost: one eigh of Σ per layer, then a Cholesky batched over the distinct λ_q on r × r blocks.
- Acceptance:
  - With no spectra the solve is bit-for-bit unchanged (the existing fixtures and pins), and the existing tests and check script stay green.
  - λ ≡ 1 matches the isotropic solve to 1e-12.
  - `ansatz_free_kernel` (ring, N = 16, P = 8, L = 1, γ = 0) matched to 1e-10.
  - The scalar oracle matched to 1e-12 at L = 1, 2, 3 with γ > 0.
  - A dense NP × NP oracle on a random embedding matched to 1e-10.
  - W1's rows extended to check the code.
  - No hash moves.

### W1b. Check the note's spatial section against the solver code
- type: infrastructure; complexity: simple; status: done (merged 2026-11-23).
- Rows of the note's check script compare fct.linear_meanfield's spatial solve with the numpy reference
  (stationarity problem, scalar oracle, ring eq:master). See docs/issues/spatial-mf-note-code.md.

### Later (each becomes its own item; listed for scope)
- **W3** (infrastructure, simple): `spatial_meanfield_inputs(cfg)`, the spectra from `build_spaces`. It uses the floored-or-exact spectrum rule shared with `linear_theory` (linear_theory.py:36-45).
- **W4** (infrastructure): wire into `config_linear_problem` and `run_meanfield`:
  - lift `SpatialPriorUnsupportedError` (meanfield.py:2287) for exact linear;
  - save C, Φ and the spectra;
  - update docs/tests (exp.py:286, design.md:1005,1410, cli.py:77,219, tests/test_meanfield.py:891, tests/test_cli.py:310,328);
  - optionally add a spatial solve version to the hash.
- **W5** (infrastructure; in review, docs/issues/spatial-mf-ensembles.md: the solve stage solves an ensemble setting's theory once, keyed by `theory_hash`): ensembles. The exp solve stage refused net.B > 1, which caught `linear_ring*` and `phase_transition` first; per the PI's decision (2026-11-24) the gate is lifted and an ensemble setting is solved once for the theory alone.
- **W6** (data-science): on `linear_ring`, check that the solve at γ → 0 reproduces `predicted_spectra`. Report the size of the γ term, which explains the 0.53–0.94 exact/predicted ratio in linear-ring-presets.md, and compare with the SGLD ensembles. W6a (the solve against `predicted_spectra`) is done: docs/issues/spatial-mf-ring-theory.md. W6b (against the SGLD ensembles) is in review: docs/issues/spatial-mf-ring-ensembles.md; it awaits the PI's SLURM runs of linear_ring and linear_ring_equivalence.
- **W7** (data-science): `phase_transition`, with random embeddings and non-scalar K_in/K_out: theory against samples.

## Decisions for the PI
1. Should the solver handle any symmetric K (the PM's recommendation; it costs the same and covers phase_transition), or only translation-invariant kernels?
2. Should the input and output kernels be scalar only (enough for linear_ring) or general (needed for phase_transition and spatial_exp; only (c) changes)?
3. The scope of the first slice: the PM recommends all L and keeping the readout term γ.
4. Under the "penalty" prior, which spectrum should the solve use: the floored prior the run actually samples (the PM's recommendation, matching `linear_theory`), or K itself?
5. (Later, W4/W5) What should be saved: C, Φ and/or the per-mode blocks? And should ensembles be handled in the exp solve stage or in the view? (Decided: see "PI decisions for W4" and the 2026-11-24 direction in spatial-mf-wiring.md.)

## PI decisions (2026-11-23)
1. Any symmetric K, not only the ring.
2. General input and output kernels K_in and K_out.
3. First slice: all L, keeping the readout term γ.
4. Under "penalty", use the floored spectrum the run samples (the `linear_theory` rule).
5. (W4/W5: saving and ensembles) open on 2026-11-23; decided later: save the plain Φ, C and the spectra (W4 decisions below), and solve an ensemble's theory once in the exp solve stage (PI direction 2026-11-24, W5).

The plan is confirmed. W1 and W2 run in parallel, both branched from this commit. W2 checks the code
against its own oracles; W1's check rows are pointed at the code after both merge.

## PI direction (2026-11-23, later)
Do not optimise the solver for depth: get it working with one or two hidden layers first. W4 is
scoped to L ≤ 2, but it must still converge at L = 1 on wide (penalty) spectra, because W2 pinned an
η = 1 failure there. A step control for deeper networks (W4a) comes last.

## PI decisions for W4 (2026-11-23)
- Save the plain Φ as the main kernel (comparable with the net's measured kernel), plus C and the
  per-layer spectra. Per-mode blocks are not saved.
- Step size: automatic back-off. On a non-normalisable / rising-residual failure, retry with η halved
  down to 1/16; log it and record the η used (deterministic, so no hash field).
- The learned-part flag stays on C only.
- W3 merged 2026-11-23.
