---
type: data-science
complexity: complex
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# W2: a spectral LinearProblem (first slice of the spatial linear mean-field solve)

Program: `docs/issues/spatial-linear-meanfield-program.md` (W2). Branch `spatial-mf-solver`, from
2228bb8. PI decisions applied: any symmetric PSD K_l; general K_in and K_out; all L with the readout
term γ = D_out/N kept.

## Acceptance criteria
1. Without spectra the solve is bit-for-bit unchanged: the fixtures and pins, test_linear_meanfield.py,
   test_linear_anderson.py, test_ansatz_meanfield.py and check_linear_meanfield_iteration.py pass.
2. λ ≡ 1 with a scalar K_out matches the isotropic solve to 1e-12 at L = 1, 2, 3 with γ > 0.
3. L = 1, γ = 0 on a ring (N = 16, P = 8) matches `linear_theory.ansatz_free_kernel` to 1e-10.
4. The scalar per-(data-mode, spatial-mode) oracle is matched to 1e-12 at L = 1, 2, 3 with γ > 0.
5. A dense NP × NP oracle on a random non-circulant embedding with a general K_out is matched to 1e-10.
6. The spatial action is stationary (autograd) at the solution.
7. Anderson and "none" agree; reference_saddle and the learned floor work.
8. No hash moves (tests/test_exp_hashes.py).
9. ruff check and ruff format are clean.

## Interface (fct/linear_meanfield.py; pure computation, no config or I/O)
- `Spectrum.of(eigenvalues)`: all N eigenvalues of K_l → the distinct positive λ_k (ascending) and
  weights m_k/N. Exactly equal values are grouped; zeros are dropped but still count in N. Values
  with |λ| ≤ SPECTRUM_RTOL (1e-12) × max are round-off of a zero, on either side, and are dropped;
  a value below -SPECTRUM_RTOL × max raises ValueError, as do non-finite values or no positive one.
  `Spectrum(values, weights)` built directly is validated too (`__post_init__`).
- `OutputKernel.of(K_out)`: eigh of K_out (μ_o, U_out). ValueError unless it is symmetric and PSD.
  Built directly, it checks shapes, μ ≥ 0 finite and orthonormal eigenvectors.
- `SpatialKernels(hidden=(Spectrum per layer, first to last), output=OutputKernel)`.
- `LinearProblem(..., spatial=None)`: an optional last field, so all existing callers are unchanged.
  `__post_init__` checks for one spectrum per layer, D_out = Y.shape[1], and that every spectrum
  and the output kernel are on Phi0's device and dtype.
- `input_kernel(X, K_in=None)` = X K_in Xᵀ / D_in. This is how K_in enters: `Phi0` is C_0. Nothing
  else in the problem sees K_in. It refuses a K_in that is not symmetric or not PSD.
- `solve_linear` keeps its signature and its return (`Point`). With spatial kernels, `Point.Phi`
  is the K-weighted C_l, the order parameter, and `Point.Phi_hat_new` is the full Ĉ_l, null blocks
  included.
- `spatial_solution(prob, point) -> SpatialSolution(C, Phi, V_r, modes)`:
  - C is the K-weighted kernel, and it reproduces `point.Phi` to round-off (1e-13 asserted).
  - Phi is the plain kernel (1/N)⟨φᵀφ⟩, (L, P, P).
  - `modes[l] = ModeMoments(values, weights, blocks)` holds the per-mode second moments
    ⟨h̃_k h̃_kᵀ⟩ on the range block, (k, r, r). Mode k in P × P is V_r blocks[k] V_rᵀ.
  - A problem without spatial kernels gives one mode with λ = 1, and C = Phi.
- New public pieces: `layer_kernel` (the per-layer dispatch), `spatial_kernel` (the iteration's
  (a_K)), `mode_moments`, `spatial_layer` (C, Φ and the moments, for `spatial_solution` only),
  `spatial_last_tilt`, `spatial_inner_tilt` and `readout_determinant`, which gives `Sweep.s_det`
  and is `determinant_term` when there are no spectra.

How bit-for-bit is kept: the isotropic branch runs the same float operations in the same order. In
`kernels` and `saddle_residual`, `layer_kernel` computes T = Φ̂ + λ_r I and calls `site_kernel`, as
before. `tilts` and `lift_tilts` branch to the spatial code only when `spatial` is set, and
`reduce` carries `spatial` through.

Cost per sweep and layer:
- (a_K): one eigh (S = Σ^½), then one Cholesky batched over the distinct λ_k on r × r and its
  inverse. λ S T_k S is formed as λ² SĈS + λλ_r S², so the n × n products are computed once, not
  once per mode, and C = S (Σ_k w_k λ_k² M_k⁻¹) S is sandwiched once (`spatial_kernel`). The plain
  Φ and the per-mode moments are not on the iteration's path; `spatial_solution` computes them once.
- (b_K): one batched linear solve.
- (c_K): one eigh of C_L. After it every A_o is diagonal: no per-output solve, and the cost is
  n² D_out.
- The lift folds the per-mode sums of (b_K) into r × r matrices (below), so it never forms a
  (k, r, P - r) batch.
- Measured (tmp/timing.py, not committed): ring N = 1024 (195 distinct λ after exact grouping),
  P = 256, r = 64, L = 3. 13 data sweeps take 3.8 s, against 0.18 s for the isotropic solve.
- Worst case, 1024 distinct λ, P = 256, r = 256, L = 3, 4 data sweeps (tmp/time_hot_path.py, not
  committed), before (f8a049c) and after the single sandwich in `spatial_kernel`:
  - GPU (RTX 4500): 20.6 s → 16.9 s; peak memory 3.28 GB both times.
  - CPU (loaded host): 110 s → 118 s, within the host's noise.
  - The two agree on C to 1.6e-15.
- Scaling: time and memory are linear in k (the distinct λ) and go as r² (memory) and r³ (time)
  per mode. The peak is several k × r × r float64 batches, about 0.54 GB each at k = 1024 and
  r = 256: M_k and its Cholesky factor in (a_K), and T_k, T_kΣ_k, the LU and its solution in (b_K).
  N = 4096 with all λ distinct would need about 13 GB. Chunking over k (a sum over chunks, exact)
  is the fix if that size is needed; it is left for later.

## The equations: verified, with no correction to the sketch's (a_K), (b_K), (c_K)
The action I derived from the factorised prior, with the layer's N × P Gaussian (prior K_l ⊗ Σ_l,
tilt K_l ⊗ Ĉ_l + λ_r I) split over the eigenmodes of K_l:

    S = -½ Σ_l Tr C_l Ĉ_l + c Σ_o ỹ_oᵀ A_o ỹ_o + (γ/2D_out) Σ_o ln det(αI + μ_o C_L)
        + (1/2N) Σ_l Σ_q ln det(I + T_{l,q} Σ_{l,q}),

with Σ_1 = s0 C_0, Σ_l = s C_{l-1} (the K-weighted kernel, because the prior of layer l's weights is
K_l ⊗ K_{l-1}), ỹ = Y U_out, and γ/D_out = 1/N. Its stationarity conditions are the sketch's
(a_K), (b_K), (c_K) as written. Five things the sketch leaves implicit, all now in the module
docstring:
- In (c_K), y_o is the target rotated into K_out's eigenbasis, the column o of Y U_out, not the
  raw column of Y.
- The determinant term generalises to (γ/2D_out) Σ_o ln det(I + μ_o C_L/α) (`s_det`).
- Per-mode normalisability is I + λ_q S T_{l,q} S ≻ 0 (S = Σ_l^½, the sketch's S_q = √λ_q S). A
  mode with λ_q = 0 is always normalisable.
- The null blocks of the lift. (c_K) gives rn = -2c Σ_o μ_o a_{r,o} a_{n,o}ᵀ and
  nn = -2c Σ_o μ_o a_{n,o}a_{n,o}ᵀ + (γ/D_out)(Σ_o μ_o/α) I. (b_K) gives
  rn = s (Σ_k w_k λ_k² B_k) G_rn and
  nn = s[(Σ w λ²) G_nn + λ_r (Σ w λ) I] - s² G_nr C_r (Σ_k w_k λ_k⁴ B_k) G_rn, with
  B_k = (I + T_{k,rr}Σ_{k,r})⁻¹.
- The plain kernel Φ_l = Σ_k w_k ⟨h̃_k h̃_kᵀ⟩ and C_l = Σ_k w_k λ_k ⟨h̃_k h̃_kᵀ⟩ with
  ⟨h̃_k h̃_kᵀ⟩ = λ_k S(I + λ_k S T_k S)⁻¹S.

Each of these is checked against oracles that do not reduce to modes (below), and mutation-tested.

## Tests (tests/test_linear_spatial.py, 41 tests after the review round; the first 30 written first and seen failing)
Measured errors are shown against the tolerance each test asserts.
- λ ≡ 1, K_out = I in a rotated output basis, D_in < P (null blocks), γ = 0.3, L = 1, 2, 3:
  - kernels 2e-16 to 3e-15, and full tilts 2e-16 to 2e-15, against 1e-12.
  - K_out = kI matches the isotropic solve at α/k, c/k to 1e-12.
- Ring (`ring_config`, N = 16, P = 8, a skewed teacher so XXᵀ and YYᵀ do not commute, r = 0.3):
  C + δI = `ansatz_free_kernel` to 1e-10. The dictionary: A = (k0/m)XXᵀ = s0 Φ0 with s0 = 1 and
  K_in = k0 I; λ_r = r; K_out = k1 I with c = ½; α = δ k1; C~ = C + δI.
- Scalar oracle: 2L scipy-root equations per data mode, by continuation from the prior. Setup:
  - Φ0 = U diag(x)Uᵀ with one x = 0, and outputs that each target one data mode after rotation by
    U_out.
  - μ is distinct, the spectra have a repeated eigenvalue, and γ = 0.4.
  - C and Ĉ (the null mode included) match to 1e-12 at L = 1, 2, 3.
- Dense oracle (N = 5, P = 4, D_in = 3 < P, a different random non-circulant K_l per layer, random
  K_in and K_out, γ = 0.4, L = 1, 2):
  - The covariance of each layer's NP Gaussian gives its kernels by contraction. The tilts are
    autograd derivatives of the dense log-determinants, including the readout's
    ln det(K_out ⊗ C_L + αI). It is iterated to its own fixed point (damped Picard from 0).
  - C 1.4e-14 / 2.7e-14, Φ 4e-15 / 1.1e-14 and Ĉ (null blocks included) 7e-15 / 2.2e-14, all
    against 1e-10. The per-mode moments match too.
  - K_1 is singular (two zero eigenvalues): its spectrum holds the N - 2 nonzero modes and their
    moments match the dense ones. `spatial_solution`'s C equals `point.Phi` to 1e-13.
- Autograd stationarity of the action above (one slogdet per spatial mode) at L = 1, 2, 3 and at
  L = 2 with D_in < P: both gradients below 1e-10 relative.
- Normalisability: a tilt that every mode with λ ≤ 1 can carry but the λ = 4 mode cannot raises
  `NotNormalisable(layer 0, margin -0.5)`.
- Iteration (L = 3, general K_out, γ = 0.5):
  - Anderson and "none" agree to 1e-9 at tol 1e-12.
  - `reference_saddle` equals a direct Y = 0 solve, and the learned part equals
    ||C - C_prior|| / ||C|| to 1e-12 and is resolved.
  - `solver_error` is below 1e-9, and Y = 0 warns PriorToWorkingPrecisionWarning.
  - `s_det` matches its formula.
- Interface: the grouping and weights, zero and round-off eigenvalues (both signs, and a smooth
  PSD kernel whose eigh round-off is all dropped), refusals (negative, all-zero, NaN, asymmetric or
  indefinite K_out or K_in, wrong number of spectra, wrong D_out, spectra of another dtype,
  directly built Spectrum and OutputKernel that are invalid), and `input_kernel`.
- CUDA (skipped without a device; it ran here): `spatial_solution` of an isotropic problem stays
  on the GPU, and CPU spectra on a CUDA problem are refused at the boundary.
- Wide spectra: the pin described under Open.
- Mutation check (tmp/mutate.py, not committed; rerun after the review round, with the λ² weight
  now mutated in `spatial_kernel` and the λ weight in `spatial_solution`'s C). Each of 9
  single-factor mutations was caught by 2 to 14 oracle tests:
  - γ without 1/D_out in (c_K), and in the null block;
  - the λ weight in (b_K);
  - the λ on Ĉ in T_k;
  - the λ² weight in C;
  - the λ_r weight and B2 → B4 in the lift;
  - the plain-kernel weight.

## What was run
- `pytest tests/test_linear_spatial.py`: 30 passed.
- `pytest test_linear_meanfield.py test_linear_anderson.py test_ansatz_meanfield.py
  test_exp_hashes.py test_linear_meanfield_note_checks.py test_meanfield_readout_determinant.py
  test_meanfield_readout_gain.py`: 305 passed. This covers both pinned fixtures,
  linear_picard_history.pt and meanfield_exact_linear_readout_n.pt.
- `latex/notes/scripts/check_linear_meanfield_iteration.py`: 64/64 checks agree.
- `ruff check`, `ruff format`: clean.
- Full suite, serial (tmp/full.log, on 7287326): `3755 passed, 16 warnings in 1138.65s (0:18:58)`. The
  later device fix in `_isotropic_kernels` was rerun with tests/test_linear_spatial.py: 30 passed.

## Review round 1 (reviewed f8a049c: no correctness bug; merge after small fixes)
Done on the same branch, after merging main (fabaf9b, which includes the merged note section;
there was no conflict).
1. Wide spectra: pinned and recorded under Open; the step control was not redesigned.
2. Cost: C is sandwiched once on the iteration's path, and the plain Φ and the per-mode moments
   are computed only in `spatial_solution`. The gain is about 18% on GPU at k = 1024 and r = 256,
   and peak memory is unchanged; the scaling is recorded under "Cost". Chunking is left for later.
3. Round-off: |λ| ≤ SPECTRUM_RTOL λ_max is zero on both sides of zero, the comment is fixed, and
   both are tested.
4. The Point and Sweep docstrings now say that with spatial kernels Phi is the K-weighted C, and
   that `s_det` comes from `readout_determinant`.
5. Boundary validation:
   - device and dtype of the spectra against Phi0;
   - `Spectrum` and `OutputKernel` validate in `__post_init__`;
   - `input_kernel` refuses a K_in that is not symmetric or not PSD.
   All are tested.
6. Tests: a CUDA regression test (it ran on this host's GPU), and a singular K_1 in the dense
   oracle.
7. Docs: a docs/design.md section for the interface and C vs Φ. The `# fmt: skip` wrap is
   replaced by `_check_symmetric`.

Run on 92bf40d:
- tests/test_linear_spatial.py, test_linear_meanfield.py, test_linear_anderson.py,
  test_ansatz_meanfield.py, test_exp_hashes.py and test_linear_meanfield_note_checks.py: 258
  passed.
- The check script: 119/119 checks agree.
- ruff: clean.
- The mutation check (9 mutations): all caught.
- Full suite, serial (tmp/full2.log): `3766 passed, 16 warnings in 959.78s (0:15:59)`.

## Open (for the reviewer and the later items)
- **Wide spectra defeat the default damping (for W4/W7; MED).** Penalty-floored spectra span about
  six decades.
  - With λ log-spaced over [1e-6, 1] at L = 1, the default η = 1 raises LinearIterationError ("not
    normalisable in 50 of the last 99 sweeps") under both Anderson and "none". Yet the scalar
    oracle has a normalisable saddle point: its smallest 1 + λσ(λĉ + λ_r) is about 0.16.
  - η = 0.05 converges with either acceleration, and η = 0.3 with Anderson. The reviewer found the
    same at L = 2, 3 with λ in [1e-8, 3].
  - Likely cause: stiffness, λ_max²/⟨λ²⟩ ≫ 1. The top modes see tilts far beyond what the average
    implies, and accepted sweeps with an infinite residual stop η from halving (`_acceptable`
    takes them while the window holds one).
  - Pinned, not fixed: `test_a_six_decade_spectrum_defeats_the_default_damping_loudly_and_a_small_one_converges`
    asserts that the default raises and that η = 0.05 matches the oracle to 1e-10. The step
    control was deliberately not redesigned here. W4 must pick linear_eta for spatial runs, or W7
    must change the step control, before penalty spectra are solved; when it changes, the pin
    should flip.
- **Cost at large k (LOW-MED):** linear in the number of distinct λ; see "Cost" above. Chunking
  over k is left for later.
- Exactly equal eigenvalues are grouped, but values equal only to round-off (eigh of a circulant)
  stay separate. The result is exact; the batch is just larger. W3 should take the ring spectrum
  from `linear_theory.ring_spectrum` (the FFT of the first row), whose λ_q = λ_{N-q} are exactly
  equal: N = 16, 64 and 1024 give N/2 + 1 distinct values (checked with tmp/ring_unique.py, not
  committed). An eigh of the kernel would not give this.
- With spatial kernels the residual, the error estimate and the learned part are measured on the
  K-weighted C, the iterated order parameter, not on the plain Φ. For W4: should the history also
  report the learned part of Φ?
- `fct/meanfield.py` is untouched. Its `determinant_term` call in the sampled path (:1482) is
  isotropic, and wiring `spatial` into `config_linear_problem` / `run_meanfield` is W4.
- No closed form of the Y = 0 reference at λ_r = 0 is coded here (W1's note has it). The iterated
  `reference_saddle` is what the solve uses, and it is tested.

## Merge (PM, 2026-11-23)
Review: adversarial, by a fresh reviewer, verdict merge. No correctness defect. The isotropic path
was checked bit-identical against the base module. Mutation tests are caught by independent
oracles. The error-estimate/true-error ratio on spatial problems is 0.89–2.65 under Anderson and
3–74 under "none", so the learned flag stays conservative. Round 1 fixed the docstrings (Point.Phi
is C), validation, round-off zeroing and tests, and added the design.md entry; the wide-spectrum
η = 1 failure is pinned by a test. Full suite on 92bf40d (main fabaf9b merged in): 3766 passed.
Open, for W4/W7: the default step control on wide (penalty) spectra, and memory at large
numbers of distinct λ (chunking).
