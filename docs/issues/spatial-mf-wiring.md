---
type: infrastructure
complexity: complex
status: in review
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# W4: run the spatial exact linear mean-field solve from a config (1–2 hidden layers)

Program: `docs/issues/spatial-linear-meanfield-program.md` (W4). Branch `spatial-mf-wiring`, from
d23e474 (FCT main). PI decisions applied (2026-11-23): save the plain Φ as the main kernel plus C
and the spectra, and no per-mode blocks; automatic damping back-off to η/16; the learned-part
flag stays on C; a spatial solve version in the hash. Scope L = 1, 2. The exp B > 1 gate stays
(W5).

## Acceptance criteria (tests/test_meanfield_spatial.py, written first and seen failing)
1. A tiny ring config (`linear_ring_tiny`, penalty and whitened, phi = id, B = 1, L = 1) solves
   through `run_meanfield`. The saved plain Φ, and C, equal `spatial_solution` of a direct
   `LinearProblem` built from `spatial_meanfield_inputs` and `network_constants` (1e-9 relative
   at linear_tol 1e-12), and Φ differs from C by more than 1e-3, so the test can tell them apart.
   A second run is a cache hit ("loaded finished solve"), and `load_meanfield` returns the same Φ.
2. At γ = 0, `config_linear_problem` of the ring gives C + δI = `ansatz_free_kernel` to 1e-8. The
   oracle gives C (the K-weighted kernel), not the plain Φ, so C is what is compared.
3. L = 2 (ring) matches the direct spatial solve to 1e-9.
4. A random-embedding config (`phase_transition`-like: d = 2, lambda_max, non-scalar K_in and
   K_out, B = 1) solves at L = 1 (the preset's β) and at L = 2 (β = 100; see Open).
5. `fct exp run --stage solve` on `spatial_tiny` (B = 1) with phi = id: train, then solve with the
   comparison against the net. The status is "done", `load_meanfield` reads it, and a second run says
   "already done".
6. Back-off:
   - `run_meanfield` on the pinned six-decade spectrum (λ log-spaced over [1e-6, 1], L = 1) at
     N = 8 (γ = 3/8) under accel "none" fails at η = 1, 1/2 and 1/4. It logs three "halving
     linear_eta" lines, converges at 1/8, saves and reloads η = 1/8, and matches the scalar
     oracle to 1e-10.
   - The pin itself (γ = 0.4, which no integer N gives, so it goes through `solve`) fails at
     η = 1 under both accelerations and is solved by the back-off to the oracle within 1e-10.
   - When every damping fails, there are four halvings, then UnconvergedSolveError carrying the
     last error and the dampings tried. The reference's failures are logged four times and
     warned about once, and no final.pt is written.
7. n_points = 10 < P = 32 solves on the first 10 points and matches the direct solve on them.
8. Refusals:
   - a tanh spatial config raises NonlinearMeanFieldDeferred, and a sampled-linear one
     SampledLinearSingleSiteDisabled, both before writing anything;
   - with `require_exact_linear` switched off, a spatial config of the sampled solver raises
     SpatialPriorUnsupportedError;
   - the ansatz solve refuses spatial problems.
9. `readout_predictor` equals the dense GP mean (K_out ⊗ C)(K_out ⊗ C + αI)⁻¹ vec Y to 1e-12, and
   without spatial kernels it equals the ansatz module's isotropic predictor.
10. Hashes. Bumping SPATIAL_MEANFIELD_VERSION moves a spatial config's solve hash, not its
    train hash, and not a non-spatial config's solve hash. tests/test_exp_hashes.py passes with
    only the seven spatial presets' solve pins rewritten.
11. The isotropic path is unchanged bit for bit: the pinned fixtures
    (`meanfield_exact_linear_readout_n.pt`, `linear_picard_history.pt`) and every existing test
    pass. The full suite passes, and ruff is clean.

## What is saved, and where
- `final.pt` "Phi" (and `SolveResult.Phi`, `load_meanfield`'s Φ) is the plain kernel
  Φ_l = (1/N)⟨φᵀφ⟩. This is where an isotropic solve saves its Φ, and it is what `net_kernels`
  estimates.
- "Phi_hat" is the full tilt Ĉ conjugate to C (null blocks included), as `Point.Phi_hat_new`.
- "spatial" (`SpatialRecord.to_payload`; read with `load_spatial_meanfield`) holds:
  - C (L, P, P);
  - per hidden layer, the distinct eigenvalues and their weights (multiplicity / N);
  - the eigenvalues μ_o of K_out;
  - `eta`, the damping the data solve converged at;
  - `reference_eta` for the Y = 0 solve (None if it failed at every damping);
  - `learned_part_of = "C"`;
  - `version = SPATIAL_MEANFIELD_VERSION`.
  The per-mode blocks are not saved.
- The η used is not in the matched record (`_provenance`) or in the hash. The back-off is
  deterministic, so the config fixes it.

## C or Φ: what each reader gets (PI decision 1)
| Reader | Gets | Why |
|---|---|---|
| `SolveResult.Phi`, final.pt "Phi", `load_meanfield` | plain Φ | comparable with the net's kernel |
| CLI `plot --which kernels` (`fig_kernels(Phi, net_kernels)`) | plain Φ | it is drawn beside the net's kernel |
| history `align_net`, `dist_net` | plain Φ against `net_kernels` | the same reason; computed per sweep with `spatial_solution` only when a net (or `on_outer`) is given |
| `on_outer` snapshot (live plots, `exemplar`) | plain Φ and Ĉ | the snapshot carries the same kernel as the result |
| history `exact_resid`, `exact_step`, `exact_error_estimate`, `exact_learned`, `exact_learned_resolved` | C | C is the iterated order parameter. The learned-part flag stays on C (decision 3) and is recorded as `learned_part_of` |
| history `s_det` | C | (γ/2D_out) Σ_o ln det(I + μ_o C_L/α), the readout determinant (`readout_determinant`) |
| history `train_mse_theory` | C | the readout's covariance is K_out ⊗ C_L, so the predictor is `readout_predictor(prob, C_L)` (new) and not Φ_L A Y |
| history `train_mse_net` | the net | unchanged |
| `config_linear_problem` → `solve_linear` | C as `Point.Phi` | the spectral problem; `spatial_solution` gives Φ |
| `fct.ansatz_meanfield` (`compare_bases`, `solve_ansatz`, `predictor`), and so `linear_variants_view.solve_meanfield` | refused (ValueError) | their action is isotropic and would silently ignore the kernels; the linear_variants presets are not spatial |
| `exp._solve_state` / `_done_without_net` | hash, record and `net_Phi` only | not affected |
| `notebooks/exemplar_reference.py` (`payload["Phi"]`), `exemplar.kernel_comparison` | plain Φ | comparison with the net; these configs are not spatial today |
| `linear_theory`, `ring_view`, `linear_variants_view`'s own theory | not readers of the saved solve | |

## Hashes (PI decision 4)
- `fct.config.SPATIAL_MEANFIELD_VERSION = 1` enters `section_hash` with "meanfield" only when
  `spatial` is set.
- The solve pins of linear_ring, linear_ring_equivalence, linear_ring_tiny, phase_transition,
  spatial_exp, spatial_n_scan and spatial_tiny moved (every setting of each). They were
  rewritten with `scripts/regenerate_meanfield_fixtures.preset_pins_with_new_solve_hashes`,
  which refuses if anything other than a solve list moves. A check also confirmed that the moved
  presets are exactly those with a spatial section.
- No non-spatial hash moved: the other 57 preset pins, meanfield_hashes.json and the train pins
  all pass.
- No spatial solve cache exists on disk: `_run_settings` refused before any file access, so
  nothing was ever written under a spatial solve hash.

## Interface changes
- `fct.meanfield`:
  - `solve(..., *, gamma, spatial=None)` and `linear_problem(..., *, gamma, spatial=None)` take a
    `SpatialMeanfieldInputs`.
  - `run_meanfield` and `config_linear_problem` build these inputs from the config
    (`_spatial_inputs`, on the CPU). `_make_problem` moves the kernels to the solve's device.
  - New: `SolveResult.spatial` (`SpatialRecord`), `load_spatial_meanfield`, `spatial_dampings`
    and `SPATIAL_ETA_HALVINGS` (4).
  - A final.pt solved with spatial kernels and read without them, or the reverse, raises
    StaleCacheError.
  - `SpatialPriorUnsupportedError` is now raised only for a spatial config on a non-exact
    solve. It is unreachable while `require_exact_linear` refuses those solves, and stays in
    the CLI's USER_FIXABLE_ERRORS.
- `fct.linear_meanfield.readout_predictor` (new).
- `fct.ansatz_meanfield.refuse_spatial` (new).
- `fct.data.check_dataset_sizes` moved from `fct.meanfield._check_dataset_sizes`, so that
  `fct.meanfield` can import `fct.spatial_meanfield` without an import cycle.
- Docs: design.md has a new subsection, "The spatial solve from a config", and updates to
  run_meanfield, solve, linear_problem, config_linear_problem, data.py and the exp spatial
  line; the exp.py docstring is updated.
- Tests updated:
  - tests/test_cli.py: a linear spatial cache now solves and plots; a tanh spatial cache is a
    one-line error; the mapping tests keep SpatialPriorUnsupportedError;
  - tests/test_exp_spatial.py: the spatial_tiny (tanh) solve is a one-line "deferred" error;
  - tests/test_meanfield.py: the refusal test is removed (covered by the new file);
  - tests/test_spatial_meanfield_inputs.py: a comment;
  - tests/test_exp_hashes.py: the docstring records the pin move.

## What ran
- `tests/test_meanfield_spatial.py`: 19 passed. Before the implementation the file failed at
  collection (ImportError: `load_spatial_meanfield`).
- The meanfield, linear, spatial, cli and exp test files together (test_meanfield_spatial,
  test_meanfield_pins, test_meanfield_readout_gain, test_meanfield_readout_determinant,
  test_linear_meanfield, test_meanfield, test_meanfield_callback, test_ansatz_meanfield,
  test_linear_spatial, test_spatial_meanfield_inputs, test_cli, test_exp_spatial,
  test_exp_solve, test_exp_hashes, test_linear_meanfield_note_checks): 537 passed, 1 skipped
  (CUDA).
- `ruff check fct tests`, `ruff format --check fct tests`: clean.
- Full suite, serial, on dc2b46c (tmp/full.log): `1 failed, 3795 passed, 3 skipped, 16 warnings in
  1028.76s`. The failure was mine. tests/test_cache_health_audit.py::
  test_the_missing_column_warning_of_a_load_points_at_the_callers_line failed because the shared
  `_checked_payload` helper added a frame between `load_meanfield` and `check_cache_health`.
  That shifted the UnauditedCacheWarning's stacklevel off the caller's line. The fix: each loader
  now runs `check_cache_health` itself. test_cache_health_audit, test_meanfield_spatial,
  test_meanfield and test_cli: 146 passed.
- Full suite, serial, rerun on 79a9161 after the fix (tmp/full2.log): `3796 passed, 3 skipped, 16 warnings in
  1173.99s (0:19:33)`.

## Open (for the reviewer, W4a, W5 and W6)
- **L = 2 at small α is not solved from the prior, spatial or not (W4a; MED).** On the
  phase_transition-like config at the preset's β = 1e4 (α = 0.013, γ = 2/3), L = 2 raises "not
  normalisable in 50 of the last 50 sweeps" at every η from 1 to 1e-3, under both accelerations,
  and so does the same problem without spatial kernels. At β = 1e3 (α = 0.13) both still fail;
  at β = 100 the spatial problem solves and the isotropic one does not; at β = 10 both solve
  (tmp/probe_l2b.py, not committed). This is the deep-network step control (W4a), not a
  wiring issue: the back-off does not cure it.
- The back-off only retries; it does not change `_iterate`'s step control. The pin in
  tests/test_linear_spatial.py (η = 1 fails on the six-decade spectrum) still holds for
  `solve_linear` alone, as it should.
- The six-decade failure at η = 1 depends sharply on γ. At γ = 0.4 (the pin) it fails under both
  accelerations. At γ = 3/N with N = 4, 5, 6, 7, 10 it does not fail, and at N = 8 only "none"
  fails (tmp/probe_wide.py). The `run_meanfield` back-off test therefore uses N = 8 under "none".
- Cost: with a net (or `on_outer`), every sweep also computes the plain Φ (`spatial_solution`,
  one pass over the modes). This adds about one evaluation per sweep and is not measured at
  large N. If it matters, compute it only on the logged sweeps and the last one.
- W5: the exp solve stage still refuses B > 1 (`linear_ring*` and `phase_transition` are
  ensembles), so none of those presets is solved by `exp run` yet.
- W6: the ring at γ = D_out/N against `predicted_spectra` and the size of the γ term; the
  saved C (`load_spatial_meanfield`) is the quantity to compare with the ring theory.
- The learned part is reported on C only (decision 3). The Φ learned part is not computed.
