---
type: infrastructure
complexity: complex
status: done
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
4. A random-embedding config (`phase_transition`-like but shrunk: N = 12, P = 16, d = 2,
   lambda_max, non-scalar K_in and K_out, B = 1) solves at L = 1 (the preset's β) and at L = 2
   (β = 100; see Open).
5. `fct exp run --stage solve` on `spatial_tiny` (B = 1) with phi = id: train, then solve with the
   comparison against the net. The status is "done", `load_meanfield` reads it, and a second run says
   "already done".
6. Back-off (retried kinds: the non-normalisable window and the damping floor; review round 2):
   - `run_meanfield` on the six-decade spectrum (λ log-spaced over [1e-6, 1], L = 1) at N = 8
     (γ = 3/8) under "none": η = 1, 1/2 and 1/4 fail with NOT_NORMALISABLE_WINDOW (asserted as
     the precondition, and each of the three halvings logs that kind); 1/8 converges, is saved and
     reloaded, and C and the saved plain Φ match the scalar oracle to 1e-10.
   - The pin itself (γ = 0.4, through `solve`) fails at η = 1 with the window under both
     accelerations and is solved by the back-off to the oracle within 1e-10.
   - `run_meanfield` on the six-decade spectrum at N = 7 (γ = 3/7) with linear_eta_min = 0.15,
     under both accelerations: η = 1 and 1/2 stop at the damping floor on a rising residual
     (RESIDUAL_ROSE, asserted as the precondition), 1/4 converges. The recorded η equals
     2^-(halvings logged); it is saved and reloaded; C and the saved plain Φ match the scalar
     oracle to 1e-10.
   - The sweep cap is not retried: no halving, "sweep cap; tried linear_eta 1" in the error,
     the reference not retried either and warned about once, no final.pt.
   - A prior that is not normalisable is not retried: with the iteration's start made to fail
     as a negative rate tilt makes it (a config cannot set one), the Y = 0 and data solves each
     start once, nothing is halved, and the error says "prior not normalisable; tried
     linear_eta 1".
7. n_points = 10 < P = 32 solves on the first 10 points and matches the direct solve on them.
8. Refusals:
   - a tanh spatial config raises NonlinearMeanFieldDeferred, and a sampled-linear one
     SampledLinearSingleSiteDisabled, both before writing anything;
   - with `require_exact_linear` switched off, a spatial config of the sampled solver raises
     SpatialPriorUnsupportedError;
   - the ansatz solve refuses spatial problems.
9. `readout_predictor` equals the dense GP mean (K_out ⊗ C)(K_out ⊗ C + αI)⁻¹ vec Y to 1e-12, and
   without spatial kernels it equals the ansatz module's isotropic predictor.
10. Hashes. Bumping SPATIAL_MEANFIELD_VERSION moves a spatial phi = id config's solve hash,
    not its train hash, not a non-spatial config's solve hash and not a spatial tanh config's.
    tests/test_exp_hashes.py passes with only the 34 exact-linear spatial settings' solve pins
    rewritten.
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
  `spatial` is set and the solve is exact linear (`is_exact_linear`; round 1: the sampled solver
  refuses the spatial prior, so the spatial solve's version is not its).
- Against main (d23e474) the solve pins of 34 settings moved: all of linear_ring (1),
  linear_ring_equivalence (1), linear_ring_tiny (4) and phase_transition (20), and the 8 phi = id
  settings of spatial_exp. Every other pin equals main's, including the tanh/relu settings of
  spatial_exp and all of spatial_n_scan and spatial_tiny (tanh): tmp/check_pins.py compared every
  setting with main's pins. The rewrite used
  `scripts/regenerate_meanfield_fixtures.preset_pins_with_new_solve_hashes`, which refuses if
  anything other than a solve list moves. (At a06e349 the version entered every spatial config,
  so those 16 nonlinear settings had moved too; round 1 moves them back to main's values.)
- No non-spatial hash moved: the other preset pins, meanfield_hashes.json and the train pins all
  pass.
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

## Open (for the PI, W4a, W5, W6 and W7)
- **The real spatial presets mostly have no solve from the prior (HIGH, for the PI).** The table
  under "Review round 1" solves every phi = id setting of every spatial preset at its real size.
  - Solved: linear_ring, linear_ring_equivalence, linear_ring_tiny (all settings), and
    phase_transition at λ_max = 0.1 (4 of 20 settings, every d).
  - Failed: phase_transition at λ_max ≥ 0.5 (16 of 20, every d), every phi = id setting of
    spatial_exp (8 of 8), and spatial_n_scan solved "as id" (5 of 5). All with the same kind,
    NOT_NORMALISABLE_WINDOW. The tilts are not normalisable in each of the first 50 sweeps, and
    at the last accepted sweep the smallest per-mode margin is far below zero (down to -1e3).
  - The real phase_transition preset has N = 512, P = 128, D_out = 64 and α = 0.82.
  - With the window retried (round 2) the table tries every damping, 1 to 1/16, on each of
    these settings and none is cured, as the reviewer found for phase_transition
    (tmp/review-w4/preset_all.py). The margin at the last accepted sweep is the same, to the
    digits shown, at η = 1 (round 1) and η = 1/16 (round 2): the iterate does not get away from
    where it starts, and the tilts the data imply there are already not normalisable.
  - The reviewer's β-continuation (tmp/review-w4/cont*.py; d = 2, λ_max = 0.5, L = 1; I did
    not reproduce it) shows the margin going to 0 while tr Φ grows without bound near
    β ≈ 1.6–1.7e3. That suggests there is no normalisable saddle at the preset's β = 1e4,
    possibly the condensation the preset is named for.
  - Before W5–W7 the PI should decide what the theory should be for these settings: a
    different β range, a saddle beyond the normalisable region, or a different order parameter.
- **Correction to my round-0 L = 2 diagnosis (W4a; MED).**
  - The "β = 1e4, α ≈ 0.013" failure I reported was on the shrunk test config (N = 12,
    P = 16, `tests/test_spatial_meanfield_inputs.phase_config`), not on the preset.
  - On that shrunk config at L = 2, the spatial problem fails at β = 1e4 and 1e3 at every
    damping. The isotropic problem also fails at β = 100. Both solve at β = 10
    (tmp/probe_l2b.py).
  - The reviewer found that the spatial L = 2 problem has a fold at β ≈ 431.6, with a margin of
    0.34–0.45. That is a turning point of the solution branch, not a normalisability boundary,
    so it needs the step control (W4a) or continuation, not a smaller damping.
  - No shipped spatial preset has L = 2.
- **The retried set (PM decision, review round 2).** `SPATIAL_RETRY_REASONS` =
  {NOT_NORMALISABLE_WINDOW, DAMPING_FLOOR, RESIDUAL_ROSE}: the non-normalisable and
  rising-residual failures, which a smaller starting damping can cure. The window is the failure
  the PI chose the back-off for (a wide penalty spectrum fails at η = 1, smaller steps converge),
  and the program's wording "non-normalisable / rising residual" covers it. Not retried: the sweep
  cap, a prior that is not normalisable, a non-finite residual. On the real presets that have no
  solve the retries cure nothing and cost about 5 × 50 sweeps, at most 3 s per setting in the
  table.
- The step control of `_iterate` is unchanged; the pin in tests/test_linear_spatial.py still
  holds for `solve_linear`.
- Cost: with a net (or `on_outer`) every sweep also computes the plain Φ (`spatial_solution`,
  one pass over the modes); not measured at large N.
- W5: the exp solve stage still refuses B > 1 (`linear_ring*` and `phase_transition`).
- W6: the ring against `predicted_spectra`; the saved C (`load_spatial_meanfield`) is the
  quantity to compare.
- The learned part is reported on C only (decision 3).

## Review round 1 (reviewed a06e349: wiring correct; fix first)
Fixes, on the same branch:
1. **Narrowed back-off (MEDIUM).**
   - `fct.linear_meanfield.IterationFailure` is an enum with these kinds:
     PRIOR_NOT_NORMALISABLE, DAMPING_FLOOR (η below eta_min on non-normalisable trial tilts),
     RESIDUAL_ROSE (η below eta_min on a rising residual), NOT_NORMALISABLE_WINDOW, SWEEP_CAP
     and NON_FINITE_RESIDUAL.
   - `LinearIterationError(message, reason)` carries the kind (it pickles), and
     `Reference.reason` records why a Y = 0 solve failed. The messages are unchanged, and
     `fct.ansatz_meanfield` raises the same kinds.
   - `fct.meanfield.backed_off(settings, attempt, log, what)` retries only
     `SPATIAL_RETRY_REASONS = {DAMPING_FLOOR, RESIDUAL_ROSE}`. Any other failure, or the last
     damping's, is re-raised with a note naming its kind and the dampings tried.
   - `spatial_reference` (the Y = 0 solve) and `_solve_spatial` both go through it, and so
     does the table script.
   - The test that locked in retrying the sweep cap now asserts that no retry happens. The
     window kind left the retried set in this round and came back in round 2 (the PM's decision,
     recorded under Open); criterion 6 lists the tests of both.
2. **Correction of Open and the table (HIGH):** above and below.
3. **LOW:**
   - The `solve` docstring says `on_outer` also sees the sweeps of attempts that are later
     discarded.
   - `OuterSnapshot.spatial` is set for a spatial solve, and `exemplar.live_figures` then labels
     the tilt "Ĉ (tilt of C)" next to the plain Φ.
   - config.py folds the spatial version in only for an exact linear config. Versus main this
     moves only the 34 exact-linear settings' pins (see Hashes).
   - The `_check_spatial_matches` message is fixed.
   - Tests:
     - The saved plain Φ at L = 1 is checked against the scalar oracle in the shared basis.
     - `train_mse_theory` is checked against a dense GP mean built from the saved C and the
       sampled K_out, not against `readout_predictor`.
     - The halving count is checked through the recorded η.
     - New tests cover `saddle_margins` (against per-mode eigenvalues, spatial and isotropic),
       the hash of a spatial tanh config, and pickling of the failure.
   - Style:
     - `_exact_record`, `_recorder` and `_solve_spatial` take one `_ExactSolve`.
     - `SpatialRecord.from_payload` has a docstring.
     - The hand formatting (`# fmt: skip`) is gone from the new code.
   - New: `lin.saddle_margins(prob, point)`, the smallest per-mode λ_min(I + λ S T S) per layer
     at a point (a diagnostic, used by the table).

Ran on bb1e81a:
- tests/test_meanfield_spatial.py (23), test_meanfield, test_linear_spatial, test_linear_meanfield,
  test_exp_hashes, test_meanfield_pins, test_cli, test_ansatz_meanfield, test_exemplar,
  test_cache_health_audit and test_linear_anderson: 447 passed, 1 skipped (CUDA).
- ruff check fct tests scripts notebooks and ruff format --check: clean.
- Full suite, serial (tmp/full3.log): `3800 passed, 3 skipped, 16 warnings in 1098.92s (0:18:18)`.

## Review round 2 (PM decision: retry the non-normalisable window)
- `SPATIAL_RETRY_REASONS` gains NOT_NORMALISABLE_WINDOW (above, and in the `backed_off`
  docstring and design.md); SWEEP_CAP, PRIOR_NOT_NORMALISABLE and NON_FINITE_RESIDUAL stay
  unretried.
- Tests: the six-decade acceptance case through `run_meanfield` (γ = 3/8, N = 8, "none") and the
  pin through `solve` (γ = 0.4, both accelerations) are back; the RESIDUAL_ROSE test, the
  sweep-cap no-retry test and a new prior-not-normalisable no-retry test stay.
- The table was rerun with the new rule (below).
- Ran: test_meanfield_spatial (25 passed alone), then test_meanfield_spatial, test_meanfield,
  test_linear_spatial, test_linear_meanfield and test_exp_hashes together (237 passed, 1 skipped
  (CUDA)); ruff check and format clean. Only meanfield.py, the tests, a docstring of
  linear_meanfield.py and the docs changed, so the full suite was not rerun (the last one, on
  bb1e81a: 3800 passed, 3 skipped).

## Review round 3 (confirmation review of 5e78c15: merge, after a short round)
- `backed_off` has a parametrised unit test with a fake attempt raising each of the six kinds:
  the window, DAMPING_FLOOR and RESIDUAL_ROSE are tried at all five dampings, the other three
  once, and the error's `dampings` and note say so. A second test checks the first result and
  its damping are returned.
- The ansatz solve's raise sites carry their kinds (PRIOR_NOT_NORMALISABLE, SWEEP_CAP,
  DAMPING_FLOOR; tested). Its window and RESIDUAL_ROSE sites are not reached by a small problem
  here and are covered by reading only. `lin._start` raises PRIOR_NOT_NORMALISABLE at a
  negative rate tilt, tested without a monkeypatch.
- `saddle_margins` is tested at the first and last sweeps of a failing iteration (the shrunk
  phase_config, L = 2, β = 1e4, rate tilt 0.3), spatial and isotropic: margins from -146 to
  4.3, every one more than 0.5 from 1, equal to the per-mode eigenvalues to 1e-8.
- `spatial_reference`: a failed Y = 0 solve's `Reference.failure` and the warning name the kind
  and the dampings tried, and the Reference keeps the last attempt's sweep count.
- `LinearIterationError` gains `dampings` (set by `backed_off`); `__reduce__` passes the
  instance dict, so `dampings` and `__notes__` survive a pickle (tested).
- The table script prints a failed child's stderr and reports it as "error"; the dampings come
  from `err.dampings`, not from the note's text; the unused log is gone. Its output on
  phase_transition is unchanged.
- The halving tests count the data solve's halvings only ("exact linear solve failed at").
- `OuterSnapshot.spatial` and the "Ĉ (tilt of C)" label are tested, through `run_meanfield`'s
  snapshots and `final_figures`.
- Docs: the misplaced design.md sentence moved to the hash bullet, the long lines wrapped, the
  stale narrowing sentence above fixed.
- Ran: test_meanfield_spatial (37), test_meanfield, test_linear_spatial,
  test_ansatz_meanfield, test_exp_hashes, test_exemplar and test_linear_meanfield together:
  331 passed, 1 skipped (CUDA); ruff check and format clean. The full suite was not rerun.

### The spatial presets at their real sizes (scripts/spatial_meanfield_table.py)
Command: `python scripts/spatial_meanfield_table.py` (CPU, 600 s cap per setting; no setting came
near it).
- The phi = id settings of each spatial preset run through `config_linear_problem`, the Y = 0
  reference and the data solve, both with the back-off of round 2. B is ignored.
- "eta" is the damping the solve converged at, or the dampings tried: every failing setting was
  tried at 1, 1/2, 1/4, 1/8 and 1/16, and "sweeps" is that of the last attempt.
- "min margin" is the smallest per-mode λ_min(I + λ S T S) at the last accepted data sweep.
- spatial_n_scan and spatial_tiny have no phi = id setting; they are solved "as id", a
  hypothetical.

| preset | setting | axes | phi | P | N | D_out | L | alpha | gamma | outcome | eta | reference eta | sweeps | seconds | min margin |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| linear_ring | 0 | beta=10.0 | id | 256 | 512 | 4 | 1 | 102 | 0.00781 | solved | 1 | 1 | 8 | 1 | 0.233 |
| linear_ring_equivalence | 0 | beta=10.0 | id | 256 | 512 | 4 | 1 | 102 | 0.00781 | solved | 1 | 1 | 8 | 1 | 0.233 |
| linear_ring_tiny | 0 | parametrisation=penalty, lr=3.75e-05 | id | 32 | 16 | 4 | 1 | 512 | 0.25 | solved | 1 | 1 | 3 | 0 | 1 |
| linear_ring_tiny | 1 | parametrisation=penalty, lr=0.0003125 | id | 32 | 16 | 4 | 1 | 512 | 0.25 | solved | 1 | 1 | 3 | 0 | 1 |
| linear_ring_tiny | 2 | parametrisation=whitened, lr=3.75e-05 | id | 32 | 16 | 4 | 1 | 512 | 0.25 | solved | 1 | 1 | 3 | 0 | 1 |
| linear_ring_tiny | 3 | parametrisation=whitened, lr=0.0003125 | id | 32 | 16 | 4 | 1 | 512 | 0.25 | solved | 1 | 1 | 3 | 0 | 1 |
| phase_transition | 0 | d=1, lambda_max=0.1 | id | 128 | 512 | 64 | 1 | 0.819 | 0.125 | solved | 1 | 1 | 1 | 0 | 0.983 |
| phase_transition | 1 | d=1, lambda_max=0.5 | id | 128 | 512 | 64 | 1 | 0.819 | 0.125 | NOT_NORMALISABLE_WINDOW | 1, 0.5, 0.25, 0.125, 0.0625 | 1 | 50 | 1 | -1.1 |
| phase_transition | 2 | d=1, lambda_max=0.75 | id | 128 | 512 | 64 | 1 | 0.819 | 0.125 | NOT_NORMALISABLE_WINDOW | 1, 0.5, 0.25, 0.125, 0.0625 | 1 | 50 | 1 | -9.87 |
| phase_transition | 3 | d=1, lambda_max=0.9 | id | 128 | 512 | 64 | 1 | 0.819 | 0.125 | NOT_NORMALISABLE_WINDOW | 1, 0.5, 0.25, 0.125, 0.0625 | 1 | 50 | 1 | -21.6 |
| phase_transition | 4 | d=1, lambda_max=0.99 | id | 128 | 512 | 64 | 1 | 0.819 | 0.125 | NOT_NORMALISABLE_WINDOW | 1, 0.5, 0.25, 0.125, 0.0625 | 1 | 50 | 2 | -32 |
| phase_transition | 5 | d=2, lambda_max=0.1 | id | 128 | 512 | 64 | 1 | 0.819 | 0.125 | solved | 1 | 1 | 2 | 1 | 0.936 |
| phase_transition | 6 | d=2, lambda_max=0.5 | id | 128 | 512 | 64 | 1 | 0.819 | 0.125 | NOT_NORMALISABLE_WINDOW | 1, 0.5, 0.25, 0.125, 0.0625 | 1 | 50 | 1 | -8.05 |
| phase_transition | 7 | d=2, lambda_max=0.75 | id | 128 | 512 | 64 | 1 | 0.819 | 0.125 | NOT_NORMALISABLE_WINDOW | 1, 0.5, 0.25, 0.125, 0.0625 | 1 | 50 | 1 | -44.6 |
| phase_transition | 8 | d=2, lambda_max=0.9 | id | 128 | 512 | 64 | 1 | 0.819 | 0.125 | NOT_NORMALISABLE_WINDOW | 1, 0.5, 0.25, 0.125, 0.0625 | 1 | 50 | 2 | -93.2 |
| phase_transition | 9 | d=2, lambda_max=0.99 | id | 128 | 512 | 64 | 1 | 0.819 | 0.125 | NOT_NORMALISABLE_WINDOW | 1, 0.5, 0.25, 0.125, 0.0625 | 1 | 50 | 2 | -137 |
| phase_transition | 10 | d=3, lambda_max=0.1 | id | 128 | 512 | 64 | 1 | 0.819 | 0.125 | solved | 1 | 1 | 2 | 0 | 0.837 |
| phase_transition | 11 | d=3, lambda_max=0.5 | id | 128 | 512 | 64 | 1 | 0.819 | 0.125 | NOT_NORMALISABLE_WINDOW | 1, 0.5, 0.25, 0.125, 0.0625 | 1 | 50 | 1 | -53.3 |
| phase_transition | 12 | d=3, lambda_max=0.75 | id | 128 | 512 | 64 | 1 | 0.819 | 0.125 | NOT_NORMALISABLE_WINDOW | 1, 0.5, 0.25, 0.125, 0.0625 | 1 | 50 | 1 | -270 |
| phase_transition | 13 | d=3, lambda_max=0.9 | id | 128 | 512 | 64 | 1 | 0.819 | 0.125 | NOT_NORMALISABLE_WINDOW | 1, 0.5, 0.25, 0.125, 0.0625 | 1 | 50 | 1 | -552 |
| phase_transition | 14 | d=3, lambda_max=0.99 | id | 128 | 512 | 64 | 1 | 0.819 | 0.125 | NOT_NORMALISABLE_WINDOW | 1, 0.5, 0.25, 0.125, 0.0625 | 1 | 50 | 1 | -794 |
| phase_transition | 15 | d=4, lambda_max=0.1 | id | 128 | 512 | 64 | 1 | 0.819 | 0.125 | solved | 1 | 1 | 2 | 1 | 0.429 |
| phase_transition | 16 | d=4, lambda_max=0.5 | id | 128 | 512 | 64 | 1 | 0.819 | 0.125 | NOT_NORMALISABLE_WINDOW | 1, 0.5, 0.25, 0.125, 0.0625 | 1 | 50 | 2 | -214 |
| phase_transition | 17 | d=4, lambda_max=0.75 | id | 128 | 512 | 64 | 1 | 0.819 | 0.125 | NOT_NORMALISABLE_WINDOW | 1, 0.5, 0.25, 0.125, 0.0625 | 1 | 50 | 2 | -1.02e+03 |
| phase_transition | 18 | d=4, lambda_max=0.9 | id | 128 | 512 | 64 | 1 | 0.819 | 0.125 | NOT_NORMALISABLE_WINDOW | 1, 0.5, 0.25, 0.125, 0.0625 | 1 | 50 | 2 | -0.039 |
| phase_transition | 19 | d=4, lambda_max=0.99 | id | 128 | 512 | 64 | 1 | 0.819 | 0.125 | NOT_NORMALISABLE_WINDOW | 1, 0.5, 0.25, 0.125, 0.0625 | 1 | 50 | 2 | -3.46 |
| spatial_exp | 0 | phi=id, n_latents=2, length_scale=0.05 | id | 128 | 512 | 64 | 1 | 16.4 | 0.125 | NOT_NORMALISABLE_WINDOW | 1, 0.5, 0.25, 0.125, 0.0625 | 1 | 50 | 2 | -1.29 |
| spatial_exp | 1 | phi=id, n_latents=2, length_scale=0.1 | id | 128 | 512 | 64 | 1 | 16.4 | 0.125 | NOT_NORMALISABLE_WINDOW | 1, 0.5, 0.25, 0.125, 0.0625 | 1 | 50 | 2 | -5.06 |
| spatial_exp | 2 | phi=id, n_latents=2, length_scale=0.15 | id | 128 | 512 | 64 | 1 | 16.4 | 0.125 | NOT_NORMALISABLE_WINDOW | 1, 0.5, 0.25, 0.125, 0.0625 | 1 | 50 | 2 | -10.4 |
| spatial_exp | 3 | phi=id, n_latents=2, length_scale=0.2 | id | 128 | 512 | 64 | 1 | 16.4 | 0.125 | NOT_NORMALISABLE_WINDOW | 1, 0.5, 0.25, 0.125, 0.0625 | 1 | 50 | 2 | -81.5 |
| spatial_exp | 4 | phi=id, n_latents=4, length_scale=0.05 | id | 128 | 512 | 64 | 1 | 16.4 | 0.125 | NOT_NORMALISABLE_WINDOW | 1, 0.5, 0.25, 0.125, 0.0625 | 1 | 50 | 2 | -4.59 |
| spatial_exp | 5 | phi=id, n_latents=4, length_scale=0.1 | id | 128 | 512 | 64 | 1 | 16.4 | 0.125 | NOT_NORMALISABLE_WINDOW | 1, 0.5, 0.25, 0.125, 0.0625 | 1 | 50 | 1 | -13.3 |
| spatial_exp | 6 | phi=id, n_latents=4, length_scale=0.15 | id | 128 | 512 | 64 | 1 | 16.4 | 0.125 | NOT_NORMALISABLE_WINDOW | 1, 0.5, 0.25, 0.125, 0.0625 | 1 | 50 | 2 | -22.6 |
| spatial_exp | 7 | phi=id, n_latents=4, length_scale=0.2 | id | 128 | 512 | 64 | 1 | 16.4 | 0.125 | NOT_NORMALISABLE_WINDOW | 1, 0.5, 0.25, 0.125, 0.0625 | 1 | 50 | 1 | -159 |
| spatial_n_scan | 0 | N=64 | tanh (as id) | 164 | 64 | 64 | 1 | 63 | 1 | NOT_NORMALISABLE_WINDOW | 1, 0.5, 0.25, 0.125, 0.0625 | 1 | 50 | 1 | -0.0154 |
| spatial_n_scan | 1 | N=128 | tanh (as id) | 164 | 128 | 64 | 1 | 63 | 0.5 | NOT_NORMALISABLE_WINDOW | 1, 0.5, 0.25, 0.125, 0.0625 | 1 | 50 | 1 | -0.223 |
| spatial_n_scan | 2 | N=256 | tanh (as id) | 164 | 256 | 64 | 1 | 63 | 0.25 | NOT_NORMALISABLE_WINDOW | 1, 0.5, 0.25, 0.125, 0.0625 | 1 | 50 | 1 | -1.52 |
| spatial_n_scan | 3 | N=512 | tanh (as id) | 164 | 512 | 64 | 1 | 63 | 0.125 | NOT_NORMALISABLE_WINDOW | 1, 0.5, 0.25, 0.125, 0.0625 | 1 | 50 | 2 | -6.66 |
| spatial_n_scan | 4 | N=1024 | tanh (as id) | 164 | 1024 | 64 | 1 | 63 | 0.0625 | NOT_NORMALISABLE_WINDOW | 1, 0.5, 0.25, 0.125, 0.0625 | 1 | 50 | 3 | -5.7 |
| spatial_tiny | 0 | N=4 | tanh (as id) | 16 | 4 | 6 | 1 | 0.0192 | 1.5 | solved | 1 | 1 | 11 | 0 | 1.08 |
| spatial_tiny | 1 | N=8 | tanh (as id) | 16 | 8 | 6 | 1 | 0.0192 | 0.75 | solved | 1 | 1 | 13 | 0 | 1 |

## Merge (PM, 2026-11-24)
Reviews:
- First review (a06e349): wiring correct. Found a too-wide back-off and that the real presets mostly
  have no solve.
- Confirmation review (5e78c15): merge. Retry set {window, damping floor, residual rose} (PM
  decision, matching the PI's intent); exactly 34 solve pins moved; saddle_margins checked against
  a dense computation.
- Round 3 (22ccee6): the remaining test gaps were closed.
PM full suite on 22ccee6: 3817 passed, EXIT 0.
PI direction (2026-11-24): rings first (W5 ensembles: the solve stage does a theory-only solve per
setting; W6 against predicted_spectra and the SGLD ensembles), then map the boundary where the
saddle stops being normalisable.
