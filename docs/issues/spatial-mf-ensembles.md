---
type: infrastructure
complexity: complex
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# W5: theory-only mean-field solve for ensemble experiments

Program: `docs/issues/spatial-linear-meanfield-program.md` (W5). Branch `spatial-mf-ensembles`,
from bad7de4 (FCT main).

Why: the ring presets (linear_ring B = 32, linear_ring_tiny B = 256, linear_ring_equivalence) and
phase_transition train ensembles, and the exp solve stage refused net.B > 1, because a solve with a
net is tied to that one network (`align_net`, `dist_net` and `train_mse_net` in its history). The
theory itself depends on no member and not on B. PI decision: lift the gate. For B > 1 the solve
stage solves once per setting, without a network, caches the result, and the ring view loads it so
that it can be compared with every member (the comparison is W6).

## Acceptance criteria (tests/test_exp_theory_solve.py, written first and seen failing at import)
1. Cache key: `theory_hash(cfg)` equals `meanfield_hash` of cfg at net.B = 1 for every setting of
   linear_ring_tiny, does not change between B = 3 and B = 7, and the ensemble's own
   `meanfield_hash` still differs (no existing hash moved).
2. `exp run ROOT --stage solve` on linear_ring_tiny at B = 3 (four settings, untrained) writes
   exactly one meanfield/final.pt per setting, stamped with `theory_hash`. The status is "done",
   and the history has no `align_net` or `dist_net`, and `train_mse_net` is None throughout.
3. The cached plain Φ and C equal a direct `solve_linear` + `spatial_solution` of
   `config_linear_problem` to 1e-10 relative. Φ and C differ by more than 1e-3, so the test can
   tell them apart. The η recorded is the config's linear_eta.
4. A rerun says "already done (solve)" for every setting and does not rewrite any final.pt.
5. `exp status --stage solve` shows each setting as done (or missing on a fresh ROOT) and names the
   ensemble settings whose solve is the theory alone.
6. Training the ensemble afterwards and then `exp extend --by 2` both leave the theory "done", and
   the solve is not redone.
7. B = 1 is unchanged: the solve is stamped with `meanfield_hash` and compares with the net.
   `load_theory_meanfield` reads it too, because the key is the same.
8. Per-setting failure: a shrunk phase_transition ensemble (B = 8) with net.L in [1, 2]. L = 2 has
   no normalisable saddle at β = 1e4. `exp run --stage solve` exits 1 and prints
   "setting 1 failed: UnconvergedSolveError … tried linear_eta 1, 0.5, 0.25, 0.125, 0.0625" with no
   traceback, followed by "1 of 2 settings failed: [1]". Setting 0 is done and setting 1 is
   "missing", with no final.pt. This is the existing `_run_all` path, which already reports
   per-setting failures and continues.
9. A nonlinear ensemble (spatial_tiny, tanh, B = 3) is refused with NonlinearMeanFieldDeferred
   before anything is written. This replaces the two ExpError("ensemble") tests in
   tests/test_ensemble_readers.py, which now assert the phi refusal.
10. `ring_view.load_ring_theory(run)` returns the cached theory (equal to
    `load_theory_meanfield`) for untrained settings. If the solve stage has not run, it raises a
    FileNotFoundError naming `exp run ROOT --index i --stage solve`.

## The cache-key decision
- `meanfield_hash` = `section_hash("data", "net", "train", "meanfield")`. B enters the net
  section's dump whenever it is not 1 (`HASH_OMITTED_AT_DEFAULT`), so it enters an ensemble's
  solve hash, and `exp extend` would move that hash.
- `theory_hash(cfg) = meanfield_hash(cfg with net.B = 1)`. This is an existing key, so no hash
  moves. For B = 1 it is exactly `meanfield_hash`.
- The other sections stay in the key. Train fields such as lr and the seeds do not change the
  theory, but dropping them would create a new kind of hash. As a result, each lr setting of
  linear_ring_tiny solves its own (identical) theory once, which costs well under a second.
- File: the same `meanfield/final.pt`. For a B = 1 setting the solve with its net and its theory
  share one entry. Once such a setting is extended to B > 1, its solve (with the net columns) is
  read as the theory, because the iterated quantities are identical and the net adds only
  columns. Previously such a solve went stale on extension (design.md, "Growing an ensemble").

## What the solve stage does now
- B > 1 (`exp.is_theory_solve`):
  - `require_exact_linear` refuses as before;
  - config.json and setting.json are written;
  - status is read against `theory_hash`, and a trained ensemble never makes the solve stale
    (`_done_without_net` is off);
  - otherwise it runs `run_theory_meanfield(cfg, dataset, dir)`, with no net, whether or not the
    ensemble is trained.
- B = 1: unchanged (`_solve_setting` → `run_meanfield` with the trained net, if there is one).
- `exp status --stage solve`: the same per-setting line and totals, plus a last line
  "settings [...] are ensembles (net.B > 1): their solve is the theory alone, …", printed only when
  there are such settings.

## Interface
- `fct.meanfield`:
  - `theory_hash(cfg)`;
  - `run_theory_meanfield(cfg, dataset, cache_dir, log=print, allow_unhealthy=False)`;
  - `load_theory_meanfield(cache_dir, cfg, device, allow_unhealthy=False, log=print) -> TheorySolve`.
    `TheorySolve` holds Phi (plain), C (= Phi without spatial kernels), Phi_hat, spatial
    (`SpatialRecord` or None), eta and history.
  - `run_meanfield` and the new function share `_run_config`. `_checked_payload` takes an optional
    hash.
- `fct.exp`: `is_theory_solve(cfg)`, `_solve_key(cfg)`. The B > 1 gate is gone.
- `fct.ring_view.load_ring_theory(run, log=print)`. The statistics and the predicted_spectra
  path are untouched.
- `fct.cli`: the `exp status` footer.
- Docs:
  - design.md gains a new subsection, "The theory-only solve of an ensemble", and updates to
    Ensembles, Growing an ensemble, the spatial solve, the meanfield API, setting_status,
    run_setting, the CLI status line and the ring view;
  - README: the phase_transition solve stage and the stale "spatial setting fails" sentence.

## What ran
- tests/test_exp_theory_solve.py: 11 passed (before the implementation: ImportError at
  collection).
- Targeted run, 369 passed: test_exp_theory_solve, test_ensemble_readers, test_exp_hashes,
  test_meanfield_spatial, test_exp_solve, test_cli, test_ring_view, test_ensemble_extend,
  test_meanfield_pins and test_exp_spatial.
- `ruff check` and `ruff format --check` on fct, tests, scripts and notebooks: clean.
- Full suite, serial (tmp/full.log), on the code of 7921475 (later commits are docs only): `3828 passed, 16 warnings in 1732.52s (0:28:52)`.

## Open
- The real non-normalisable presets (phase_transition λ_max ≥ 0.5, spatial_exp phi = id) will now
  fail per setting in the solve stage with UnconvergedSolveError, as W4's table predicts. A failed
  setting has no record on disk, so `exp status` shows it as "missing", not as "failed". If the PI
  wants the failure kept, a small failure record would be needed.
- W6 does the comparison with the members (`load_ring_theory`'s C and Φ against the ensemble's
  spectra).

## Review round 1 (review of 0eef30e: merge; one short round of fixes)
Merged main (9a85b98, W6a) first: no conflict.
1. `ring_view.load_ring_theory` checks for meanfield/final.pt itself (`meanfield.solve_path`), and
   its error names the path and only `python -m fct exp run ROOT --index i --stage solve`.
   `_checked_payload` takes the caller's advice for a missing file (`load_theory_meanfield`:
   "solve the theory first (the exp solve stage, or run_theory_meanfield)"). Tested: the message
   ends with the exp command, and "python -m fct" appears once.
2. `TheorySolve` docstring: Phi_hat is G(Φ) of the last sweep (`Point.Phi_hat_new`), not an
   iterate. The per-mode moments are not saved, and `config_linear_problem` +
   `spatial_solution` rebuild them. A new field `n_points` holds the points solved on (tested
   against data.P).
3. `load_theory_meanfield` drops NET_KEYS and sets train_mse_net to None in every sweep
   (`_theory_history`), so a B = 1 solve made with its net reads as a theory with no
   comparison. Tested: `load_meanfield` still shows `align_net`, the theory does not.
4. Program file: the W5 line and PI decision 5 now say what was decided.
5. `load_meanfield` / `load_spatial_meanfield` on an ensemble's theory-only final.pt raise
   `TheoryOnlySolveError` (a ValueError; in the CLI's USER_FIXABLE_ERRORS) naming
   `load_theory_meanfield`, instead of StaleCacheError. Tested for both loaders.
6. `_run_config` takes keyword arguments, and both callers use them.
7. `_as_one_network`'s docstring says why it is not `train.with_ensemble_size`: it avoids
   importing fct.train.
8. `exp status`: the footer is built only for `--stage solve` (`_print_theory_footer`) and says
   "all settings are ensembles …" or "n of m settings are ensembles …". Tested, and the train
   stage prints no footer.
9. The `theory_hash` docstring describes the present. The `setting_status` docstring is rewrapped.
   design.md's meanfield API lines are updated.

Ran:
- test_exp_theory_solve (12), test_ensemble_readers, test_exp_hashes, test_meanfield_pins,
  test_ring_view, test_cli, test_ring_meanfield, test_meanfield_spatial and
  test_cache_health_audit together: 258 passed.
- ruff check and format --check on fct, tests, scripts and notebooks: clean.
- The full suite was not rerun.

## Merge (PM, 2026-11-24)
Review: adversarial, by a fresh reviewer, verdict merge (no correctness bug; the cache key holds
across exp extend; refusals happen before writes; failed settings leave no files; W8 is not
blocked). Round 1 (b7445b2) fixed the missing-theory error advice, the TheorySolve docs and
n_points, dropped single-net history keys from the theory read, and added TheoryOnlySolveError and
small cleanups. PM full suite on b7445b2 (main 9a85b98 merged in): 3846 passed, EXIT 0.
For W6b: the per-mode moments are not saved; rebuild them with config_linear_problem +
spatial_solution (or fct/ring_meanfield.solve_spectra).
