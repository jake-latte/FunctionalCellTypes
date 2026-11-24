---
type: infrastructure
complexity: complex
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# W8a: record "no saddle reached from the prior by the damping back-off" as a result of the solve stage

Program: `docs/issues/spatial-linear-meanfield-program.md` (W8, "map the boundary"). Branch
`spatial-mf-no-saddle`, from 001e1d1 (FCT main).

PI decision: a setting whose mean-field solve has no normalisable saddle point is a RESULT (it is the
phase boundary), not an error to retry.

## Decisions taken here
- **Which kinds are "no saddle".** `NO_SADDLE_REASONS = SPATIAL_RETRY_REASONS` =
  {NOT_NORMALISABLE_WINDOW, DAMPING_FLOOR, RESIDUAL_ROSE}, and only once the whole damping back-off
  (`spatial_dampings`: η down to η/16, none below linear_eta_min) has failed. These are the kinds a
  smaller step would cure if the saddle were merely overshot; the back-off has tried that.
  Not "no saddle" (still `UnconvergedSolveError`, nothing recorded, exit 1 in `exp run`):
  - SWEEP_CAP: a slow iteration, not a missing saddle;
  - NON_FINITE_RESIDUAL: a numerical fault;
  - PRIOR_NOT_NORMALISABLE: a configuration error;
  - any failure of the isotropic exact solve: it does not back off, so a failure at linear_eta alone
    is not evidence that no saddle exists (and its behaviour stays bit for bit unchanged).
- **Exit code: 0.** A recorded no-saddle setting is a result. `exp run` (with or without `--index`)
  and `fct solve` print one line and exit 0. So a SLURM array task for such a setting succeeds, and
  `exp status --stage solve` is where the boundary shows. Errors still exit 1.
- **Status token: `no-saddle`** (hyphenated, so the status column stays one whitespace-separated
  word). The summary line gains ", N no-saddle" when N > 0, like unhealthy and malformed.
- **Cache semantics: like final.pt.** The record is keyed by the solve's config hash (`theory_hash`,
  which equals `meanfield_hash` at B = 1) and carries the same provenance record as a final.pt
  (`_provenance`: action version, n_points, gamma, constants, readout gain). A different hash or
  record is "stale": `exp status` says so, and `run_setting` and the loaders raise StaleCacheError,
  as for a stale final.pt. Training the net does not make it stale, and neither does `exp extend`.
  The theory, which has no saddle, depends on neither.
- **Retry.** `retry_no_saddle=True` (`solve`, `run_meanfield`, `run_theory_meanfield`,
  `run_setting`), or `--retry-no-saddle` on `exp run` and `fct solve`, ignores the record and solves.
  The outcome then replaces it: a new record, or a final.pt, which deletes the record. Without the
  flag a recorded setting is skipped with a one-line note, and a direct `solve` with a
  checkpoint_dir raises NoSaddleError from the record without solving.
- **One error class.** `NoSaddleError` subclasses `UnconvergedSolveError`, so code that catches the
  latter (and the CLI's USER_FIXABLE_ERRORS) keeps working. Its `record` is the file's contents. It
  pickles with the record.

## The record: CACHE_DIR/meanfield/no_saddle.json
Written atomically (`.tmp` + rename), JSON, read back with `read_no_saddle`. That function raises
ValueError for something that is not such a record, and `exp status` then shows "stale".

| key | value |
|---|---|
| `outcome` | `"no normalisable saddle"` |
| `kind` | the `IterationFailure` name, e.g. `NOT_NORMALISABLE_WINDOW` |
| `message` | the iteration's message |
| `dampings` | the dampings tried, in order, e.g. `[1.0, 0.5, 0.25, 0.125, 0.0625]` |
| `margins` | per layer, min_q λ_min(I + λ_q S T S) at the last accepted sweep of the last attempt (`lin.saddle_margins`); `[]` if no sweep was accepted |
| `min_margin` | min of `margins` (None if empty) |
| `sweeps` | the accepted sweeps of the last attempt |
| `config_hash` | the solve's key |
| `action_version`, `n_points`, `gamma`, `prior_scale`, `alpha`, `rate_tilt`, `learning_prefactor` (+ `readout_gain` while the cfg leaves alpha or c to it) | the record a final.pt of the same solve carries; checked by `record_matches` |
| `spatial_version` | `SPATIAL_MEANFIELD_VERSION` |
| `code_version` | `git describe --always --dirty` of the fct source tree, or None outside a git checkout (provenance only, not a key) |

Example (the shrunk phase_transition setting at L = 2, tests/test_exp_no_saddle.py): kind
NOT_NORMALISABLE_WINDOW, dampings 1 to 1/16, margins [0.296, -31.6], 50 sweeps.

## Interface
- `fct.meanfield`:
  - new: `NoSaddleError`, `NO_SADDLE_REASONS`, `NO_SADDLE_FILE`, `no_saddle_path`,
    `read_no_saddle`, `current_no_saddle(cache_dir, cfg)` (the current record or None;
    StaleCacheError if it belongs to another config) and `no_saddle_summary(record)` (one line);
  - `solve`, `run_meanfield`, `run_theory_meanfield`: `retry_no_saddle=False`;
  - `_solve_spatial` raises NoSaddleError for the no-saddle kinds and keeps the last accepted
    sweep's point for the margins;
  - `load_meanfield`, `load_spatial_meanfield`, `load_theory_meanfield`: NoSaddleError (record
    accepted under the loader's key or `theory_hash`) instead of FileNotFoundError.
- `fct.exp`:
  - `Status` gains "no-saddle", and `_solve_state` reads the record when there is no final.pt
    (`_no_saddle_state`);
  - `run_setting(..., retry_no_saddle=False)` catches NoSaddleError, logs one line and returns. A
    "no-saddle" setting is skipped with a note. The stale message names no_saddle.json when that
    is the stale file.
- `fct.cli`:
  - `exp status` counts no-saddle;
  - `exp run --retry-no-saddle` and `solve --retry-no-saddle`;
  - `fct solve` prints the no-saddle line and exits 0;
  - the help texts are updated.
- `fct.ring_view`:
  - `no_saddle(run)`;
  - `load_ring_theory` raises NoSaddleError for a recorded setting;
  - `theory_section` says "no normalisable mean-field saddle point (<summary>), so no theory to
    compare with" before the trained and missing checks.
- `scripts/spatial_meanfield_table.py`: not changed (optional item). It solves in memory at the
  presets' real sizes and writes nothing, so it has no records to read. `exp status --stage solve`
  lists the recorded ones of an experiment. Reading an experiment's records into the table is left
  for W8b/W8c if the boundary map wants it.
- Docs:
  - design.md gains a new subsection, "No normalisable saddle point: a recorded result";
  - the theory-only and ring-reader paragraphs, the run_meanfield/run_theory_meanfield/loader
    lines, setting_status, run_setting and the CLI lines are updated;
  - README: the solve-stage paragraph.

## Tests (tests/test_exp_no_saddle.py, written first; ImportError at collection before the code)
On the shrunk phase_transition ensemble (B = 8, net.L ∈ {1, 2}; L = 2 has no saddle):
- the record is written, the run exits 0, and setting 0 is solved. kind, dampings, sweeps and the
  per-layer margins match a direct `backed_off` + `saddle_margins` of `config_linear_problem`
  (margins to 1e-10). The hash is `theory_hash`, and `record_matches` holds;
- one line "setting 1: no normalisable saddle point (...); recorded in <path>", with no error
  output; `--index 1` also exits 0;
- `exp status --stage solve` shows `no-saddle` and "1 done, 0 partial, 0 missing, 0 stale, 1
  no-saddle";
- a rerun skips it with a note naming `--retry-no-saddle`, solves nothing and leaves the file
  untouched;
- `--retry-no-saddle` solves again and rewrites the record. A hand-made record on the solvable
  L = 1 setting is skipped, then a retry solves it, writes final.pt and removes the record;
- a record of another hash is stale (status; StaleCacheError naming no_saddle.json from
  run_setting and the loader). `exp extend` keeps it "no-saddle";
- the three loaders raise NoSaddleError with the record (the two single-network loaders on the B = 1
  config of the same theory), and `current_no_saddle` returns it. The error pickles;
- ring view: a ring setting with a record raises NoSaddleError from `load_ring_theory`, and
  `theory_section` says "no normalisable mean-field saddle point" and not "exp run";
- not recorded: the sweep cap (through exp, which exits 1 with status "missing"; and through
  `run_meanfield` on the six-decade problem), and a prior that is not normalisable;
  NO_SADDLE_REASONS equals the retried set;
- B = 1: trained, the solve with the net records under `meanfield_hash` (= `theory_hash`) and
  stays "no-saddle" once trained. `load_meanfield` raises NoSaddleError. `fct solve DIR` prints
  the line and exits 0, and `--retry-no-saddle` solves again. Untrained B = 1 too.
- tests/test_exp_theory_solve.py: the test that expected exit 1 and "missing" for this case is
  removed (superseded above). Its `phase_exp` docstring points here.
- No hash moves: tests/test_exp_hashes.py and tests/test_meanfield_pins.py pass unchanged.

## What ran
- tests/test_exp_no_saddle.py: 18 passed.
- Targeted (test_exp_no_saddle, test_exp_theory_solve, test_meanfield_spatial, test_cli,
  test_ring_view, test_exp_hashes, test_exp_solve, test_ensemble_readers, test_cache_health_audit,
  test_meanfield_pins, test_exp_spatial, test_ring_ensembles_vs_theory): 375 passed.
- `ruff check` and `ruff format --check` on fct, tests, scripts and notebooks: clean.
- Full suite, serial, on 45f8e0f (tmp/full.log): `3 failed, 3883 passed`. All three were in
  tests/test_exp.py: their fakes of `run_setting` lacked the new `retry_no_saddle` keyword. They
  were fixed in 4e0a167 (test_exp.py: 58 passed).
- Full suite, serial, rerun on 4e0a167 (tmp/full2.log): `3886 passed, 16 warnings in 1470.75s
  (0:24:30)`, EXIT 0.

## Open
- `fct plot --which kernels` on a no-saddle cache still says "skipped kernels: missing
  meanfield/final.pt" (it checks files before loading). It is harmless but does not say "no saddle".
- The record keeps only the last attempt's sweeps and margins, not those of every damping.

## Review round 1 (review of f1a7fae: fix first; the record overclaimed)
Merged main (6ac119c, fct/gibbs*.py only) first: no conflict. The sections above describe round 0;
where they differ, this section holds.

HIGH
1. **The false positive is fixed, and the wording now claims less.**
   - The reviewer's case was the six-decade problem with linear_eta_min = 0.5. There
     `spatial_dampings` gives only [1, 0.5]. The solve recorded DAMPING_FLOOR with 0 sweeps and no
     margins, although the default back-off converges. Now a failure is recorded only when the
     back-off tried all SPATIAL_ETA_HALVINGS + 1 = 5 dampings and the last attempt accepted at
     least one sweep (`_not_a_finding`). Otherwise the error is a plain UnconvergedSolveError
     whose message says why it was not recorded ("tried 2 of its 5 dampings (linear_eta_min cuts
     it short)", or "the last attempt accepted no sweep").
   - The reviewer's script (tmp/review-w8a/false_positive.py) now prints "Unconverged (not
     recorded)" for that case. Both refusals have tests: the reviewer's case, and a fake iteration
     that fails before any sweep is accepted.
   - Wording: the outcome, NoSaddleError, the log lines, the CLI help, the ring view, design.md
     and README now say "no saddle reached from the prior by the damping back-off"
     (`NO_SADDLE_OUTCOME`). They no longer say "no normalisable saddle" or "the phase boundary".
     The record notes that a warm start or a continuation may still reach a saddle.
   - The record now has `start: "prior (cold)"` and `solver`
     (cfg.meanfield.solver.model_dump(mode="json")).
2. **Reach version.** `fct.no_saddle.NO_SADDLE_REACH_VERSION = 1` is written as `reach_version`.
   Bump it with any change to the iteration, the back-off or the start. It is not in any hash. A
   record of another version is handled like this:
   - `exp status`: "stale";
   - the loaders: StaleCacheError ("reach version");
   - `run_setting`: logs "its no-saddle record is of an older solver; solving again" and solves;
   - `solve`: removes the record and solves.
   - Tested end to end.

MEDIUM
3. **final.pt wins.**
   - The status ignores a record beside a final.pt (as before).
   - `ring_view.no_saddle` returns None when final.pt exists, so `theory_section` and
     `load_ring_theory` use the final.pt.
   - `solve`'s cached early return removes a leftover record.
   - Tested through the exp status, `load_theory_meanfield`, `run_theory_meanfield` and the ring
     view.
4. **A retry no longer leaves the old record.** A solve that starts (with a retry, or after an
   outdated record) removes the record first (`_clear_no_saddle`), so a retry that ends in the
   sweep cap leaves "missing". Tested.
5. **`code_version` no longer takes a lock.**
   - It runs `git rev-parse --short HEAD`, plus `git status --porcelain --untracked-files=no` for
     "-dirty", both with GIT_OPTIONAL_LOCKS=0, so neither takes index.lock. `git describe` is gone.
   - It runs only when a record is written, which is rare. I kept it inside the library rather
     than threading a provenance argument from the CLI and exp edge through `run_setting`,
     `run_*_meanfield` and `solve`: that would add an argument to five signatures for one string.
   - Tests: it returns None when git is unavailable (subprocess raising FileNotFoundError), and
     the only git commands are rev-parse and status, each with GIT_OPTIONAL_LOCKS=0.

LOW
6. DAMPING_FLOOR and RESIDUAL_ROSE are recorded end to end, through a fake `solve_linear` that runs
   the real iteration and fails with that kind after 2 accepted sweeps (kind, sweeps 2, all
   dampings, one margin). A failed isotropic solve (fake window failure) records nothing.
7. A stale record: `run_setting`'s StaleCacheError names `<setting>/meanfield/no_saddle.json` and
   says "Delete that file to solve the setting again" (not "delete the ROOT"). Tested.
8. Job scripts:
   - The jobs/fct_exp.sh header lists the extra solve states.
   - jobs/fct_solve.sh says that a no-saddle task exits 0 and that resubmits skip such settings.
   - `FCT_RETRY_NO_SADDLE=1` at `--submit` passes `--retry-no-saddle` to every task (carried by
     `--export=ALL`). It is refused for the train stage and for any value other than 1. The dry
     run shows the flag.
   - Tests in tests/test_slurm_script.py.
9. `exp run --retry-no-saddle` with `--stage train`: CliError ("applies to --stage solve only").
   Tested.
10. `run_setting` now returns True when the setting reached no saddle (recorded now or skipped).
    `exp run` without `--index` ends with "k of n settings: no saddle reached from the prior by the
    damping back-off: [indices]". Tested.
11. Margins are written as strict JSON. A non-finite margin becomes null; `min_margin` is the
    smallest finite one, or null (`finite_margins`). `write_record` uses `allow_nan=False`, so a
    NaN anywhere else is a ValueError before anything is written. Both are tested.
12. The record's I/O moved to the new fct/no_saddle.py (`read_record`, `write_record`,
    `stale_reason`, `outdated`, `current_record`, `summary`, `finite_margins`, `code_version`).
    fct.meanfield keeps the error, the finding, `no_saddle_state` and `current_no_saddle` (which
    need the config's key and record). The `theory_section` docstring now says it raises
    StaleCacheError for a stale record.

Ran (round 1):
- tests/test_exp_no_saddle.py: 33 passed.
- Targeted: test_exp_no_saddle, test_exp_theory_solve, test_exp, test_meanfield_spatial,
  test_ring_view, test_cli, test_exp_hashes, test_meanfield_pins and test_slurm_script: 358
  passed.
- `ruff check` and `ruff format --check` on fct, tests, scripts and notebooks: clean.
- Full suite, serial, on f273d0d (tmp/full3.log): `3933 passed, 16 warnings in 2547.12s
  (0:42:27)`, EXIT 0.

## Review round 2 (confirmation review of 5e6b20d: one small fix and lows)
1. MED, an infinite sampler field. The record dumped the whole SolverConfig, and a sampler field
   such as max_h2_growth may be inf. `write_record` (allow_nan=False) then refused it, so a valid
   finding became a traceback. The record's `solver` now holds the EXACT_LINEAR_FIELDS only: what
   the exact solve reads and hashes. The reviewer's probe (tmp/review-w8a2/probe_inf.py) now
   prints NoSaddleError and "record written: True". Tested with max_h2_growth = inf.
2. The leftover explanation is corrected in meanfield.py, design.md and the test docstring. The
   solve removes its record before it solves, so it never leaves one beside its final.pt. Such a
   record can come only from older code, a hand-made file or a concurrent writer.
3. Choice: **required**. A record also needs the last damping above linear_eta_min. At
   linear_eta_min = 1/16 all five dampings are tried, but the last attempt cannot halve its
   damping once, so the full back-off would be nominal. `_not_a_finding` refuses that case ("its
   last damping 0.0625 is not above linear_eta_min=0.0625, so it could not be halved"), and a test
   covers it.
4. `exp status` gives a reason for a stale record, after the setting's directory:
   - "(no_saddle.json of an older solver: exp run will solve it again)";
   - "(no_saddle.json of another config: delete <path>)".
   The new function is `fct.exp.stale_note`; both cases are tested. The variable `record` in
   `_solve_state` is renamed `record_state`.
5. The code-version test monkeypatches `no_saddle._git` (commit, and the "-dirty" flag from status
   output) instead of assuming a git checkout. The test for the case without git and the test for
   no index lock stay; the no-lock test no longer requires a checkout either.
6. The `run_setting` docstring is wrapped to 100 characters, the stray break in the
   `run_meanfield` docstring is fixed, and design.md's back-off bullet now says "where the
   back-off reaches no saddle point from the prior".

Ran (round 2):
- test_exp_no_saddle, test_exp and test_exp_theory_solve: 107 passed.
- test_cli, test_ring_view and test_meanfield_spatial: 106 passed.
- `ruff check` and `ruff format --check` on fct, tests, scripts and notebooks: clean.
- The full suite was not rerun. The last full run, on f273d0d (tmp/full3.log), gave 3933 passed.

## Merge (PM, 2026-11-24)
Reviews:
- First review (f1a7fae): fix first. It reproduced a false positive and found overclaiming
  wording, a solver dependence, and cache edge cases.
- Confirmation review (5e6b20d): every round-1 fix verified; one MED left (an inf sampler field
  crashed the record).
- Round 2 (a7a97c2) fixed that and the lows.
PM full suite on a7a97c2: 3938 passed, EXIT 0.
Context: W8b (spatial-mf-continuation) found that phase_transition setting 6's saddle condenses and
continues past β ≈ 1.6e3, with the solver, not the saddle, stalling. So a no_saddle.json record
means exactly what it says: no saddle REACHED from the prior by the damping back-off.
