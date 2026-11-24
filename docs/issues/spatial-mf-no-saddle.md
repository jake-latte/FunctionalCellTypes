---
type: infrastructure
complexity: complex
status: in review
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# W8a: record "no normalisable saddle" as a result of the solve stage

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
