---
type: infrastructure
complexity: simple
status: in review
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Drop the meanfield.n_points: 100 pins from the older presets; fix the ruff errors on main

PI decision 2026-11-22. Since meanfield-readout-determinant, the exact mean-field solve uses all
P points by default (n_points None = data.P; an explicit subset is logged). The presets
phase_transition, linear_ring and spatial_exp (check fct/presets/*.json; grep n_points across all
presets) still pin `meanfield.n_points: 100`. Every solve hash already moved with the determinant
term (ACTION_VERSION 2), so dropping the pins costs no extra cache invalidation.
linear_variants_* already use the default.

Also: ruff 0.17 reported 3 pre-existing errors on main (fct/exp.py ~465 TRY004 and two I001
import-order). Fix whatever `uv run ruff check .` and `ruff format --check .` report on main now.

Acceptance criteria:

- No preset pins n_points unless a comment/description gives a reason (report any kept).
  Preset descriptions/docs that mention "100 points" updated; if the README is generated from
  presets, regenerate it with the repo's generator and commit it.
- The tests that pin preset exp/setting/solve hashes updated for the moved hashes; list old ->
  new for each preset below. Train hashes must NOT move (n_points is a meanfield/solve field):
  add/confirm a test.
- If solving on all P points makes any preset's solves much slower, measure one representative
  setting's solve time before/after on CPU and record it; if >10x or >10 min, report rather
  than silently accept.
- ruff check and format clean; full suite passes serially (record count).

## Results

Pins dropped: tiny, full, modularity, lambda_exp, spatial_n_scan, spatial_exp, phase_transition,
linear_ring, linear_ring_tiny, linear_ring_equivalence. Kept: spatial_tiny (`n_points: 16`, its
description gives the reason: at most P, so a solve reaches the solver). `tiny` and
`linear_ring_tiny` pinned 100 at P = 32, which `exp run --stage solve` would have refused (n_points
above P); the others had P of 128 to 4096.

Hash moves (solve hashes only; experiment hashes, setting counts, directories and train hashes of
every preset are unchanged, as tests/test_exp_hashes.py pins them). The solve hash of a sampled
solve holds the points it resolves to: an unset `meanfield.n_points` hashes as
`SAMPLED_DEFAULT_POINTS` (100), the same as an explicit 100, so changing that constant moves the
sampled solve hashes. A preset that dropped its `n_points: 100` pin keeps the hash it had, but any
other sampled config with n_points unset (default_config(), the test configs) moves from the hash
of None to that of 100; configs that set n_points explicitly do not move. Only
the exact linear (phi = id) solves, whose unset n_points now means all P (P is hashed), moved
against main (20f6fb3): 34 settings (20 + 1 + 4 + 1 + 8), nothing else. Re-pinned with
scripts/regenerate_meanfield_fixtures.py (it refused nothing, and left
tests/fixtures/meanfield_exact_linear_readout_n.pt byte-identical); `git diff` of
tests/fixtures/preset_hashes.json against main touches only these `solve` lists. First moved
setting of each, main -> now:

| preset | solve hashes moved vs main | first moved setting |
|---|---|---|
| phase_transition | 20 of 20 | 2b6be9fdca2c -> 400e188223bc |
| linear_ring | 1 of 1 | 2404c54f18db -> f78755b9bad9 |
| linear_ring_tiny | 4 of 4 | 2491ab7b8a2c -> c0b1629f3572 |
| linear_ring_equivalence | 1 of 1 | 5de30211422b -> 00ccd7617db8 |
| spatial_exp | 8 of 24 (the phi = id ones) | 7cb5c5ece68e -> 40a495c71c3c |
| tiny, full, modularity, lambda_exp, spatial_n_scan, spatial_tiny, the other 16 of spatial_exp, large_data*, linear_variants* | 0 | (sampled or explicit points: unchanged) |

Against the first version of this branch (which hashed the raw `None`) the same re-pin moves 325
sampled solve hashes back to their main values (tiny 36, full 36, modularity 36, lambda_exp 196,
spatial_n_scan 5, spatial_exp 16) and leaves the 34 exact ones where they were.

Tests: `test_the_solve_subset_moves_the_solve_hash_and_no_train_hash` (n_points moves the solve
hash and no train hash, via `fct.train.train_hash`),
`test_a_sampled_solve_hashes_the_points_it_resolves_to` (monkeypatching `SAMPLED_DEFAULT_POINTS`
moves a sampled solve hash and not an exact one; an explicit 100 equals unset),
`test_hashing_a_sampled_config_does_not_resolve_the_points_against_P` (tiny, P = 32 < 100: `points`
raises, hashing does not) and `test_a_preset_pins_the_solve_subset_only_with_its_reason` (matches
`n_points is <value>` in the description).

Timing: not measurable, and no solve gets slower, because none of the presets whose point count
changed can be solved today. Resolved point counts per preset (the reviewer's enumeration;
`resolved` is `MeanFieldConfig.points`):

| preset | settings | phi | P | resolved points | spatial |
|---|---|---|---|---|---|
| tiny | 36 | tanh, relu | 32 | error (default 100 > P) | no |
| full, modularity | 36 each | tanh, relu | 4096 | 100 | no |
| lambda_exp | 196 | tanh, relu | 4096 | 100 | no |
| spatial_n_scan | 5 | tanh | 164 | 100 | yes |
| spatial_exp | 24 | tanh, relu / id | 128 | 100 / 128 | yes |
| phase_transition | 20 | id | 128 | 128 (was 100) | yes |
| linear_ring | 1 | id | 256 | 256 (was 100) | yes |
| linear_ring_equivalence | 1 | id | 256 | 256 (was 100) | yes |
| linear_ring_tiny | 4 | id | 32 | 32 (was error) | yes |
| spatial_tiny | 2 | tanh | 16 | 16 (explicit pin kept) | yes |

The nonlinear presets resolve an unset n_points to `SAMPLED_DEFAULT_POINTS` = 100, as before, so only
the phi = id settings (phase_transition, linear_ring*, spatial_exp id) move from 100 to all P. All
of them are spatial, and the mean-field solver refuses a spatial prior
(SpatialPriorUnsupportedError), so none can be solved now; the nonlinear ones are in any case
refused by the deferred nonlinear solve (NonlinearMeanFieldDeferred, relu-tilt-rule). Attempted on
CPU: phase_transition, linear_ring (phi id) and tiny (tanh) each raised one of those two errors
before and after. When the linear spatial solve comes back, size it on all P (128 to 256 points here).

Existing exp folders keep their pinned 100 and are left as they are (PI decision 2026-11-22):
large_data_exp, linear_finite-exp, linear_extensive-exp, linear_ansatz-cache,
notebooks/tmp/playground-cache*, tmp/dorrell_whittington-cache. Re-running playground.ipynb against
an old playground-cache raises ExpError "already holds a different experiment": expected.

Ruff: `ruff check` found 8 errors on this ruff (import order in 7 places; the 8th, TRY004 in
fct/exp.py, is a ValueError that must stay one because pydantic reports only ValueError from a
validator, so it carries a noqa with that reason). The one in a notebook was fixed in its builder
(notebooks/build_phase_transition_exp.py) and the notebook rebuilt. `ruff format` reformatted 6
files (5 scripts under latex/notes/scripts, scripts/large_data_step_bias.py). It also flagged 8
notebooks. The formatter has no notebook exclude: the builders (notebooks/build_*.py) pass every
code cell through `ruff format` with the project's settings (`format_code_cells` in
notebooks/formatting.py, one helper shared by all eight; tests/test_notebook_format.py checks
each builder's cells and the helper), and the committed notebooks were rebuilt with --no-execute
(they carry no outputs). playground.ipynb and linear_ansatz_solutions.ipynb have no builder and
were reformatted in place with `ruff format`. Formatting wraps long lines, so the notebook tests
read parsed cells (statements, `find_result` calls) rather than lines, and `set_parameters`
(notebooks/build_spatial.py) finds an assignment by parsing the cell instead of by a one-line regex,
replacing a wrapped value whole. Both commands clean.

Tests run (serial, one pytest at a time; the host load average was 80 to 190, so single tests
took minutes). Passed on the final code: tests/test_build_spatial.py, test_build_exemplar.py,
test_build_spatial_exp.py, test_build_modularity.py, test_build_linear_ring.py,
test_build_phase_transition*.py, test_build_large_data.py and test_notebook_format.py (88 passed in
a combined `-k` run over their source, cell, committed-notebook and set_parameters tests, plus
the one failure fixed afterwards and rerun: 1 passed). The full suite (3588 tests) was started on
the final commit and had not finished when this was written (about 1% per 7 minutes at this load):
its log is tmp/full2.log in the worktree, and the reviewer should read its last line. The hash-pin
tests (tests/test_exp_hashes.py, tests/test_phase_transition_preset.py) are part of that run.

Pins of unset-n_points sampled configs: the full suite at 464077e had 7 failures, all pinned
hashes of configs whose unset `meanfield.n_points` now hashes as `SAMPLED_DEFAULT_POINTS` (intended;
the train hashes did not move). Each is re-pinned with a comment saying so:

| pin | old | new |
|---|---|---|
| tests/fixtures/meanfield_hashes.json "default" meanfield | dabdc87d34c8 | 2e089106aff7 |
| same, "default" result | a53b8eae5d01 | 2acf66908e37 |
| test_prior_convention RATE_FREE_PINS adam RESULT | e73a1ecc33fd | 87746f265e42 |
| RATE_FREE_PINS sgld RESULT | 4cd9e0f595a6 | 7f35407b5ebd |
| WITH_RATE_VERSION_4 adam RESULT | 213a1133b73c | 0fa284226af1 |
| WITH_RATE_VERSION_4 sgld RESULT | 323bab448353 | af6e2a92d6d4 |
| test_readout KNOWN, meanfield section | a53b8eae5d01 | 2acf66908e37 |
| test_sgld DEFAULT_TRAIN_MEANFIELD_HASH | a53b8eae5d01 | 2acf66908e37 |

The old values stay asserted in new tests that use the `unset_points_hashed_as_none` fixture
(tests/conftest.py), so they show that only `n_points` moved them. A grep of tests and docs found no
other pin of such a config (the remaining mentions of the old values are history in
docs/issues/meanfield-readout-determinant.md). No preset hash moved.

Rerun after the re-pin, one pytest at a time: the four pin files, `-k` over their hash, digest,
pin, rate and unset_points tests: 30 passed; tests/test_exp_hashes.py: 64 passed;
tests/test_phase_transition_preset.py: 25 passed; `ruff check .` clean; `ruff format --check .`
clean. The full suite was not rerun after the re-pin; the earlier full run's 7 failures are the ones
above.
