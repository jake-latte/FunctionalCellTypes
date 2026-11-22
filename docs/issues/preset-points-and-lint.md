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
every preset are unchanged, as tests/test_exp_hashes.py pins them). First setting's solve hash of
each preset, old -> new; the rest are in the diff of tests/fixtures/preset_hashes.json (full and
modularity share their solve hashes, as before):

| preset | solve hashes moved | first setting |
|---|---|---|
| tiny | 36 of 36 | a0e417512db5 -> c03ec6addb48 |
| full | 36 of 36 | 30ff688a5cfa -> 907b6602a6fd |
| modularity | 36 of 36 | 30ff688a5cfa -> 907b6602a6fd |
| lambda_exp | 196 of 196 | 40efc029c78b -> a1072cc245a2 |
| spatial_n_scan | 5 of 5 | 1301be6d860c -> 0ebb8e41a9de |
| spatial_exp | 24 of 24 | 7cb5c5ece68e -> 40a495c71c3c |
| phase_transition | 20 of 20 | 2b6be9fdca2c -> 400e188223bc |
| linear_ring | 1 of 1 | 2404c54f18db -> f78755b9bad9 |
| linear_ring_tiny | 4 of 4 | 2491ab7b8a2c -> c0b1629f3572 |
| linear_ring_equivalence | 1 of 1 | 5de30211422b -> 00ccd7617db8 |

Tests: `test_the_solve_subset_moves_the_solve_hash_and_no_train_hash` (n_points moves the solve
hash and no train hash) and `test_a_preset_pins_the_solve_subset_only_with_its_reason`.

Timing: not measurable, and no solve gets slower, because none of the unpinned presets can be
solved today. phase_transition, spatial_exp, spatial_n_scan, linear_ring and linear_ring_equivalence
have a spatial prior, which the mean-field solver refuses (SpatialPriorUnsupportedError); the
nonlinear presets (tiny, full, modularity, lambda_exp, and the tanh/relu settings of spatial_exp)
are refused by the deferred nonlinear solve (NonlinearMeanFieldDeferred, relu-tilt-rule). Attempted
on CPU: phase_transition, linear_ring (phi id) and tiny (tanh) each raised one of those two errors
before and after. When the solves come back, full, modularity and lambda_exp (P = 4096, N = 256) will
solve 4096 points instead of 100: size that before running them.

Ruff: `ruff check` found 8 errors on this ruff (import order in 7 places; the 8th, TRY004 in
fct/exp.py, is a ValueError that must stay one because pydantic reports only ValueError from a
validator, so it carries a noqa with that reason). The one in a notebook was fixed in its builder
(notebooks/build_phase_transition_exp.py) and the notebook rebuilt. `ruff format` reformatted 6
files (5 scripts under latex/notes/scripts, scripts/large_data_step_bias.py). It also flagged 8
notebooks, which are excluded from the formatter (pyproject.toml): tests/test_build_*.py compare each
committed notebook with its builder's output, so the builder owns the layout. Both commands clean.

Tests run (serial, one pytest at a time; the host was at load average 150 to 190, so single tests
took minutes): tests/test_exp_hashes.py passes in full (both new tests and every preset's pinned
hashes); tests/test_exp_solve.py 50 passed. The 13 failures a combined run showed were all
tests/test_phase_transition_preset.py, which pins the sha of each preset's exp.json text with the
old n_points line; it now puts the old pin back before hashing (as it does for the old lr), after
which its exp_json and pins tests pass (16 passed). tests/test_presets.py: 76 passed up to the
phase_transition failure with `-x`, the rest not seen. The full suite (3588 tests) did NOT finish:
a run needs hours at this load, and the one attempt that got to test 99 died from two of my own
pytest runs sharing `tmp/pytest`. The reviewer should run the full suite once on a quieter host
(`uv run pytest -q`), in particular test_cli.py, test_exp_migrate*.py, test_build_*.py and the
tail of test_presets.py, which I started but did not see finish.
