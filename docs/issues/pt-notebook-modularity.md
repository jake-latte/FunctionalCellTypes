---
type: infrastructure
complexity: simple
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Rebuild the phase-transition notebook for the modularity_pt experiment

The phase-transition notebook (`notebooks/build_phase_transition.py` ->
`notebooks/phase_transition.ipynb`) viewed a `lambda_exp` experiment, faceted by
depth L and activation phi. The PI wants it to work on `tmp/modularity_pt`: 180
settings, axes `net.phi` x `spatial.hidden.kernel.length_scale` x
`train.weight_lambda` x `train.rate_lambda` (rate_lambda includes 0), L = 1
fixed, every setting an ensemble of B = 8 (`EnsembleMLP`) with a 1-d grid
spatial prior.

## Criteria

- The notebook reads its axes from exp.json: heat-maps over (weight_lambda,
  rate_lambda), one per combination of the remaining axes (the facets: L and phi
  for lambda_exp; phi and length_scale for modularity_pt). One builder serves both.
- An ensemble is summarised by the mean over its members, with the standard
  error (std / sqrt(B)) written in each heat-map cell and every member drawn
  as a dot in the scatter (the mean as a diamond). The single-setting section
  takes a `MEMBER` index and says which member it shows, with the spread of the
  final MIR over all members.
- lambda_exp still works (its tests pass, adapted only where the selector
  changed: `L`/`PHI` became the `FACETS` dict).
- Runs that look stale only because hashes moved since training are not
  re-trained: they load for viewing with a note. (Not needed: see below.)
- Tests first: the view functions on a tiny synthetic ensemble experiment with a
  length_scale axis and B = 2; the builder test checks the committed notebook is
  in sync; the notebook executes end to end on a tiny trained ensemble experiment
  and on `tmp/modularity_pt` (read-only).

## Compatibility fixes

- `fct.report.load_results` required the axes `net.L, net.phi, train.rate_lambda`
  and refused ensembles. It now takes `required_axes` (default unchanged, so the
  modularity notebook is unaffected) and `member`; an ensemble needs an explicit
  member (`select_member`, unchanged: ValueError without, IndexError out of
  range). `SettingResult.members` holds the whole ensemble's history beside the
  selected member's own `history`; it is None for a single network.
  `exp_view.load_exp_results` requires only the two lambda axes.
- `exp_view` was hard-wired to the axes (L, phi, lambda_r, lambda_w).
  `choose_setting(results, facets, lambda_r, lambda_w)` takes any facet axes
  (numbers snapped linearly, names exact, an omitted axis taken at its first value and
  said so); `exp_selection`, `matrix_items` and `ratio_items` take a facet dict;
  the layer count comes from the histories (checked against `net.L` when that is a
  facet axis).
- Monitor histories of an ensemble are (calls, B, layers); `exp_view` takes the
  last call per member and averages over members.
- rate_lambda = 0 is an axis value: `snap_to_axis` matches a requested 0 to a 0
  candidate only and snaps a positive request among the positive candidates;
  `draw.plot_mir_matrix` / `fig_mir_matrix` accept 0 (`allow_zero`, label "0");
  the scatter against lambda_r / lambda_w leaves a network with lambda_r = 0 out and
  says how many.
- `tuning_items` and `load_setting_data` take a member.
- No staleness or hashing problem: `setting_status` reports all 180 settings of
  `tmp/modularity_pt` as done under the current code, so no hash moved since they
  were trained and no "older code version" note was needed or added.

## What was run

- `tests/test_exp_view.py` (adapted to facet dicts), `tests/test_exp_view_ensemble.py`
  (new, synthetic ensemble results with a length_scale axis, and a real tiny
  trained ensemble), `tests/test_build_phase_transition.py` (lambda_exp kept,
  ensemble execution added), `tests/test_draw.py`.
- `python notebooks/build_phase_transition.py --no-execute` rebuilds the source.
- `python notebooks/build_phase_transition.py ROOT --out
  tmp/phase_transition_modularity_pt.ipynb` against `tmp/modularity_pt`: all 180
  settings loaded (180 done, none stale, none missing), the notebook ran with no
  error and 6 figures (3 for the chosen setting, tuning, heat-map, scatter); 3 min
  52 s on a cold file cache, 39 s warm, on a loaded host. Nothing under ROOT was
  written (`find ROOT -newer marker` is empty after the run).
- `ruff check` and `ruff format --check`: clean. Full suite, serially, to
  `tmp/full.log`: 3992 passed, 1 failed (`test_exp_view_refuses_an_ensemble`: the
  new `member` argument of `load_setting_data` defaulted to 0, so an ensemble no
  longer refused). `member` now defaults to None, which keeps the refusal; a
  regression test covers `tuning_items`. The failing file and the touched files
  pass after the fix (71 tests); the 3 h suite was not rerun in full.

## Open

- `fct/presets/modularity_phase_transition.json` is uncommitted in the PI's tree;
  whether to commit it is the PI's decision.
- Review round 1 fixes: `SettingResult.member` records the member a result was
  loaded for, and `member_items`, `tuning_items` and `load_setting_data` read it from
  there (no second `MEMBER`); a setting whose ensemble extension is pending
  (`SettingResult.extension`) is a blank cell labelled "extension pending: b0 of B
  members", counted apart from "not run" and "unusable", and tuning it raises.
- Known limits, left as they are: one NaN member makes the mean of its setting NaN
  and blanks that cell; `MEMBER` is a notebook variable only, with no CLI option, and
  changing it needs the load cell rerun.
- Re-executed against `tmp/modularity_pt` (read only, `find -newer` empty): no error,
  6 figures, 45 s. Targeted tests: 170 + 44 passed; no full suite.

## Merge (2026-12-04)
Review: fix first (the member recorded on SettingResult, and pending-extension settings), then a confirmation review: merge.
MED-2 was checked on a real half-trained extension. main (toy items) was merged in. PM full suite at 2c55ca2: 4085 passed.
Fast-forwarded to main. Left as notes: loading at a MEMBER that a pending setting lacks fails the whole load, and
a pending setting's member heading does not say "extension pending".
