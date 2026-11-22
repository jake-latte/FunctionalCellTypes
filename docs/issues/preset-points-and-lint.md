---
type: infrastructure
complexity: simple
status: in progress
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

(filled in as the work lands)
