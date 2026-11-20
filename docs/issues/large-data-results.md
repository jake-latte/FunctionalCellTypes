---
type: data-science
complexity: simple
status: in review
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Evaluate the large_data SLURM run

The PI's run of the `large_data` preset (SLURM array 4187757, ROOT
`/ceph/scratch/jlaherty/Projects/FunctionalCellTypes/large_data_exp`, N = 64..1024) is analysed
here once every setting is done. The machinery already exists: `fct.large_data_view`,
`fct.large_data_plots`, `notebooks/build_large_data.py`, and the saddle-point note
`latex/notes/large_data_saddle_point.tex`. This item runs it and judges what it shows. It does
not build new machinery.

## Steps
- Check `jobs/large_data.sh ROOT --status`: all 5 settings done, none stale. Read the SLURM logs
  for warnings (the run-start lr check, NaNs, TF32).
- Execute the notebook: `python notebooks/build_large_data.py ROOT --set 'DEVICE="cuda"'`. The
  output goes to the worktree's tmp/. Never write into ROOT, apart from caches the view layer
  writes there by design (say which ones).
- Judge against the theory and the earlier local run:
  - samples beat the per-output training-mean baseline on held-out data at every N;
  - the Phi summaries against N agree with the saddle-point predictions within MC error, with
    the expected Euler bias of about 5-6% at N = 1024 (lr 1e-4);
  - mixing: split-R-hat, ESS / tau_int, the energy test, cross-chain correlation and init
    forgetting at each N, with the known small-N warnings;
  - the float32 run shows nothing pathological.
- Write `docs/results/large_data_2026-11.md`: what was run (preset hash, commit, ROOT), the
  numbers per N, the verdict on each check above, the figures that matter (paths under the
  worktree's tmp/, or a few PNGs committed under `docs/results/figures/`), and the open
  questions. Lead with a short verdict: does the large-data limit behave as the theory says, and
  is this regime fit to be the "extensive" sub-experiment of `todo.md`?

## Acceptance criteria
- Every number in the results file comes from the executed notebook or a script committed under
  `notebooks/` or `scripts/`. None is typed in by hand.
- Every disagreement with theory is stated with its size in MC-error units and a candidate
  cause. None is smoothed over.
- A fresh reviewer checks the report against the executed notebook.

## Follow-up (not in this item)
- `scripts/large_data_theory.py` reaches into `latex/notes/scripts/check_large_data_saddle_point.py`
  through `sys.path` for `solve_saddle`, `exponent_latent`, `latent_moments` and `preset`. Move
  those shared functions into `fct` (e.g. `fct/large_data_theory.py`) so the note's check script,
  this item's scripts and a future notebook theory line import one tested copy. The `mse_formula`
  of the check script also needs the readout gain c^2 in its variance term.
