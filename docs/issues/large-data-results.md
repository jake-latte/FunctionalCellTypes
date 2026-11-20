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
- `scripts/large_data_compare.py` and `scripts/large_data_step_bias.py` import
  `large_data_theory` from `scripts/` by `sys.path` as well; the same move into `fct` removes
  that.

## Review record

- **Round 1 (fresh review): fix then merge.** The theory was verified independently
  (`exponent_latent` at c^2 = D equals `exponent_kernel` at sqrt(D) U to 1e-15), the SEs over
  chain means, the thresholds and the T1000 caches checked. Fixes required: the Euler-bias
  attribution of the N = 1024 mse excess was unsupported (Phi argues against a uniform
  temperature shift); duplicated Phi observables and the "15 observables / 75 comparisons"
  count; the shrinkage was theory output called fitted; the "+7 to +84 SE" was conditional on
  the held-out points; tests for the c^2 density, the readout Euler excess, the crossing, the
  chain statistic and the comparison; a root-finder for the crossings (44.4, not "about 45");
  the variance-term label; quoted numbers to be marked as quoted; the posterior-mean theory SE;
  the chain-mean cache key; main() and the `chk` import; the P-independence of the mse; the
  `fct/tasks.py` reference.
- **Fix round 1.** All done (branch `large-data-results-2`). The discriminating step test was
  run locally into the worktree's tmp/ (N = 1024 at half the step; N = 64 at N = 1024's step;
  N = 1024 at beta = 15 at two steps). At beta = 10 the mse excess halves with the step
  (ratio 0.51 +- 0.07; Richardson extrapolation +0.1 SE from theory), is the same per unit step
  at N = 64 and N = 1024, and does not move Phi; the N = 1024 posterior-mean and shrinkage
  disagreements vanish at half the step. At beta = 15 it is smaller and falls at least as fast
  as h (ratio 0.32 +- 0.09). Recommendation in the report: lr = 1.25e-5 at N = 1024, a fixed
  step h = N lr = 0.0128 at every N (bias <= 0.0001, under one SE, at beta = 15). The sample
  stores of the step-test runs were deleted after their comparisons were saved. Status stays
  `in review` for a fresh reviewer.
