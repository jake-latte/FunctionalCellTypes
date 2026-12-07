---
type: data-science
complexity: complex
status: in review
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# toy.ipynb: a notebook of the PI's toy-model run (toy-exp)

Item toy-notebook of docs/issues/toy-program.md: a notebook that analyses one setting of the
`toy` experiment the PI ran on SLURM (ROOT `toy-exp`, 9 settings: 3 spectra x 3 activation
settings, B = 8 SGLD chains each, 16 chain samples per member from step 2.5e6), against
latex/article/appendix/toy.tex. Settings 0, 1 and 3 hit the walltime and are partial; the PI
resubmits them.

## What was built

- `notebooks/build_toy.py` writes `notebooks/toy.ipynb` (committed without outputs; a sync test
  checks it is the builder's `--no-execute` output). Cells: `ROOT`, `FACETS`, `MEMBER`; the setup
  (chooses the setting); the overview of all 9 settings; the load cell; then one markdown + one
  code cell per section. `--facets JSON` executes another setting without editing the cell.
- `fct/toy_view.py`: the facet selector and the read-only loader (and the overview).
- `fct/toy_stats.py`: the pure analyses (tuning maps, ensemble averages, covariance, Gram average,
  chain measures and drift, chain MIR, T_eff beta, the output map).
- `fct/toy_draw.py`: the figures. `fct/toy_report.py`: each section's text (computed from the
  numbers) and figures.
- `fct/toy_analysis.py`: `check_toy_config` and `toy_run` split out of `load_toy_run`, so a
  `ToyRun` is built from a checkpointed net as well.
- Design: docs/design.md, "toy_view.py, toy_stats.py, toy_report.py and toy.ipynb".

### The facet selector

The two axes are linked (`data.toy_sector_dims+data.toy_sector_radii`,
`net.phi+train.neg_lambda`), so a FACETS key is:
- a short name: `spectrum` ("iso", "two-lambda", "two-d") or `phi` ("id", "relu", "tanh");
- a whole axis, with a whole value (`same_value`);
- one field of a linked axis (`net.phi`, `train.neg_lambda`, `data.toy_sector_dims`, ...).

Names must match exactly. A number given for a numeric field snaps to the field's nearest value
(linear, as `exp_view` snaps facets). Requests on one axis intersect; none left or several left
is a LookupError (e.g. `{"train.neg_lambda": 1e5}` alone leaves id and tanh). Spectrum names come
from a rule, not a table: one sector "iso"; else "<M>-d" if the dims differ, "<M>-lambda" if the
radii differ, "<M>-sector" otherwise. If two values of an axis would share a short name, that
axis is named in full ("phi=id, neg_lambda=0"). An axis left out takes its first value, and the
text says so.

### Done and partial settings

- Done: final.pt and all chain samples.
- Partial (no final.pt): the latest checkpoint (`load_latest_checkpoint`) and the samples written
  so far. The load text says "PARTIAL, step S of N" and that the numbers are provisional; every
  figure title carries "[PARTIAL: step S of N]".
- Missing or stale: a LookupError naming the status (the overview lists them).
- Nothing is written under ROOT: the dataset is read with `load_artefact`, never `get_dataset`
  (which would generate a missing file). A test snapshots the tiny ROOT before and after.

### The ensemble averages

Neurons are not aligned across members: for phi = id the law is invariant under h -> R h (any
rotation of the neurons), and in every setting the order of the neurons is arbitrary. So raw
neuron i is never averaged across members. Instead:
- Tuning: the **aligned profile**. Each neuron is read along its own preferred direction in its
  dominant sector, phi(n_a t + b) against the projection t, averaged over the neurons that prefer
  that sector, then over members (mean ± SE). And the **population map**: the mean rate over all
  of a member's neurons on a sector's disk, which does not depend on the order or the gauge; the
  members share S (one data seed), so it is averaged in the sector basis.
- First layer: the **member-averaged Gram** Q~ = (W S)^T (W S) with its SE, which is invariant
  under h -> R h. U itself is not averaged.

Tuning maps hold every other sector at 0, so they are exact and noise-free. A sector with d > 2
(the 4-d sectors) is sliced through its first two sector-basis axes, and each shown neuron's
in-plane share of its loading is listed.

### MIR

The runs had no monitor. For a setting with two sectors the MIR is computed from every chain
sample and member with the monitor's estimator (`layer_mir_report`: the run's monitor_bins 10,
monitor_shuffles 2 and seed; the factors are the sector-basis latents, the groups the sectors) on
the P = 4096 evaluation set. For iso (one sector, one factor group) the section says why there is
no MIR.

## Tests

- `tests/test_toy_stats.py` (21): synthetic ground truth. A hand-built neuron's map is
  phi(n e . t + b); a 4-d sector's slice and in-plane share; the aligned profile ignores each
  neuron's direction; the population map; neuron order and the representative choice (silent
  neurons never chosen); the covariance is block diagonal in the sector basis with the law's
  eigenvalues; gauge-related members have the same Gram (SE 0); chain measures of a disentangled
  net; the half drift by hand; the chain MIR of pure neurons > 0.9 and of fully mixed ones < 0.3,
  and refused for one sector; T_eff beta for a known msd; the output map.
- `tests/test_toy_view.py` (20): spectrum names; choosing by names, whole values, a snapped
  field, defaults; unknown keys and names, contradictions, ambiguity and repeated names; loading
  a done setting (final.pt, 3 samples, the last sample equal to the end state), a partial one
  (checkpoint at 200, 2 samples, "PARTIAL" text), a missing one (refused); the overview; reading
  writes nothing under ROOT.
- `tests/test_toy_report.py` (16): every section of a done two-sector setting draws; member
  sections; seeds; the partial label in titles; the one-sector messages; overview counts.
- `tests/test_build_toy.py` (8, 4 slow): the source (no outputs, no paths, parameter order),
  `with_facets`/`with_root`, the committed copy equals the builder's output; executions on a done
  two-lambda setting (17 figures), the partial one, iso through the CLI's `--facets`, and a
  MEMBER out of range failing loudly.
- Fixture `toy_tiny_root` (tests/conftest.py): `toy_tiny` with `save_int=100` trained through
  `fct exp run` into the pytest basetemp; settings 0 and 3 done, setting 4 cut at its step-200
  checkpoint.

## Executed on the real ROOT (read-only)

Executed copies (not committed), in `tmp/notebooks_executed/` of the worktree:
- `toy_two-lambda_id_done.ipynb` (setting 3, done; 17 figures);
- `toy_two-lambda_tanh.ipynb` (setting 5, done; 17 figures);
- `toy_two-lambda_id_partial.ipynb` (setting 3 read at its step-3.9e6 checkpoint, 15 samples);
- `toy_iso_id_partial.ipynb` (setting 0, partial at step 2.8e6, 4 samples; the MIR message).
Each takes 20-30 s once imports finish.

ROOT was not written by these runs. During the session the PI's resubmitted SLURM tasks 0, 1 and
3 were running (`squeue`, read-only) and wrote checkpoints, samples and, for setting 3, final.pt
(13:01:24). Every path that changed in ROOT since the session's start marker is a checkpoint,
sample or final.pt of settings 0, 1 or 3 (the job's own files); settings 2 and 4-8 are untouched,
and no new data, cache or analysis file appeared. Within that, the first changes (12:40) predate
any execution, and no file is newer than the start of the last execution. Because the jobs are
running, the partial numbers below are snapshots.

First looks (member mean ± SE over B = 8; not a results note):
- Overview (end states): the fit is 6e-5 to 3e-4 of the signal everywhere. q^1/q^0 at
  two-lambda: id 1.97 ± 0.02, tanh 1.94 ± 0.03 against the predicted 1.99, relu 1.71 ± 0.04. At
  two-d it is 1.18 ± 0.008 (id), 1.15 ± 0.01 (tanh), 1.24 ± 0.02 (relu) against 1.03: the anomaly
  of the tuning persists at 4e6 steps. Off-block mass 0.015-0.026 (id, tanh), 0.05-0.07 (relu).
  Block anisotropy 0.03-0.04 (id, tanh), 0.09-0.12 (relu). Non-negative fraction 0.93-0.94
  (id, tanh); median b / b* 0.60-0.68. For relu the median b / b* is slightly negative
  (-0.02 to -0.05): toy.tex's b* is not what keeps relu rates non-negative.
- Two-lambda, id (done) and tanh (done):
  - Mixing summary 0.236 ± 0.006 (id) and 0.233 ± 0.005 (tanh). The chain drift (second half
    minus first half of the 16 samples, SE over members) is -0.0014 ± 0.0041 (id) and
    -0.0030 ± 0.0029 (tanh): **no drift is resolved over steps 2.5e6-4e6, so the mixing has
    plateaued at about 0.23 within about 0.005**, not at 0. The exponential fit of the
    1e6-step tuning run extrapolated 0.266 ± 0.008 (id) and 0.240 ± 0.014 (tanh); id sits
    about 0.03 below its extrapolation. q^1/q^0 and the off-block mass show no drift (within
    1.5 SE). The non-negative fraction of id still rises slightly, +0.00052 ± 0.00020 (2.6 SE,
    from 0.9332 to 0.9337); tanh's does not (+0.000002 ± 0.00025).
  - MIR (computed from the samples): corrected 0.893 ± 0.008 (id) and 0.957 ± 0.006 (tanh),
    chance 0.06. The MIR is much closer to 1 than the norm-based mixing suggests (the two
    weight neurons differently), and id sits clearly below tanh although their mixing is equal.
  - Neuron allocation differs: id has 33.8 ± 1 and 30.2 ± 1 neurons preferring sectors 0 and 1,
    tanh 41 ± 0.6 and 23 ± 0.6, with nearly the same q^.
  - Seeds: between - null is -0.002 to -0.011 (no shared orientation). Self-rotation against
    the gauge reference has **opposite signs for id and tanh**: id is below it (end state
    -0.030 ± 0.015 and -0.081 ± 0.027 in sectors 0 and 1, 1/8 and 3/8 members below ref - 2 sd;
    chain-mean -0.031 ± 0.017 and -0.066 ± 0.017), a hint of an arrangement in the small
    sector at about 4 SE; tanh is above it (+0.077 ± 0.008 and +0.024 ± 0.018; chain-mean
    +0.079 ± 0.006), i.e. more evenly spread than a gauge-random set. The reference also
    changes the per-neuron weights (it spreads a sector's loading over all N neurons), and the
    allocation above differs between id and tanh, so this needs a check before any reading.
  - Positivity: non-negative fraction 0.933 ± 0.001 (id), 0.929 ± 0.001 (tanh); b / b* 0.67-0.68,
    b / b^emp 0.70; the aligned profile is negative (-0.04 to -0.08) at the far edge of the
    support. T_eff beta 1.01-1.02. End-to-end map: ||A - M|| / ||M|| = 0.009-0.010.
- Iso, id (partial at 2.8e6): no MIR (one sector), as stated in the notebook. Anisotropy 0.03,
  non-negative fraction 0.94, between - null +0.012 ± 0.004, self - reference +0.012 ± 0.013.

## Open

- The opposite signs of self - reference for id and tanh at two-lambda (above). Before reading
  them as arrangements: compare with a reference that keeps each neuron's weight (rotate only
  within the neurons that prefer the sector), and look at the per-member values and the polar
  plots in the executed copies.
- Why tanh allocates 41 / 23 neurons to the two sectors and id about 34 / 30, at the same q^.
- The mixing plateau at about 0.23 (id, tanh) is resolved by the chain; why it is not 0 is still
  open (the positivity is soft: 6-7% of rates negative, b about 0.67 b*).
- The MIR of id (0.89) is below tanh's (0.96) at equal mixing; not looked into.
- In the id loss curves (log steps) bias_l2 still falls slowly after 1e5 steps (member mean
  about 8 at 1e5, about 6 at 4e6) and wanders per member, while the other parts are flat: a
  slow direction in the biases, read off the figure only.
- Settings 0 and 1 were still running (iso, id and relu), so their overview rows are provisional;
  the notebook reads them as they are when executed.
- The executed copies hold numbers that differ slightly from the overview shown in an earlier
  execution (settings 0, 1, 3 moved on while the session ran).
