---
type: data-science
complexity: complex
status: done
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
- Missing, stale or extension pending: `NoWeightsError` (a LookupError) naming the status (the
  overview lists them). A partial status with a final.pt beside it is asked again once (a
  job may finish between the reads). The chain stops at the step of the weights read.
- Nothing is written under ROOT: the dataset is read with `load_artefact`, never `get_dataset`
  (which would generate a missing file). A test snapshots the tiny ROOT before and after.

### The ensemble averages

Neurons are not aligned across members: the order of the neurons is arbitrary in every setting,
so raw neuron i is never averaged across members. (With neg_lambda > 0 the phi = id law is not
invariant under h -> R h: the negativity penalty picks the neurons' basis.) Instead:
- Tuning: the **aligned profile**. Each neuron is read along its own preferred direction in its
  dominant sector, phi(n_a t + b) against the projection t, averaged over the neurons that prefer
  that sector, then over members (mean ± SE). And the **population map**: the mean rate over all
  of a member's neurons on a sector's disk. It does not depend on the neurons' order, but it does
  depend on their basis; for phi = id it is affine in z (the mean loading and mean bias only).
  The members share S (one data seed), so it is averaged in the sector basis.
- First layer: the **member-averaged Gram** Q~ = (W S)^T (W S) with its SE, which does not depend
  on the neurons' order or basis. U itself is not averaged.
- How the neurons divide among the sectors depends on the criterion, so three are shown: the
  argmax count, the count of nearly pure neurons (m < 0.1), and the energy participation ratio
  (sum_i n_a,i^2)^2 / sum_i n_a,i^4.

Tuning maps hold every other sector at 0, so they are exact and noise-free. A sector with d > 2
(the 4-d sectors) is sliced through its first two sector-basis axes, and each shown neuron's
in-plane share of its loading is listed.

### Seed references

A member's self-rotation (its loading similarity with itself rotated within a sector) is below 1
for any finite set of directions, by an amount set as much by the weights n_a,i^2 as by the
directions. It is read against references with the member's own weights (`toy_stats.seed_summary`):
- **Gram-matched** (the default): the weights on iid uniform directions, mapped linearly so that
  the block's Gram is the member's;
- **weights only**: the same without the Gram match;
- **gauge** (`gauge_reference`, Q W with Q Haar in O(N)), shown for comparison only: it spreads a
  sector's loading over all N neurons (participation ratio about 34-35), so it changes the
  weights as well as the directions.

Tested on synthetic cases: the block self-rotation equals the rotation null's diagonal; the
Gram-matched block has the member's Gram exactly and the weights-only one its weights; members
drawn from the reference law sit at their reference; an even ring sits above it and four tight
clusters below.

### MIR

The runs had no monitor. For a setting with two sectors the MIR is computed from every chain
sample and member with the monitor's estimator (`layer_mir_report`: the run's monitor_bins 10,
monitor_shuffles 2 and seed; the factors are the sector-basis latents, the groups the sectors) on
the P = 4096 evaluation set. For iso (one sector, one factor group) the section says why there is
no MIR.

## Tests

- `tests/test_toy_stats.py` (30): synthetic ground truth. A hand-built neuron's map is
  phi(n e . t + b); a 4-d sector's slice and in-plane share; the aligned profile ignores each
  neuron's direction; the population map; neuron order and the representative choice (silent
  neurons never chosen); the covariance is block diagonal in the sector basis with the law's
  eigenvalues; members related by a rotation of the neurons have the same Gram (SE 0); chain measures of a disentangled
  net; the half drift by hand; the chain MIR of pure neurons > 0.9 and of fully mixed ones < 0.3,
  and refused for one sector; T_eff beta for a known msd; the output map.
- `tests/test_toy_view.py` (23): spectrum names; choosing by names, whole values, a snapped
  field, defaults; unknown keys and names, contradictions, ambiguity and repeated names; loading
  a done setting (final.pt, 3 samples, the last sample equal to the end state), a partial one
  (checkpoint at 200, 2 samples, "PARTIAL" text), a missing one (refused); the overview; reading
  writes nothing under ROOT.
- `tests/test_toy_report.py` (18): every section of a done two-sector setting draws; member
  sections; seeds; the partial label in titles; the one-sector messages; overview counts.
- `tests/test_build_toy.py` (8, 4 slow): the source (no outputs, no paths, parameter order),
  `with_facets`/`with_root`, the committed copy equals the builder's output; executions on a done
  two-lambda setting (17 figures), the partial one, iso through the CLI's `--facets`, and a
  MEMBER out of range failing loudly.
- Fixture `toy_tiny_root` (tests/conftest.py): `toy_tiny` with `save_int=100` trained through
  `fct exp run` into the pytest basetemp; settings 0 and 3 done, setting 4 cut at its step-200
  checkpoint.

## Executed on the real ROOT (read-only)

Second execution, after the review fixes (code at 4693270). Executed copies (not committed), in
`tmp/notebooks_executed/` of the worktree:
- `toy_two-lambda_id.ipynb` (setting 3, done; 17 figures);
- `toy_two-lambda_tanh.ipynb` (setting 5, done; 17 figures);
- `toy_iso_id_partial.ipynb` (setting 0, partial at step 3.4e6, 10 samples; the MIR message).
Each takes about 30 s once imports finish.

ROOT: settings 0 and 1 were still running (the PI's resubmitted SLURM tasks, `squeue` read-only,
both at step 3.4e6); settings 2-8 are done. A full listing (path, size, mtime) taken before the
executions equals the one taken after, and no path is newer than the marker set just before them:
the runs wrote nothing. (In the first execution, earlier in the session, the running jobs wrote
checkpoints, samples and setting 3's final.pt; all of those were the jobs' own files.)

First looks (member mean ± SE over B = 8; not a results note):
- Overview (end states): the fit is 6e-5 to 3e-4 of the signal everywhere. q^1/q^0 at
  two-lambda: id 1.97 ± 0.02, tanh 1.94 ± 0.03 against the predicted 1.99, relu 1.71 ± 0.04. At
  two-d it is 1.18 ± 0.008 (id), 1.15 ± 0.01 (tanh), 1.24 ± 0.02 (relu) against 1.03. Off-block
  mass 0.015-0.026 (id, tanh), 0.05-0.07 (relu). Block anisotropy 0.03-0.04 (id, tanh),
  0.09-0.11 (relu). Non-negative fraction 0.93-0.94 (id, tanh); median b / b* 0.60-0.68. For relu
  the median b / b* is slightly negative (-0.02 to -0.05).
- Two-lambda, id (done) and tanh (done):
  - Mixing summary 0.236 ± 0.006 (id) and 0.233 ± 0.005 (tanh). Over the 16 samples (steps
    2.5e6-4e6) the second half minus the first is -0.0014 ± 0.0041 (id, mean / SE -0.34) and
    -0.0030 ± 0.0029 (tanh, -1.05), within the 95% Student-t bound of 2.36 (7 dof): no drift is
    resolved, and the mixing sits at about 0.23, not at 0. Of the four drift rows per setting,
    one is beyond the bound: id's non-negative fraction, +0.00052 ± 0.00020 (+2.57), from 0.9332
    to 0.9337. The others: q^1/q^0 -0.23 and +0.23, off-block mass -1.38 and -1.51 (mean / SE,
    id and tanh).
  - MIR (computed from the samples): corrected 0.893 ± 0.008 (id) and 0.957 ± 0.006 (tanh),
    chance 0.06.
  - Allocation, sectors 0 and 1: argmax counts id 33.8 / 30.2, tanh 41 / 23; nearly pure
    (m < 0.1) id 1.6 / 6.6, tanh 1.9 / 9.1; participation ratio id 21.1 ± 0.8 / 17.3 ± 1.2, tanh
    36.4 ± 0.5 / 19.9 ± 0.6. Most neurons are mixed, so the argmax split is not an allocation of
    pure neurons; by the participation ratio tanh spreads sector 0's loading over more neurons
    than id does.
  - Seeds: between - null is -0.002 to -0.011 (no shared orientation). Self - Gram-matched
    reference, end state: id +0.039 ± 0.013 and +0.014 ± 0.032 (sectors 0, 1); tanh +0.069 ±
    0.009 and +0.091 ± 0.023; no member below its reference - 2 sd. Chain means: id +0.039 ±
    0.012 and +0.029 ± 0.017, tanh +0.071 ± 0.007 and +0.088 ± 0.013. So neither shows an
    arrangement at the kernel's scale; tanh's directions (and id's in sector 0) are spread more
    evenly than independent ones. These agree with the reviewer's independent numbers (id +0.026
    ± 0.009 / +0.004 ± 0.024, tanh +0.065 ± 0.008 / +0.089 ± 0.021) within the Monte Carlo
    error of the references (20 draws). The gauge reference, which changes the weights, gives id
    -0.030 / -0.081 and tanh +0.077 / +0.024: the sign difference of the first execution came
    from it.
  - Positivity: non-negative fraction 0.933 ± 0.001 (id), 0.929 ± 0.001 (tanh); b / b* 0.67-0.68,
    b / b^emp 0.70; the aligned profile is negative (-0.04 to -0.08) at the far edge of the
    support. tanh's mean |tanh(h) - h| / mean |h| on the evaluation set is 0.047. T_eff beta
    1.01-1.02. End-to-end map: ||A - M|| / ||M|| = 0.009-0.010.
- Iso, id (partial at 3.4e6, 10 samples): no MIR (one sector), as the notebook says. Anisotropy
  0.035, non-negative fraction 0.94, between - null +0.011 ± 0.004, self - matched
  +0.003 ± 0.010.

## Open

- The mixing plateau at about 0.23 (id, tanh) is resolved by the chain; why it is not 0 is still
  open (the positivity is soft: 6-7% of rates negative, b about 0.67 b*).
- The MIR of id (0.89) is below tanh's (0.96) at about the same mixing; not looked into.
- tanh's participation ratio in sector 0 (36) is well above id's (21) at nearly the same q^; not
  looked into.
- In the id loss curves (log steps) bias_l2 still falls slowly after 1e5 steps (member mean
  about 8 at 1e5, about 6 at 4e6) and wanders per member, while the other parts are flat: a
  slow direction in the biases, read off the figure only.
- Settings 0 and 1 were still running, so their overview rows are provisional; the notebook
  reads them as they are when executed.

## Review round 1 (FIX FIRST), fixed

1. Seeds: the Gram-matched and weights-only references (above); the "opposite signs" reading is
   withdrawn.
2. The claims that the id law is invariant under h -> R h at neg_lambda > 0, and that the
   population map is gauge-invariant, are corrected in the notebook text, the module docstring,
   design.md and this file; a test checks the id texts.
3. Allocation: argmax, nearly pure and participation ratio, with text that does not overclaim.
4. Races: a partial status with a final.pt is asked again inside the reader, else refused as an
   extension pending (`NoWeightsError`, whose status the overview uses); the chain stops at the
   step of the weights (`read_chain(..., up_to)`, later samples counted in `left_out`); tests
   for the retry, the refusal and the cap.
5. The monitor, online-learning and kernel-width text come from the config and constants; the
   tanh note reports the computed nonlinearity; no references to earlier tuning runs.
6. Drift: |mean / SE| against the Student-t quantile with B - 1 dof, no row singled out.
7. The overview counts every status (stale included); the builder CLI defaults ROOT like the
   notebook (tested through $FCT_EXP_ROOT).
8. `setting_overview`, `seed_summary`, `sector_allocation` and `ensemble_tuning` are in toy_stats,
   with unit tests.

## Merge (2026-12-07)
Review: fix first (the seed gauge reference was an artefact; wrong gauge claims; allocation criterion; races; hand-typed
text), fixed; confirmation review: merge (the Gram-matched reference reproduced at 400 rotations / 60 draws). Worker full
suite at 4693270: 4440 passed. Fast-forwarded to main. Settings 0 and 1 of toy-exp were still running at merge.
