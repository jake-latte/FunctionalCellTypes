---
type: data-science
complexity: complex
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# linear_variants view and notebook

Item 5 of `linear-variants-program` (plan confirmed by the PI). `fct/linear_variants_view.py`
reuses fct.tuning, fct.modularity (MI and overlaps), fct.large_data_view (losses, samples),
fct.meanfield and fct.ansatz_meanfield. `notebooks/build_linear_variants.py` writes
`linear_variants.ipynb` with sections 1-6 (from todo.md) for each (task, sub-experiment), the
sub-experiments being the finite and extensive regimes. Validated first on synthetic or
tiny-trained ensembles with known answers: for task (i) the commutator = 0 and ansatz = general.
For centred isotropic tasks the per-mode labels of a near-degenerate span are seed-specific
(`Prediction.min_rel_gap`: median 3.5%, first percentile 0.47% at P = 256, K = 3), so the view
compares pooled spans, not labelled modes, across seeds; and `fct.linear_ring.latent_angles`
(modes u_2, u_3 of a K = 3 frame) assumes a mean direction as mode 1, which centred data lack
(angle_marks refuses centred data).

View note: the presets use linked axes (`"net.N+train.lr"`, and a five-field task axis), so
`setting.axes["net.N"]` does not exist. Read N, the task's teacher, scale, centring and widths
from `setting_config(exp, setting)`, never from the axis key.

Mean-field comparison: every solve includes the readout gain and the determinant term and uses
all P points; on the extensive presets γ = D/N = 1: check whether the exact solve converges there
and report loudly if not.

Data (the PI's SLURM runs, read-only except the view's analysis cache):
ROOT_F = `/ceph/scratch/jlaherty/Projects/FunctionalCellTypes/linear_finite-exp`,
ROOT_E = `/ceph/scratch/jlaherty/Projects/FunctionalCellTypes/linear_extensive-exp`.

## Acceptance criteria
- [x] Known-answer tests on synthetic and tiny ensembles (the tiny presets are trained by the
  test session, and were trained in tmp/ for exploration, not committed).
- [x] The builder runs end to end on both real ROOTs.
- [x] The executed notebooks are committed (size below).
- [x] A short results report, `docs/results/linear_variants_2026-11.md`, every number traceable
  to a notebook cell or the committed CSVs.
- [x] design.md section; full suite green; ruff adds no errors.

## What was built
- `fct/linear_variants_view.py` (no plotting). Every sample is reduced to its hidden features
  F and outputs G on the r = rank X right singular directions of the training inputs (the
  "data frame"). For a linear, bias-free net on a linear teacher this is exact: the kernel on the
  training points is U (S F Fᵀ S / N) Uᵀ, and the outputs on any teacher input x are x V G.
  Linearity is checked on the first sample. The reduction is cached in
  SETTING/analysis/linear_variants.pt, the only file the view writes into a ROOT.
  - Section 1: per-sample mse, the posterior mean's mse debiased for the finite chains
    (jackknife SE over chains), "solved" = posterior mean below the training-mean baseline.
  - Section 2: the units' latent directions (a linear unit's whole tuning) and axis alignment,
    the MIR report, raw MI, the rate and MI overlaps and their block contrast by preferred
    latent. Every measure is taken at the last sample and at each chain's initial state, a
    prior draw.
  - Section 3: the kernels, their spectra, the eigenvectors' latent loadings, and the chains'
    eigenvectors against the mean field's, labelled and pooled over spans of near-degenerate
    eigenvalues.
  - Section 4: the commutator (via `fct.large_data.data_spectra`).
  - Section 5: `fct.ansatz_meanfield.compare_bases` on `config_linear_problem`, against the
    samples (raw, noise and debiased Frobenius distance, on the learned scale, traces per span,
    outputs).
  - Section 6: the ansatz distances, and the samples' distance from each ansatz.
- `fct/linear_variants_plots.py` (figures and markdown tables), `notebooks/build_linear_variants.py`
  (source `notebooks/linear_variants.ipynb`), `scripts/linear_variants_summary.py` (CSV).
- `fct.large_data_view`: `experiment_settings` (any experiment), `baseline_of`, and public names
  `data_of`, `curves_of`, `initial_net`, `sample_nets`, `cached` for the readers the two views
  share.

## Departures and findings
- **The ROOTs' exp.json records `meanfield.n_points = 100`.** They were initialised before the
  exact solve took all P points by default (`meanfield-readout-determinant`). That is the only
  difference from the current presets: every train hash matches. `setting_meanfield` clears
  n_points, so every solve is on all P points as the PI decided. A test covers it.
- **Convergence at γ = 1 (extensive presets): every solve converged.** The presets have L = 1,
  and α = 8.5 to 137 is not small next to Φ, so the known slow regime (γ ≈ 1, α ≪ Φ, L ≥ 2)
  does not apply. In the extensive regime the general solve took 11 to 18 sweeps and each
  ansatz 11 to 19; in the finite regime the general solve took 29 to 100 and each ansatz 29 to
  105. The Y = 0 reference converged every time (cell-007 of each notebook). A solve that did
  not converge would stop the notebook with the solver's error.
- **The shuffle chance level is the wrong reference for a linear network's MIR.** Random linear
  mixtures of three latents score a corrected MIR of 0.60 ± 0.02 at the notebook's 2048
  held-out points and 10 bins (`test_random_linear_mixtures_of_three_isotropic_latents_score_a_corrected_mir_near_0_6`;
  about 0.77 at 256 points), because a unit's MI is dominated by its largest component. The
  chance level is about 0.07. The notebook compares with the prior's units instead.
- The commutator recorded with the mean field is that of XXᵀ and YYᵀ, pinned to
  `data_spectra`'s by a test (an earlier draft took it of Φ0Φ0ᵀ, which squares XXᵀ).
- Executed notebook sizes, at `figure.dpi` 72: finite 3.5 MB, extensive 4.3 MB. Both executed
  notebooks record the ROOT path in their parameter cell.

## Record

### Implementation (worker, 2026-11-21)
Branch `linear-variants-view` from main 20f6fb3. Commits: the view with its tests (60f0354);
the notebook, plots and composer (718bf00); the commutator fix, the samples-against-ansatz
comparison, the summary script and design.md (236fb5a); then the executed notebooks, CSVs, the
report and this record.

Tests: `tests/test_linear_variants_view.py` (39), `tests/test_linear_variants_plots.py` (3),
`tests/test_build_linear_variants.py` (3, one slow: it executes the notebook on the tiny finite
run). Full suite at 236fb5a (CPU, OMP_NUM_THREADS=4, slow tests included): 3615 passed in 12 min.
The later commits add only the executed notebooks, CSVs and docs. ruff check fct tests notebooks:
the three pre-existing errors only (fct/exp.py TRY004, two I001); ruff format --check fct tests:
clean.

Analysis caches written into the ROOTs, one file per setting and nothing else:
`linear_teacher/s00NN_*/analysis/linear_variants.pt` (12 in ROOT_F, 15 in ROOT_E). A
listing of every file with its size and mtime before the first run and after the last
(`tmp/root_before_*.txt`, `tmp/root_after_*.txt` of the worktree, not committed) differs by
exactly those 27 added files; nothing in the ROOTs was modified. They total 122 MB.

### Review round 1, first session (worker, 2026-11-22) — stopped at the PI's request
Branch `linear-variants-view-2` from 2b2da5c (head of `linear-variants-view`). Code commit
4985c76; this record in the following WIP commit. Status set back to `in progress`.

**Done (code and tests, committed in 4985c76):**
- HIGH 1, code side. `RelativeDistance` (`fct/linear_variants_view.py`): raw, noise, debiased
  d²/‖T‖² with jackknife SE, `z = d²/SE(d²)`, and an interval sqrt of d² ± 2 SE(d²) clamped
  at 0 (`INTERVAL_SE`). It replaces the delta-method `distance_se` in `kernel_agreement`,
  `predictor_agreement`, `summary_row`, the tables and the plots. Null calibration measured
  with `null_tail` (B = 8, Gaussian chains, 20000 replicates): P(z > 2) = 0.68% (3x3
  symmetric kernel), 0.83% (64 entries), 0.64% (6), 0.78% (6144), all below the normal 2.3%
  because the jackknife overestimates SE(d²) at the null. Pinned as `NULL_TAIL_Z2` by
  `test_the_null_tail_of_z_at_eight_chains_is_the_documented_one` (independent seed, 4 MC
  SE). `test_a_relative_distance_is_tested_and_bounded_on_the_squared_scale` added.
- MEDIUM 4. `plot_distances` (plots): a distance whose interval excludes 0 is a filled marker
  with its interval; one consistent with 0 is an open upper-bound marker with an arrow; one
  with d² + 2 SE < 0 is annotated "≤ 0". No `nan_to_num`, no zero-width bars.
- MEDIUM 5. `isotropic_alignment(K)` (MC) with
  `test_the_alignment_of_isotropic_directions_in_three_dimensions_is_0_831` (0.8312 ± 1e-3);
  the notebook now displays it in the tuning table (a committed cell once re-executed).
  `test_random_linear_mixtures_of_three_isotropic_latents_score_a_corrected_mir_near_0_6`
  (0.60 ± 0.02 at 2048 points, 1024 units; it is about 0.77 at 256 points, so the claim
  holds only at the notebook's held-out size). Trained-tiny recovery test of section 5
  (`test_a_trained_ensemble_recovers_the_general_mean_field_and_is_far_from_the_prior`, slow,
  task (ii), N = 128, P = 32, B = 8, 20000 epochs at h = 0.0128; about 5 min on the loaded
  host): measured φ z −0.18, trace z +1.5, outputs z +0.2 against the mean field; trace
  about 60 SE from the prior saddle point.
- MEDIUM 3 / LOW (CSV and cell-051 identical by construction): the summary cell displays its
  rows as JSON (`summary_json`, `SUMMARY_MIME`); `scripts/linear_variants_summary.py NOTEBOOK
  OUT.csv` writes the CSV from that output (`summary_rows_of_notebook`), `--report F.csv E.csv`
  prints every range/count/z the report quotes, `--correlations ROOT` the per-chain tr Φ/P
  correlations between tasks at one N. The notebook e2e slow test reads the CSV back.
- MEDIUM 2, measurement only: `--correlations` on the real ROOTs gives finite 0.73 to 0.994,
  extensive 0.01 to 0.999 (most above 0.7). Report not yet rewritten.
- LOW: history removed from the test docstrings (commutator, n_points) and from
  `setting_meanfield`'s docstring; `baseline_train_mean` renamed
  `train_mean_predictor_test_mse` (and `baseline_zero` → `zero_predictor_test_mse`); builder
  intro says the solve uses all P points and only the panels draw `N_KERNEL_POINTS`; intro
  says the pooled span is 1 by construction when every gap is below RTOL; design.md updated.
  Pre-existing ruff errors on main (fct/exp.py TRY004, two I001) left alone; new/changed files
  ruff-clean and formatted.

**Tests run:** `tests/test_linear_variants_view.py` + `tests/test_linear_variants_plots.py`
not-slow: 46 passed; the new slow/statistical tests and the notebook e2e test: 7 passed.

**Not done in that session (all done in the second session, below):**
- Notebook re-execution: both builds were started (CPU, OMP_NUM_THREADS=8) and killed at the
  PI's request after about 1 h 50 min. The first attempt failed on the builders' 30-minute
  cell timeout (the analysis cell is slower than that on the loaded host); the second used
  `tmp/build_long.py` (not committed), which sets `notebooks.build_spatial.EXECUTE_TIMEOUT_S`
  to 6 h. The committed executed notebooks are still the OLD ones (they lack the JSON
  summary output and the new columns). ROOT listings before/after the killed builds differ
  by nothing (the reductions were cache hits).
- CSV regeneration: needs the re-executed notebooks; then
  `uv run python scripts/linear_variants_summary.py notebooks/linear_variants_<regime>.ipynb
  docs/results/linear_variants_2026-11/summary_<regime>.csv` and `--report`.
- Report rewrite (HIGH 1 significance statements, MEDIUM 2 wording: shared seeds, consistent
  negative finite trace z with max |z| 1.54, N = 64 with finite width AND SGLD step bias
  h = 0.0128 as untested alternatives, N = 128 "below detection"; MEDIUM 3 number fixes;
  LOW: span evidence, commutator "×3.4 per doubling, single realisations", both notebooks
  record ROOT, 0.831 from the test/cell). Not started: every number must come from the
  regenerated CSVs/cells. Also fix the issue file's "26 to 106 sweeps" (actual 29 to 100)
  and "each ansatz 11 to 19" (extensive only) from the regenerated cell-007.
- Full serial suite: started, killed at about 5% when the session ended.

### Review round 1, second session (worker, 2026-11-22) — complete
Branch `linear-variants-view-3` from 61c22a4 (head of `linear-variants-view-2`). Commits:
- caff0c2: `--timeout SECONDS` option of the notebook builders (`build_spatial.build_main`,
  `execute_notebook(timeout_s=...)`), replacing the uncommitted monkeypatch script, with
  `tests/test_build_main.py` (3).
- 0aca6ee: `ratios_per_doubling` and the per-doubling commutator key of `--report`.
- eb60e83: `--report --tables`, the report's per-setting tables from the CSVs (`report_tables`),
  and the relative tr Φ / P offset. Tests: `tests/test_linear_variants_summary.py` (3) and one
  line in the notebook e2e test.
- ce8a5ba: both notebooks re-executed (`--timeout 21600`, CPU, `OMP_NUM_THREADS=6`, defaults
  otherwise; finite about 15 min, extensive about 70 min on a host at load 35 to 80), and the
  CSVs regenerated from them.
- 3795591: the report rewritten. Every significance statement is on the d² z scale with the
  measured null tail. Shared seeds are stated with the `--correlations` numbers (finite 0.728
  to 0.994; extensive 0.014 to 0.999, 8 of 15 above 0.7). The finite trace is 12 of 12
  negative, |z| ≤ 1.54. At N = 64, finite width and SGLD step bias are untested alternatives;
  N = 128 is below detection. The span evidence, the commutator factors (2.1, 2.1, 3.4, 2.0,
  single realisations) and the 0.8312 of cell-013 and its test are included. The tables are
  the verbatim output of `--report --tables`.
- This record, and the sweep counts fixed above from cell-007.

**ROOTs.** A listing of every file in both ROOTs (path, size, mtime;
`tmp/root_before_*.txt`, `tmp/root_after_*.txt` of the worktree, not committed) is identical
before and after the builds. Every reduction was a cache hit; nothing was written.

**Tests.**
- Full serial suite at 0aca6ee (`OMP_NUM_THREADS=4`, slow tests included, no xdist): 3627
  passed in 3 h 0 min on the loaded host.
- After eb60e83: `tests/test_build_linear_variants.py` and
  `tests/test_linear_variants_summary.py`, 6 passed, including the slow notebook e2e test.
  Later commits change only notebooks, CSVs and docs.
- ruff check and ruff format --check are clean on every changed Python file.

### Review round 2 (worker, 2026-11-23) — complete
The confirmation review of 8add76c. Same worktree and branch. No notebook was re-executed, and
the CSVs are unchanged. Commits:
- c5e3932 (tests first):
  - The within-task Stouffer sum is removed. It assumed the settings at different N were
    independent, but every setting has `seeds.net = 0`, `seeds.train = 0`, and in the finite
    regime the same data at every N.
  - `--chainwise ROOT CSV` (`chainwise_offset_test`, `chainwise_tests`) averages each chain's
    relative tr Φ / P offset over N and t-tests the 8 chains.
  - `--correlations` now prints the correlations between tasks and between widths
    (`correlations_across_tasks`, `correlations_across_n`, from `chain_traces`), to 2 decimals.
  - `--report` adds the Φ z > 2 count and its null multiplicity, and the trace SE and one-sided
    t₇ p at extensive N = 64 and 128.
  - `_span` raises on a NaN.
  - Tests (`tests/test_linear_variants_summary.py`, 10): a known t = 1 (p 0.3506); the
    across-N and across-task pairs; `report_numbers` on synthetic rows (a range key, a count
    key, and no Stouffer key); `_span` on a NaN.
- 4efdf7c: the negative-d² clamp of `test_a_relative_distance_is_tested_and_bounded_on_the_squared_scale`
  now always runs. Noise centred over the chains gives d² < 0 by construction. Also a line wrap
  in `fct/linear_variants_plots.py`.
- 7be9bf7: the report. The changes:
  - H1: the finite trace is 12 of 12 negative but strongly correlated across N (0.28 to 0.96)
    and across tasks (0.73 to 0.99). The chain-wise t₇ is −0.93, −1.24 and −0.55, with
    two-sided p 0.384, 0.255 and 0.599: no evidence of a bias. The reviewer's numbers are
    reproduced.
  - M1: the multiplicity at N = 64. A Φ z > 2 somewhere has null probability 6% to 17%; the
    trace z have one-sided t₇ p 0.020 and 0.015.
  - M2: the trace offset does not shrink from N = 64 to 128 ((i) +0.24% to +0.34%, (ii) +0.40%
    to +0.34%). The trace z falls because the SE grows ((i) 0.0003 to 0.0008).
  - New: the extensive chain-wise test gives +0.131% (t₇ +2.11, p 0.072) for (i), +0.195%
    (t₇ +3.33, p 0.013) for (ii) and +0.050% (p 0.558) for (iii). It is reported as at the
    edge of significance with six such tests, not a detection.
  - LOW: correlations to 2 decimals with an SE of about 0.3; "at most about 1%"; extensive (i)
    N = 64 and 128 added to the gaps-above-RTOL list; "both gaps"; 0.964 to 0.968.
- This record.

**Tests.** `tests/test_linear_variants_view.py`, `_plots.py`, `_summary.py`,
`test_build_linear_variants.py` and `test_build_main.py`, slow tests included
(`OMP_NUM_THREADS=4`): 65 passed; after the 3-decimal p format of `--chainwise`, the summary
tests again: 10 passed. ruff check and format --check are clean on every changed Python file. No line
of the changed files is over 100 characters. The full suite was not rerun: the only `fct/`
change is a line wrap.

Merge (PM, 2026-11-23): PM-approved after review round 2 (trace offsets combined over chains).
main 7c3c68e (preset-points-and-lint) was merged in; the one conflict, tests/conftest.py, was
resolved by keeping both sides' fixtures. The notebooks were formatted through the shared builder
formatter (linear-variants-notebook-format). Full suite 3674 passed.
