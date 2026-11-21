---
type: data-science
complexity: complex
status: in review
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
  does not apply. The general solve took 11 to 18 sweeps, each ansatz 11 to 19, and the Y = 0
  reference converged every time (extensive notebook, cell-007). In the finite regime it took
  26 to 106 sweeps. A solve that did not converge would stop the notebook with the solver's
  error.
- **The shuffle chance level is the wrong reference for a linear network's MIR.** Random linear
  mixtures of three latents score a corrected MIR near 0.6, because a unit's MI is dominated by
  its largest component (`test_a_modular_population_scores_near_one_and_a_mixed_one_well_below_it`).
  The chance level is about 0.07. The notebook compares with the prior's units instead.
- **Bug found and fixed before the report:** the commutator recorded with the mean field was taken
  of Φ0Φ0ᵀ, which squares XXᵀ. A regression test now pins it to `data_spectra`'s.
- Executed notebook sizes: 3.5 MB (finite) and 4.2 MB (extensive), at `figure.dpi` 72. The
  images are about 2.6 MB of each; nothing was stripped. The executed notebooks record the
  ROOT path in their parameter cell.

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
