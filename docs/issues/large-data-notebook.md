---
type: data-science
complexity: complex
status: in review
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Notebook for the large-data experiment (`notebooks/large_data.ipynb`)

PI brief (todo.md, 2026-11-16), item 3. It depends on large-data-scaling, sgld-chain-samples, mixing-diagnostics, large-data-preset-sampling and large-data-view, all merged. The PI split off large-data-view on 2026-11-18. This item is the plots and text only: every data-loading or computing cell calls `fct.large_data_view`. It follows the repo's `notebooks/build_*.py` convention, where every code cell is a few library calls.

The preset samples at 10000, 10100, ..., 20000, which is 101 samples per chain with B = 8 (sample_int 100, PI 2026-11-18).

## Per setting
- (a) SVD spectra of X and Y, and the commutator spectrum.
- (b) SGLD loss curves of every chain (mean plus band), with the sample window marked.
- (c) Evidence that the samples solve the task:
  - train and held-out MSE of every sample against the teacher's noise-free target;
  - predicted against true y for a few output dimensions.
- (d) Mixing. First a markdown section that defines each measure of mixing-diagnostics with its equations. Then the plots:
  - autocorrelation and ESS;
  - an R-hat table per observable;
  - the p-value QQ plot;
  - cross-chain correlations;
  - initialisation forgetting.

  The text says plainly that at small N the sampling window is only about 6 relaxation times. There the within-chain measures carry short-chain warnings, and the energy test is undefined at N = 64 (too few points after thinning), so mixing rests on the cross-chain measures.

## All settings
- (e) Phi summaries against N at fixed nu and alpha, on log axes:
  - error bars from the chain SEs;
  - reference lines of slope 0 (O(1)) and, for contrast, slopes of +1/2 and -1/2;
  - the fitted slopes with their Student-t 95% intervals (`PhiScaling.slope_intervals`).

## Acceptance criteria
- The notebook runs headless on `large_data_tiny` in a test.
- It runs on a small local run of the full preset (CPU or a pinned GPU, minutes). The PM reviews that executed notebook before the PI submits the full SLURM run.

## Outcome
- `notebooks/build_large_data.py` builds `notebooks/large_data.ipynb` (source only is committed; the executed notebook goes to the git-ignored tmp/). Parameters: ROOT, DEVICE, PRED_SAMPLE, N_OUTPUT_DIMS, ACF_MAX_LAG, SEED, N_PERMUTATIONS, MAX_PAIRS. Every code cell is a few calls of `fct.large_data_view` (`lv`) and `fct.large_data_plots` (`lp`); the cells hold no statistics.
- `fct/large_data_plots.py` (new, tested on synthetic inputs): `plot_data_spectra`, `plot_loss_curves`, `plot_sample_errors` (with the error of predicting 0 as a baseline), `plot_predictions`, `plot_autocorrelation`, `plot_ess`, `plot_qq`, `plot_cross_chain`, `plot_initial_forgetting`, `plot_phi_scaling`; the tables `settings_table`, `mixing_table` (R-hat per observable, with every undefined reason and short-chain warning listed under it) and `slope_table`.
- `fct/large_data_view.py` gained `setting_spectra`, `sample_predictions`, `zero_predictor_mse`, `setting_mixing` (observables, mixing rows and energy tests in one call), `done_settings`, `relaxation_epochs`, `sampling_window_relaxations`, the autocorrelation function in `MixingRow.acf`, and an `indices` argument for `phi_by_setting` / `phi_scaling` (fit the settings that are done).
- Undefined measures and short-chain warnings are shown: an undefined panel carries the reason from `fct.mixing`, a row with a `ShortChainWarning` has a red title and red ESS marks, and the table lists the warnings.
- Phi reading checked on a case with a known answer (`tests/test_large_data_phi_prior.py`): the linear network under its own prior has E Phi = X X^T / D exactly, which is order 1 at the preset's five widths. The pipeline recovers the diagonal mean within 4 SE at every width and the fitted slopes are 0 within their intervals (and not +-1/2). It also shows that with 3 widths the t quantile is 12.7 and no slope is excluded; five widths are needed. The posterior's Phi has no closed form in the repo (`fct.linear_theory` covers the ring prior and an orthonormal teacher), so the notebook says so and compares only with the brief's O(1).
- Tests: `tests/test_build_large_data.py` (source, and headless executions on three trained widths, two widths of three samples, a partly trained experiment and an untrained one), `tests/test_large_data_plots.py`, `tests/test_large_data_view_notebook.py`, `tests/test_large_data_phi_prior.py`. New session fixture `large_data_three_widths_root` in tests/conftest.py.
