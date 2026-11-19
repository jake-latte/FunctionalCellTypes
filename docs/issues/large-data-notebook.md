---
type: data-science
complexity: complex
status: done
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
- Phi reading checked on a case with a known answer (`tests/test_large_data_phi_prior.py`): the linear network under its own prior has E Phi = X X^T / (D weight_lambda) exactly, which is order 1 at the preset's five widths. The test draws the weights with variance 1 / weight_lambda from the config (weight_lambda = 4, so the factor is tested), loads them into an EnsembleMLP built from the config, and measures Phi through `ld.hidden_features`, `phi_summary_from_features` and `phi_scaling_from_summaries`. It checks the diagonal mean within 4 SE at every width and slopes of 0 within their intervals (not +-1/2). It does not read samples through `lv.phi_scaling`: that path is covered by `test_phi_scaling_over_three_trained_widths_equals_phi_across_settings`. With 3 widths the t quantile is 12.7 and no slope is excluded; five widths are needed. The posterior's Phi has no closed form in the repo (`fct.linear_theory` covers the ring prior and an orthonormal teacher), so the notebook says so and compares only with the brief's O(1).
- Tests: `tests/test_build_large_data.py` (source, and headless executions on three trained widths, two widths of three samples, a partly trained experiment and an untrained one), `tests/test_large_data_plots.py`, `tests/test_large_data_view_notebook.py`, `tests/test_large_data_phi_prior.py`. New session fixture `large_data_three_widths_root` in tests/conftest.py.

## Fix round 1
A fresh reviewer found the library correct; the problems were in the text, the known-answer test and one plot. The preset is unchanged and the text is neutral about whether the samples learn.
1. Baselines. The teacher is not zero-mean (latents uniform on [0, a_k]). `Baseline` now holds the zero predictor (the prior's mean output) and the per-output training-mean predictor, on train and held-out (`lv.baseline_mse(root, i, spec)`, replacing `zero_predictor_mse`; it takes the `ObservableSpec` so the held-out set is the one `sample_observables` uses). `plot_sample_errors` draws dashed (zero) and dotted (mean) lines; the text says what to look for without stating the outcome.
2. Text equals code: tau_int uses rho_t = gamma_t/gamma_0 - 1/(S-1) (Stan), said in the text and in the ACF panel label (the lines are the plain gamma_t/gamma_0); the normal scores rank n = 2B floor(S/2) split draws; the loss is (N/2) MSE + lambda_w/(2 beta) |W|^2, with a note on reading its level (about N^2/beta of prior at N = 64).
3. Short chains. R-hat is no longer called a cross-chain measure (it uses half-chains). The text says where the warnings stop by the e-folding arithmetic: per-chain tau from about N = 256 (quadratic) / 512 (linear); the multi-chain ESS (S' = 50, warns when tau > 2.5 samples) up to about N = 512 / 1024. `relaxation_epochs` is the e-folding time 1/r and raises for weight_lambda = 0 or a non-SGLD optimiser.
4. Known-answer test rewritten as described under Outcome; E Phi = x.x/(D lambda_w) in the text.
5. ESS panel plots the multi-chain ESS / B and marks a multi-chain ESS that is undefined alone with a grey cross.
6. Commutator: `data_spectra(X, Y, eps=None)` takes the rank tolerance's machine epsilon (default unchanged); `setting_spectra` passes that of the run's dtype, so float32 round-off is not rank. The span is 2K (4 for the tiny teacher, 6 for the preset) instead of 2P (test).
7. Initialisation forgetting: text and figure say only post-burn-in samples are shown and the check is for consistency with 0; a +-2/sqrt(B-1) band about 0 is drawn; more than 10 observables get distinct colours.
8. QQ text says there is no band and why. The "cells are only library calls" test now walks the AST: every call must be `lv.*`, `lp.*`, `plt.*`, `mpl.*`, `display`, `Markdown`, `len` or `exp_root_from_env`, and arithmetic is allowed only to join text; a test shows `.mean()`, `sum()/len()`, numpy and `a * 2` fail it. Figure titles go through `lp.title_figure`.
9. Smaller: `phi_by_setting` reuses `_setting`'s range check; the `plot_autocorrelation` docstring says mean of the per-chain tau_int.

## Review record
- Fresh reviewer (197e30a): no code-path bugs; text contradicted code/run (teacher mean, tau_int equation, warnings at every N, learning presumed, loss form), known-answer test bypassed the pipeline, ESS panel mixed scales, float32 rank tolerance in the commutator, plus smaller items. All fixed in 558ef50; PM checked the diff stat and executed figures.
- Full suite at 558ef50: 3165 passed.
- OPEN (PI decision, not this item): in the local run of the full preset the posterior is the prior (data term ~1% of prior energy at beta 10); samples score worse than predicting each output's training mean. The SLURM run waits for the regime decision.
