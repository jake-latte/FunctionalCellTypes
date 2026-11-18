---
type: infrastructure
complexity: complex
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Read a large-data experiment into the arrays the notebook plots (`fct/large_data_view.py`)

The PI split the notebook item on 2026-11-18, the same way phase-view-library and phase-transition-notebook were split. The notebook's cells must each be a few library calls, but no library function yet turns an experiment ROOT into what it plots. This item adds `fct/large_data_view.py`. It does loading and data assembly only; it does no plotting. It builds on:
- `fct.large_data` (observables, phi summaries, data spectra, log-log slopes);
- `fct.mixing` (ESS, R-hat, energy test, correlations);
- `fct.train.load_samples` (the lazy `SampleSet`);
- the exp layer (`fct.exp`).

Inputs: an exp ROOT from `large_data` or `large_data_tiny`. That means SGLD with `member_noise`, a sample schedule, B chains, and `net.N` as the axis.

## Interface (proposed; the worker may adjust names, and records the final ones here)
- `large_data_settings(root) -> list[LargeDataSetting]`: for each setting, its index, N, P, D, the realised nu = P/N and alpha = P/D (from setting.json), its cache dir, and whether training is done.
- `setting_data(root, i)`: the training set and a held-out test set drawn from the same teacher, with the noise-free targets, so that MSE against the teacher can be computed.
- `loss_curves(root, i)`: the epochs, the loss per chain (B, T) from the training history, and the sample epochs.
- `sample_observables(root, i) -> SampleObservables`: every observable of `fct.large_data.observables`, computed over every sample, as arrays (B, S, ...), together with the sample epochs.
  - It reads the `SampleSet` lazily, one file at a time.
  - It caches the result next to the setting, keyed on the train hash and the observable definitions, so that a second call does not recompute. A cache whose key does not match raises; it is never silently reused (principle 4).
  - It also returns the observables of each chain's initial state, rebuilt from `member_seed` as in training. The initialisation-forgetting measure needs these.
- `mixing_summary(obs) -> table`: for each scalar observable, tau_int and the ESS per chain, the split multi-chain ESS, R-hat, the cross-chain correlation, and the initial-state correlation.
  - `fct.mixing`'s `ShortChainWarning`s are captured and reported as a column, neither raised nor swallowed (principle 9). They are expected at small N, where the sampling window is only about 6 relaxation times.
  - A measure that is undefined (too few draws or chains) records why instead of raising.
- `energy_pvalues(obs, ...)`: the permutation p-values between chains (all pairs, or a documented subset) for the QQ plot.
- `phi_scaling(root)`: the phi summaries of every setting, with SEs over chains and samples, and `phi_across_settings` slopes against N.

## Acceptance criteria
- Test fixture: `large_data_tiny` trained once per test session through `fct exp run`. It draws samples since large-data-preset-sampling.
- The values are correct, not just the shapes:
  - one sample's observables equal `fct.large_data.observables` on `sample_net` of that sample;
  - `mixing_summary` equals direct `fct.mixing` calls on the same arrays;
  - the initial-state observables equal those of a net built with `member_seed`;
  - the realised nu and alpha match P/N and P/D.
- The cache works:
  - a second call does not recompute (count the loads);
  - a changed train hash or observable definition is refused, by name;
  - a partially written cache is not used.
- It is lazy: no function holds every sample of a setting in memory at once, beyond the (B, S, k) observable arrays.
- An unfinished setting (not trained, or mid-run) is reported clearly and never read as complete.
- The full suite is green.

## Final interface (as built, after fix round 1)
The module is `fct/large_data_view.py`; everything is computed in float64 (`ANALYSIS_DTYPE`; the weights and data of a float32 run are cast up) on the CPU unless `device` is given.
- `large_data_settings(root) -> list[LargeDataSetting]` (index, N, P, D, nu, alpha, directory, status, cfg, `done`). nu and alpha are P/N and P/D from the config, checked against setting.json when it exists (ExpError on a difference), so they also exist for a setting that has not run.
- `setting_data(root, i, n_test=128, device="cpu") -> SettingData(train, test, test_seed)`. The teacher has no label noise, so `test.y` is noise-free. Generated in memory in the run's dtype, then cast to float64; nothing is written.
- `loss_curves(root, i) -> LossCurves(epochs (T,), loss (B, T), sample_epochs (S,))`; a single network gives (1, T).
- `sample_observables(root, i, spec=None, device="cpu") -> SampleObservables(epochs, observables, initial)`; `ObservableSpec(n_dirs=3, n_eigs=3, n_test=128)`. The observables of `fct.large_data.observables` except "f_test", plus "test_mse" (against the noise-free teacher). Cache: SETTING/analysis/sample_observables.pt, key = train hash, spec, sample schedule, held-out seed (`TEST_SEED_OFFSET`), dtype, `OBSERVABLE_DEFINITION`; a mismatch (or a field the key lacks) raises StaleCacheError naming the fields, an unreadable file raises ValueError, a leftover `.tmp` is ignored.
- `setting_phi_summaries(root, i, device)`, `phi_by_setting(root, device) -> (N, summaries)`, `phi_scaling(root, weighted=False, device) -> PhiScaling`. The Phi summaries are cached on their own (`phi_summaries.pt`, key without the spec), so another `ObservableSpec` does not invalidate them.
- `scalar_observables(obs)`, `mixing_summary(obs) -> list[MixingRow]`.
- `energy_pvalues(obs, rng, n_permutations=999, max_pairs=None, thin="auto") -> PairwiseEnergy(names, thin, n_points, pairs, pvalues, qq_uniform, qq_observed, undefined, warnings)`; `auto_thin`.
- `UnfinishedSettingError(ExpError)`: raised by every reader that touches training artefacts, for any status but "done", including a setting whose sample files exist but whose final.pt does not and an ensemble awaiting its extension (partial).
- In `fct.large_data`: `phi_scaling_from_summaries` (which `phi_across_settings` now calls) and `phi_summary_from_features`. In `fct.mixing`: `UndefinedMeasureError(ValueError)`.

## Fix round 1
A reviewer found two wrong statistical outputs at small N, a cost problem and some gaps. What changed:
1. **SEs over chains.** `fct.large_data._se_of_mean`, used by `phi_across_settings` (main's existing function, so it changed too) and `phi_scaling_from_summaries`, pooled all B S draws as independent: 0.23 of the true SE at tau_int = 19. It is now the std of the B chain means over sqrt(B). Ground-truth tests: AR(1), rho = 0.9, B = 8, S = 101, 400 replicates, against the exact variance (1/S^2) sum rho^|i-j| / B within 10%, in `test_large_data.py` and through `lv.phi_scaling`.
2. **Thinning in `energy_pvalues`.** `thin="auto"` (default) is ceil(2 tau_int), tau the largest over observables of the chain mean of tau_int; an int is a stride. The result carries `thin` and `n_points`. Under 6 points per chain (`MIN_POINTS_PER_CHAIN`, see round 2), or a tau that is undefined (S < 5), it is `undefined` with the reason and no p-values. In the real preset (101 samples) that is N = 64 (tau_int about 16); N = 128 (tau_int about 8, 7 points) and N >= 256 are defined. Test: identically distributed AR(1) chains, rho = 0.9, S = 1500, 150 pairs: at most 10% below 0.05 (without thinning, nearly all); a chain shifted by 3 sd is detected.
3. **Phi summaries have their own cache**, keyed on the base key only, so `sample_observables(root, 0, ObservableSpec(n_test=16))` then `setting_phi_summaries` works (regression test).
4. **Cost.** "f_test" is no longer cached (424 MB per setting at N = 1024). The Phi summaries come from the features (`phi_summary_from_features`: row norms, |F^T 1|^2/N, the Frobenius norm and top eigenvalue of the smaller Gram matrix), tested against `phi_summary` on random F of several shapes and seeds. Measured on this host (16 torch threads, CPU, float64) at N = 1024, P = 2048, D = 1024, B = 8: 1.2 s for the observables and 0.8 s for the Phi summaries per sample, peak RSS 1.45 GB, so about 3.4 minutes per setting of 101 samples (two passes over the sample files, plus reading 67 MB per file). It was 15 s and 0.84 GB for the summary alone, 26 minutes per setting. The offdiag_std statistic is a difference of sums and exact only to about sqrt(eps) of the rms entry.
5. **float64 and device.** Samples and data are cast to float64; `device` is an argument (default "cpu"); the dtype is in the cache key, the device is not (it changes values at float64 round-off only).
6. **Cache key.** The held-out seed is in it. `OBSERVABLE_DEFINITION` (now 2) must be bumped when `fct.large_data`'s `hidden_features`, `order_parameter`, `observable_inputs`, `observables`, `phi_summary` or `phi_summary_from_features` change a value; comments there say so, and a test pins a hash of their ast (docstrings, comments and layout excluded) and fails on any change, telling the editor to bump if values changed and to update the pin. It is a nudge, not a proof (a change that does not alter values also trips it).
7. **Undefined measures** are `fct.mixing.UndefinedMeasureError` (a ValueError subclass raised for too few draws or chains and for constants); `mixing_summary` catches only that, so shape and finiteness errors raise.
8. **Initial state.** Compared to nets built from `member_seed` to a few ulp (rtol 1e-12, atol 1e-15: the batched and single-network passes sum in different orders, so not bit-identical), and the initial loss equals `history["loss"][0]` (epoch 0 is logged before the first step).
9. Tests added: an ensemble awaiting its extension (partial) is refused; the one-sample test builds its penalty with `make_weight_penalty`; the no-op conditional is gone.
10. `loss_curves` of a single network is (1, T).
11. Lambdas in the module replaced (round 2 finished this with `functools.partial`); the weighted error message names "summaries" (or "phis" from `phi_across_settings`).

## Fix round 2
1. **Selection effect in `thin="auto"`.** tau_hat comes from the same samples and is biased low when S / tau is small (about 6 at N = 64: median thin 24 against a true 32); the test was defined mainly where tau was underestimated and then rejected at 0.062 to 0.097 instead of 0.05. `MIN_POINTS_PER_CHAIN` is now 6, which is S > 5 thin, that is S / tau_hat above 10 (thin = 2 tau_hat). Reviewer's measurements: tau = 16 at S = 101 is then defined in 0/200 runs, tau = 8 in 200/200 at a rejection rate of 0.053. Tests (B = 8, S = 101, 10 observables, 30 replicates): tau = 16 undefined in at least 27, tau = 8 defined in at least 27 with at most 8% of pairs below 0.05. In the real preset: N = 64 undefined, N = 128 (7 points) and N >= 256 defined.
2. **Bare Phi.** `_se_of_mean` of a 0-d value (a bare (P, P) Phi per width) is NaN again, as documented, instead of an error; test with 2-D phis.
3. **Slope intervals.** `PhiScaling` has `t_quantile` (Student, 0.975, n - 2 degrees of freedom: 3.18 for 5 widths) and `slope_intervals` (slope +- t se); unweighted stays the default. `loglog_slope(..., scale_by_misfit=True)`, used for the weighted fit, scales se(b) by sqrt(max(1, chi2 / (n - 2))): the chain SEs have B - 1 = 7 degrees of freedom and omit the variation between widths' datasets, so alone they covered 0.89, 0.66, 0.31 (no, 1%, 3% dataset variation) at 1.96 se. Simulated coverage of the t intervals (5 widths, B = 8, true slope -0.5): unweighted 0.94 at all three levels; weighted with the misfit scaling 0.99, 0.97, 0.93 (conservative without dataset variation). Tests simulate 600 runs each (+-0.01): unweighted in [0.90, 0.98], weighted at least 0.90.
4. **Version-stable pin.** The source hash is of a tokenize-based normalisation (comments, layout and docstrings dropped), not `ast.dump`, which changed in Python 3.13. It covers `hidden_features`, `order_parameter`, `observable_inputs`, `observables`, `phi_summary`, `phi_summary_from_features` of `fct.large_data` and the view's `_measure` and `_phi_of`; not `compute_loss`, `random_test_set`, `make_dataset`, `make_weight_penalty` or the net builders (the test docstring says so). It is checked on one interpreter only; a token-level difference between versions would show as a failure to update the pin.
5. **`offdiag_std`.** Docstring: relative error of the variance about eps (mean^2 + var) / var. The test's atol is 10 sqrt(eps) times the rms entry (the case var = 0, P = 2), not 1e-7.
6. The warnings recorded while tau is undefined are returned (they were dropped).
7. `auto_thin` docstring: the residual correlation after thinning at 2 tau is about e^-4 for AR(1). The test `test_phi_ses_are_the_se_of_the_mean_over_chains` is renamed. The remaining lambdas in the module are `functools.partial`s.

## Notes
- tests/conftest.py gains the session fixture `large_data_tiny_root` (trained once through `fct exp run`).

## Review record
- Review 1 (fresh reviewer, 6c9fbd7): HIGH Phi SEs pooled autocorrelated draws (0.23x true SE); HIGH energy test unthinned (99% false rejections at tau 19); spec-coupled Phi cache; f_test 424 MB unread; 26 min/setting P x P Phi; float32 analysis; cache-key gaps. Fixed in round 1 (d964f36).
- Confirmation review (fresh reviewer, d964f36): auto thinning anticonservative at N = 64 (selection effect); bare-Phi regression in phi_across_settings; weighted slope coverage 0.31-0.89; ast pin not version-stable. Fixed in round 2 (561e91d), diff checked by the PM (scipy already a dependency).
- Full suite at 561e91d: 3103 passed.
