---
type: infrastructure
complexity: complex
status: in review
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

## Final interface (as built)
All take ROOT and a setting index unless noted; the module is `fct/large_data_view.py`.
- `large_data_settings(root) -> list[LargeDataSetting]` (index, N, P, D, nu, alpha, directory, status, cfg, `done`). nu and alpha are P/N and P/D from the config, checked against setting.json when it exists (ExpError on a difference), so they also exist for a setting that has not run.
- `setting_data(root, i, n_test=128) -> SettingData(train, test, test_seed)`. The teacher has no label noise, so `test.y` is noise-free. Generated in memory; nothing is written.
- `loss_curves(root, i) -> LossCurves(epochs (T,), loss (B, T), sample_epochs (S,))`.
- `sample_observables(root, i, spec=None) -> SampleObservables(epochs, observables, initial, phi)`; `ObservableSpec(n_dirs=3, n_eigs=3, n_test=128)`. Besides the observables of `fct.large_data.observables` it holds "test_mse" (against the noise-free teacher) and the `phi_summary` statistics (B, S) of Phi, measured in the same pass over the samples. Cache: SETTING/analysis/sample_observables.pt, key = train hash, spec, sample schedule, `OBSERVABLE_DEFINITION`; a mismatch raises StaleCacheError naming the fields, an unreadable file raises ValueError, a leftover `.tmp` is ignored.
- `scalar_observables(obs)`, `mixing_summary(obs) -> list[MixingRow]`, `energy_pvalues(obs, rng, n_permutations=999, max_pairs=None) -> PairwiseEnergy` (all pairs b < c; with `max_pairs`, a random subset drawn with `rng`).
- `setting_phi_summaries(root, i)`, `phi_by_setting(root) -> (N, summaries)`, `phi_scaling(root, weighted=False) -> PhiScaling`.
- `UnfinishedSettingError(ExpError)`: raised by every reader that touches training artefacts, for any status but "done", including a setting whose sample files exist but whose final.pt does not.
- Added to `fct.large_data`: `phi_scaling_from_summaries`, which `phi_across_settings` now calls; Phi of every sample never has to be held at once.

## Notes
- tests/conftest.py gains the session fixture `large_data_tiny_root` (trained once through `fct exp run`).
- Phi (B, P, P) of one sample is formed per sample for the summaries; at the largest large_data setting that is B P^2 float64 for one sample, not for all.
- "f_test" is (B, S, n_test D_out) in the cache; lower `n_test` if that is too big at large D.
