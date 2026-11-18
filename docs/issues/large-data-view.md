---
type: infrastructure
complexity: complex
status: in progress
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
