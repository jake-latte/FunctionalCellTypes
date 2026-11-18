---
type: data-science
complexity: complex
status: in progress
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
