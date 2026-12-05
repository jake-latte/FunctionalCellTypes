# Toy preset tuning (T5a): SGLD step, temperature and penalties, December 2026

Local GPU runs that choose the SGLD step and beta of the `toy` preset and scan rate_lambda
(docs/issues/toy-preset.md). Data only: the tables say what the runs measured; the issue file
and the report carry the recommendation for the PI.

## How the numbers were made

- Script: `scripts/toy_tune.py`. Every run is the packaged `toy` preset with the overrides of
  its stage (`STAGES`), trained by `fct.exp.run_setting` under `tmp/toy_tune/<stage>/<run>/`.
  The fields a run depends on are pinned in the script (`TUNE_BASE`), so later edits of the
  preset do not change them. Reproduce with

      PYTHONPATH=. .venv/bin/python scripts/toy_tune.py run STAGE [--only RUN]
      PYTHONPATH=. .venv/bin/python scripts/toy_tune.py table STAGE
      PYTHONPATH=. .venv/bin/python scripts/toy_tune.py null STAGE RUN INDEX

- Seeds: data, net and train seeds 0, so S and M are those of data seed 0; each member has
  its own noise stream (member_noise) and its own data stream (online learning).
- Common to every run: task toy, L = 1, N = 64, net.bias, bias_var 1, SGLD, online learning
  with batch 256, evaluation set P = 4096 (data seed 0), float32, cuda:0 (RTX 4500 Ada,
  shared with another user's job during the runs).
- B = 4 members (B = 8 in the spectra stage). 20000 steps (probe, lr) or 60000 steps (rate,
  neg, spectra), with ten posterior samples along each chain.
- The step is h = N lr; tables name runs by h or lr.

## Columns

Each cell is the mean ± SE over members of the final state, measured on the evaluation set
with `fct.toy_analysis.run_measures` (the law's lambda_a and radius a_a, `prediction` "law",
and the run's prior shift).

- **fin**: every logged loss part is finite. Every run also passed the run-start checks
  (none raised).
- **fit**: eval mse / mean y^2. The signal mean y^2 is 0.167 (iso), 0.158 (two-lambda) and
  0.196 (two-d).
- **q̂1/q̂0 (pred)**: the sector weights' ratio (last sector over first, q^_a = tr Q~_aa / d_a).
  In brackets is toy.tex's ratio of q_a = 1 / sqrt(lambda_a + a_a^2 + shift), with the shift
  included. Without the shift it is 2 for two-lambda and 1.035 for two-d.
- **dropped**: members with a sector below 5% of the largest q^.
- **off-block**: ||Q~_off|| / ||Q~||.
- **mixing**: the energy-weighted cross-sector mixing summary (0 for one sector).
- **nonneg**: the fraction of non-negative rates over active neurons.
- **neg/mean abs rate**: the mean negative part over the mean absolute rate.
- **b/b\***, **b/b_emp**: the medians over neurons of the trained b over toy.tex's
  b* = sum_a a_a ||u~_a|| and over the data's b^emp = max_p(-W z_p).
- **shift frac**: weight_lambda K / rate_lambda over min_a (lambda_a + a_a^2).
- **prior/rate**: 1 / (rate_lambda bias_var), the bias prior's curvature on b over the rate
  term's.
- **drift**: (mean of the last quarter of the samples - mean of the third quarter) / last,
  for the member-mean eval mse and for q̂1/q̂0.
- **wall s**: the training wall time of the setting. Several runs shared the GPU at once (up
  to six processes in the rate, neg and spectra stages).

## Stage probe: weight_lambda 1e-4, rate_lambda 10, beta 1e3

| run | phi | dims/radii | fin | fit (mse/signal) | q̂1/q̂0 (pred) | dropped | off-block | mixing | nonneg | neg/mean abs rate | b/b* | b/b_emp | shift frac | prior/rate | drift mse | drift q | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| beta1000_lr0.0001 | id+neg1 | [2, 2]/[1.0, 0.5] | y | 0.0151 ± 0.001 | 0.882 ± 0.04 (2) | 0/4 | 0.0978 ± 0.01 | 0.805 ± 0.03 | 0.507 ± 0.01 | 0.486 ± 0.01 | -0.0111 ± 0.01 | -0.0117 ± 0.01 | 0.00013 | 0.1 | -1.14 | +0.12 | 57 |
| beta1000_lr0.0001 | relu | [2, 2]/[1.0, 0.5] | y | 0.0523 ± 0.003 | 0.769 ± 0.04 (2) | 0/4 | 0.0903 ± 0.02 | 0.782 ± 0.03 | 1 ± 0 | 0 ± 0 | 0.36 ± 0.02 | 0.377 ± 0.02 | 0.00013 | 0.1 | -0.56 | +0.11 | 50 |
| beta1000_lr0.0001 | tanh+neg1 | [2, 2]/[1.0, 0.5] | y | 0.0508 ± 0.002 | 0.754 ± 0.04 (2) | 0/4 | 0.0986 ± 0.02 | 0.794 ± 0.03 | 0.513 ± 0.008 | 0.482 ± 0.01 | 0.00208 ± 0.007 | 0.00248 ± 0.008 | 0.00013 | 0.1 | -0.57 | +0.09 | 61 |
| beta1000_lr0.001 | id+neg1 | [2, 2]/[1.0, 0.5] | y | 0.00258 ± 0.0003 | 1.64 ± 0.06 (2) | 0/4 | 0.155 ± 0.02 | 0.786 ± 0.03 | 0.505 ± 0.01 | 0.48 ± 0.02 | 0.0142 ± 0.01 | 0.0146 ± 0.01 | 0.00013 | 0.1 | -0.16 | +0.10 | 65 |
| beta1000_lr0.001 | relu | [2, 2]/[1.0, 0.5] | y | 0.00927 ± 0.0005 | 1.22 ± 0.1 (2) | 0/4 | 0.126 ± 0.005 | 0.79 ± 0.02 | 1 ± 0 | 0 ± 0 | -0.126 ± 0.02 | -0.131 ± 0.02 | 0.00013 | 0.1 | -0.05 | +0.00 | 57 |
| beta1000_lr0.001 | tanh+neg1 | [2, 2]/[1.0, 0.5] | y | 0.0089 ± 0.0005 | 1.38 ± 0.07 (2) | 0/4 | 0.15 ± 0.02 | 0.796 ± 0.03 | 0.515 ± 0.009 | 0.474 ± 0.01 | 0.0199 ± 0.01 | 0.0208 ± 0.01 | 0.00013 | 0.1 | +0.04 | +0.05 | 59 |

## Stage lr: rate_lambda 1e3, weight_lambda 1; the step and beta

| run | phi | dims/radii | fin | fit (mse/signal) | q̂1/q̂0 (pred) | dropped | off-block | mixing | nonneg | neg/mean abs rate | b/b* | b/b_emp | shift frac | prior/rate | drift mse | drift q | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| beta1000_h0.05 | id+neg1 | [2, 2]/[1.0, 0.5] | y | 0.102 ± 0.002 | 1.41 ± 0.04 (1.99) | 0/4 | 0.0615 ± 0.005 | 0.791 ± 0.005 | 0.492 ± 0.005 | 0.511 ± 0.005 | -0.00844 ± 0.002 | -0.00918 ± 0.002 | 0.013 | 0.001 | -0.15 | +0.03 | 60 |
| beta1000_h0.05 | relu | [2, 2]/[1.0, 0.5] | y | 0.287 ± 0.004 | 0.781 ± 0.03 (1.99) | 0/4 | 0.139 ± 0.02 | 0.743 ± 0.009 | 1 ± 0 | 0 ± 0 | -0.738 ± 0.07 | -0.779 ± 0.07 | 0.013 | 0.001 | -0.15 | +0.02 | 50 |
| beta1000_h0.05 | tanh+neg1 | [2, 2]/[1.0, 0.5] | y | 0.102 ± 0.001 | 1.39 ± 0.04 (1.99) | 0/4 | 0.0658 ± 0.005 | 0.793 ± 0.007 | 0.492 ± 0.005 | 0.512 ± 0.005 | -0.0106 ± 0.003 | -0.0112 ± 0.003 | 0.013 | 0.001 | -0.14 | +0.04 | 54 |
| beta1000_h0.2 | id+neg1 | [2, 2]/[1.0, 0.5] | y | 0.0901 ± 0.0008 | 1.52 ± 0.06 (1.99) | 0/4 | 0.0538 ± 0.008 | 0.758 ± 0.01 | 0.492 ± 0.002 | 0.511 ± 0.002 | -0.00624 ± 0.003 | -0.00662 ± 0.004 | 0.013 | 0.001 | -0.04 | -0.01 | 55 |
| beta1000_h0.2 | relu | [2, 2]/[1.0, 0.5] | y | 0.226 ± 0.005 | 0.887 ± 0.03 (1.99) | 0/4 | 0.12 ± 0.01 | 0.756 ± 0.02 | 1 ± 0 | 0 ± 0 | -0.738 ± 0.05 | -0.79 ± 0.06 | 0.013 | 0.001 | -0.05 | +0.03 | 51 |
| beta1000_h0.2 | tanh+neg1 | [2, 2]/[1.0, 0.5] | y | 0.0903 ± 0.0009 | 1.49 ± 0.06 (1.99) | 0/4 | 0.0592 ± 0.009 | 0.76 ± 0.01 | 0.492 ± 0.002 | 0.512 ± 0.002 | -0.00611 ± 0.002 | -0.0065 ± 0.002 | 0.013 | 0.001 | -0.04 | -0.02 | 56 |
| beta1000_h0.8 | id+neg1 | [2, 2]/[1.0, 0.5] | y | 0.261 ± 0.03 | 1.19 ± 0.07 (1.99) | 0/4 | 0.0706 ± 0.01 | 0.779 ± 0.03 | 0.496 ± 0.007 | 0.504 ± 0.02 | -0.0056 ± 0.01 | -0.00637 ± 0.01 | 0.013 | 0.001 | +0.13 | -0.05 | 55 |
| beta1000_h0.8 | relu | [2, 2]/[1.0, 0.5] | y | 0.228 ± 0.003 | 0.927 ± 0.03 (1.99) | 0/4 | 0.114 ± 0.009 | 0.759 ± 0.01 | 1 ± 0 | 0 ± 0 | -0.759 ± 0.05 | -0.803 ± 0.05 | 0.013 | 0.001 | -0.00 | -0.00 | 54 |
| beta1000_h0.8 | tanh+neg1 | [2, 2]/[1.0, 0.5] | y | 0.167 ± 0.04 | 0.966 ± 0.05 (1.99) | 0/4 | 0.073 ± 0.01 | 0.546 ± 0.05 | 0.472 ± 0.01 | 0.532 ± 0.008 | -0.0398 ± 0.01 | -0.0423 ± 0.02 | 0.013 | 0.001 | -0.04 | -0.08 | 59 |
| beta10000_h0.5 | id+neg1 | [2, 2]/[1.0, 0.5] | y | 0.00278 ± 0.0006 | 1.79 ± 0.01 (1.99) | 0/4 | 0.0234 ± 0.004 | 0.771 ± 0.01 | 0.496 ± 0.003 | 0.508 ± 0.004 | -0.00717 ± 0.002 | -0.00779 ± 0.002 | 0.013 | 0.001 | -0.99 | -0.04 | 55 |
| beta10000_h0.5 | relu | [2, 2]/[1.0, 0.5] | y | 0.00376 ± 0.0002 | 1.64 ± 0.04 (1.99) | 0/4 | 0.0755 ± 0.006 | 0.742 ± 0.02 | 1 ± 0 | 0 ± 0 | -0.0602 ± 0.02 | -0.0634 ± 0.02 | 0.013 | 0.001 | -0.12 | +0.02 | 50 |
| beta10000_h0.5 | tanh+neg1 | [2, 2]/[1.0, 0.5] | y | 0.0025 ± 0.0004 | 1.92 ± 0.02 (1.99) | 0/4 | 0.0247 ± 0.004 | 0.756 ± 0.01 | 0.496 ± 0.002 | 0.509 ± 0.004 | -0.00915 ± 0.003 | -0.00964 ± 0.003 | 0.013 | 0.001 | +0.14 | -0.02 | 57 |
| beta10000_h2 | id+neg1 | [2, 2]/[1.0, 0.5] | y | 0.273 ± 0.07 | 1.06 ± 0.02 (1.99) | 0/4 | 0.0219 ± 0.004 | 0.797 ± 0.02 | 0.516 ± 0.01 | 0.466 ± 0.02 | 0.032 ± 0.02 | 0.0339 ± 0.02 | 0.013 | 0.001 | +0.12 | +0.01 | 57 |
| beta10000_h2 | relu | [2, 2]/[1.0, 0.5] | y | 0.0377 ± 0.005 | 1.15 ± 0.02 (1.99) | 0/4 | 0.0529 ± 0.006 | 0.784 ± 0.02 | 1 ± 0 | 0 ± 0 | -0.176 ± 0.05 | -0.188 ± 0.05 | 0.013 | 0.001 | -0.41 | +0.01 | 51 |
| beta10000_h2 | tanh+neg1 | [2, 2]/[1.0, 0.5] | y | 0.0538 ± 0.01 | 1.27 ± 0.02 (1.99) | 0/4 | 0.0336 ± 0.0006 | 0.719 ± 0.02 | 0.494 ± 0.008 | 0.508 ± 0.009 | -0.013 ± 0.008 | -0.0135 ± 0.009 | 0.013 | 0.001 | -0.23 | -0.01 | 65 |

## Stage rate: rate_lambda scan at weight_lambda 1, beta 1e4

- h = 0.5, except rate_lambda 1e3, where h = 0.2.
- Activation settings: the PI's three, plus id and tanh at neg_lambda = 10 rate_lambda
  (absent at rate_lambda 0.1, where that is the PI's 1).

| run | phi | dims/radii | fin | fit (mse/signal) | q̂1/q̂0 (pred) | dropped | off-block | mixing | nonneg | neg/mean abs rate | b/b* | b/b_emp | shift frac | prior/rate | drift mse | drift q | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rate0.1 | id+neg1 | [2, 2]/[1.0, 0.5] | y | 0.000233 ± 4e-05 | 0.979 ± 0.04 (1.01) | 0/4 | 0.0921 ± 0.02 | 0.801 ± 0.01 | 0.583 ± 0.01 | 0.355 ± 0.01 | 0.136 ± 0.02 | 0.147 ± 0.02 | 1.3e+02 | 10 | +0.05 | +0.03 | 169 |
| rate0.1 | relu | [2, 2]/[1.0, 0.5] | y | 0.000498 ± 5e-05 | 1.04 ± 0.04 (1.01) | 0/4 | 0.0812 ± 0.02 | 0.784 ± 0.007 | 1 ± 0 | 0 ± 0 | 0.803 ± 0.03 | 0.858 ± 0.03 | 1.3e+02 | 10 | +0.02 | +0.00 | 162 |
| rate0.1 | tanh+neg1 | [2, 2]/[1.0, 0.5] | y | 0.00217 ± 9e-05 | 1.21 ± 0.05 (1.01) | 0/4 | 0.0837 ± 0.01 | 0.687 ± 0.01 | 0.524 ± 0.01 | 0.468 ± 0.02 | 0.0426 ± 0.02 | 0.0443 ± 0.02 | 1.3e+02 | 10 | +0.00 | +0.02 | 171 |
| rate1 | id+neg1 | [2, 2]/[1.0, 0.5] | y | 0.000235 ± 4e-05 | 1 ± 0.04 (1.1) | 0/4 | 0.0921 ± 0.02 | 0.802 ± 0.01 | 0.556 ± 0.01 | 0.403 ± 0.007 | 0.0654 ± 0.03 | 0.0707 ± 0.03 | 13 | 1 | +0.06 | +0.03 | 164 |
| rate1 | relu | [2, 2]/[1.0, 0.5] | y | 0.000594 ± 5e-05 | 1.1 ± 0.04 (1.1) | 0/4 | 0.0809 ± 0.02 | 0.773 ± 0.008 | 1 ± 0 | 0 ± 0 | 0.731 ± 0.02 | 0.779 ± 0.02 | 13 | 1 | +0.03 | -0.00 | 165 |
| rate1 | tanh+neg1 | [2, 2]/[1.0, 0.5] | y | 0.00218 ± 9e-05 | 1.23 ± 0.05 (1.1) | 0/4 | 0.0833 ± 0.01 | 0.689 ± 0.01 | 0.523 ± 0.01 | 0.468 ± 0.02 | 0.0407 ± 0.02 | 0.0423 ± 0.02 | 13 | 1 | +0.01 | +0.02 | 168 |
| rate1 | id+neg10 | [2, 2]/[1.0, 0.5] | y | 0.000239 ± 4e-05 | 1.05 ± 0.04 (1.1) | 0/4 | 0.0923 ± 0.02 | 0.804 ± 0.01 | 0.737 ± 0.01 | 0.149 ± 0.01 | 0.338 ± 0.02 | 0.353 ± 0.03 | 13 | 1 | +0.03 | +0.03 | 150 |
| rate1 | tanh+neg10 | [2, 2]/[1.0, 0.5] | y | 0.00203 ± 7e-05 | 1.25 ± 0.06 (1.1) | 0/4 | 0.0894 ± 0.01 | 0.689 ± 0.02 | 0.59 ± 0.01 | 0.359 ± 0.02 | 0.118 ± 0.02 | 0.123 ± 0.02 | 13 | 1 | -0.01 | +0.03 | 153 |
| rate10 | id+neg1 | [2, 2]/[1.0, 0.5] | y | 0.000256 ± 4e-05 | 1.2 ± 0.03 (1.52) | 0/4 | 0.0899 ± 0.02 | 0.803 ± 0.01 | 0.512 ± 0.02 | 0.476 ± 0.02 | 0.0299 ± 0.02 | 0.0312 ± 0.02 | 1.3 | 0.1 | +0.07 | +0.04 | 164 |
| rate10 | relu | [2, 2]/[1.0, 0.5] | y | 0.00127 ± 8e-05 | 1.28 ± 0.06 (1.52) | 0/4 | 0.0962 ± 0.02 | 0.708 ± 0.01 | 1 ± 0 | 0 ± 0 | 0.488 ± 0.02 | 0.516 ± 0.02 | 1.3 | 0.1 | +0.03 | -0.04 | 167 |
| rate10 | tanh+neg1 | [2, 2]/[1.0, 0.5] | y | 0.00231 ± 6e-05 | 1.43 ± 0.06 (1.52) | 0/4 | 0.0801 ± 0.01 | 0.701 ± 0.01 | 0.514 ± 0.01 | 0.479 ± 0.02 | 0.0203 ± 0.01 | 0.0214 ± 0.01 | 1.3 | 0.1 | +0.02 | +0.04 | 171 |
| rate10 | id+neg100 | [2, 2]/[1.0, 0.5] | y | 0.000281 ± 4e-05 | 1.39 ± 0.03 (1.52) | 0/4 | 0.0882 ± 0.02 | 0.789 ± 0.01 | 0.788 ± 0.01 | 0.0977 ± 0.008 | 0.356 ± 0.02 | 0.386 ± 0.02 | 1.3 | 0.1 | +0.06 | +0.04 | 150 |
| rate10 | tanh+neg100 | [2, 2]/[1.0, 0.5] | y | 0.00161 ± 3e-05 | 1.32 ± 0.03 (1.52) | 0/4 | 0.0893 ± 0.01 | 0.697 ± 0.02 | 0.723 ± 0.008 | 0.178 ± 0.007 | 0.267 ± 0.02 | 0.285 ± 0.02 | 1.3 | 0.1 | -0.04 | +0.03 | 153 |
| rate100 | id+neg1 | [2, 2]/[1.0, 0.5] | y | 0.000375 ± 5e-05 | 1.74 ± 0.02 (1.91) | 0/4 | 0.0704 ± 0.01 | 0.779 ± 0.01 | 0.483 ± 0.01 | 0.515 ± 0.02 | -0.0162 ± 0.02 | -0.0169 ± 0.02 | 0.13 | 0.01 | +0.08 | +0.03 | 164 |
| rate100 | relu | [2, 2]/[1.0, 0.5] | y | 0.00208 ± 0.0001 | 1.14 ± 0.01 (1.91) | 0/4 | 0.0867 ± 0.01 | 0.727 ± 0.02 | 1 ± 0 | 0 ± 0 | 0.00126 ± 0.01 | 0.00127 ± 0.01 | 0.13 | 0.01 | +0.07 | +0.02 | 165 |
| rate100 | tanh+neg1 | [2, 2]/[1.0, 0.5] | y | 0.00178 ± 2e-05 | 1.8 ± 0.01 (1.91) | 0/4 | 0.0667 ± 0.01 | 0.724 ± 0.01 | 0.49 ± 0.01 | 0.512 ± 0.01 | -0.0133 ± 0.02 | -0.0136 ± 0.02 | 0.13 | 0.01 | +0.00 | +0.03 | 170 |
| rate100 | id+neg1000 | [2, 2]/[1.0, 0.5] | y | 0.000563 ± 4e-05 | 1.85 ± 0.02 (1.91) | 0/4 | 0.0593 ± 0.01 | 0.708 ± 0.01 | 0.792 ± 0.005 | 0.0904 ± 0.003 | 0.36 ± 0.008 | 0.377 ± 0.009 | 0.13 | 0.01 | +0.03 | +0.02 | 150 |
| rate100 | tanh+neg1000 | [2, 2]/[1.0, 0.5] | y | 0.00122 ± 3e-05 | 1.76 ± 0.04 (1.91) | 0/4 | 0.0659 ± 0.01 | 0.678 ± 0.009 | 0.781 ± 0.004 | 0.109 ± 0.003 | 0.343 ± 0.008 | 0.362 ± 0.009 | 0.13 | 0.01 | -0.03 | +0.02 | 155 |
| rate1000 | id+neg1 | [2, 2]/[1.0, 0.5] | y | 0.00135 ± 7e-05 | 1.93 ± 0.03 (1.99) | 0/4 | 0.0385 ± 0.01 | 0.775 ± 0.01 | 0.491 ± 0.004 | 0.509 ± 0.005 | -0.0106 ± 0.004 | -0.0115 ± 0.005 | 0.013 | 0.001 | +0.03 | +0.01 | 166 |
| rate1000 | relu | [2, 2]/[1.0, 0.5] | y | 0.00366 ± 0.0002 | 1.56 ± 0.05 (1.99) | 0/4 | 0.083 ± 0.02 | 0.765 ± 0.02 | 1 ± 0 | 0 ± 0 | -0.0399 ± 0.002 | -0.0424 ± 0.002 | 0.013 | 0.001 | -0.04 | -0.01 | 162 |
| rate1000 | tanh+neg1 | [2, 2]/[1.0, 0.5] | y | 0.00171 ± 0.0001 | 1.93 ± 0.03 (1.99) | 0/4 | 0.0429 ± 0.01 | 0.768 ± 0.01 | 0.492 ± 0.004 | 0.508 ± 0.005 | -0.0103 ± 0.005 | -0.0109 ± 0.006 | 0.013 | 0.001 | +0.01 | +0.02 | 168 |
| rate1000 | id+neg10000 | [2, 2]/[1.0, 0.5] | y | 0.00304 ± 0.0001 | 1.88 ± 0.03 (1.99) | 0/4 | 0.0299 ± 0.007 | 0.644 ± 0.009 | 0.798 ± 0.001 | 0.0856 ± 0.001 | 0.366 ± 0.002 | 0.387 ± 0.002 | 0.013 | 0.001 | -0.00 | +0.01 | 150 |
| rate1000 | tanh+neg10000 | [2, 2]/[1.0, 0.5] | y | 0.00338 ± 0.0002 | 1.86 ± 0.03 (1.99) | 0/4 | 0.0326 ± 0.008 | 0.631 ± 0.009 | 0.794 ± 0.001 | 0.0905 ± 0.0009 | 0.364 ± 0.002 | 0.387 ± 0.003 | 0.013 | 0.001 | -0.00 | +0.01 | 154 |

## Stage neg: rate_lambda 1e3, weight_lambda 1, beta 1e5; neg_lambda 1e4 (h = 2) and 1e5 (h = 0.2)

| run | phi | dims/radii | fin | fit (mse/signal) | q̂1/q̂0 (pred) | dropped | off-block | mixing | nonneg | neg/mean abs rate | b/b* | b/b_emp | shift frac | prior/rate | drift mse | drift q | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| beta1e5_neg10000 | id+neg10000 | [2, 2]/[1.0, 0.5] | y | 0.0341 ± 0.02 | 1.01 ± 0.01 (1.99) | 0/4 | 0.0194 ± 0.003 | 0.232 ± 0.008 | 0.776 ± 0.004 | 0.0954 ± 0.004 | 0.399 ± 0.008 | 0.412 ± 0.009 | 0.013 | 0.001 | -0.32 | -0.00 | 199 |
| beta1e5_neg10000 | tanh+neg10000 | [2, 2]/[1.0, 0.5] | y | 0.00902 ± 0.003 | 0.992 ± 0.01 (1.99) | 0/4 | 0.0144 ± 0.002 | 0.28 ± 0.02 | 0.811 ± 0.002 | 0.0762 ± 0.001 | 0.46 ± 0.004 | 0.478 ± 0.006 | 0.013 | 0.001 | -0.31 | -0.00 | 172 |
| beta1e5_neg100000 | id+neg100000 | [2, 2]/[1.0, 0.5] | y | 0.000143 ± 2e-05 | 1.94 ± 0.01 (1.99) | 0/4 | 0.0167 ± 0.004 | 0.453 ± 0.01 | 0.934 ± 0.001 | 0.0103 ± 0.0003 | 0.631 ± 0.005 | 0.665 ± 0.004 | 0.013 | 0.001 | -0.19 | +0.01 | 200 |
| beta1e5_neg100000 | tanh+neg100000 | [2, 2]/[1.0, 0.5] | y | 0.00024 ± 2e-05 | 1.98 ± 0.02 (1.99) | 0/4 | 0.0176 ± 0.005 | 0.429 ± 0.01 | 0.931 ± 0.001 | 0.0118 ± 0.0003 | 0.634 ± 0.006 | 0.666 ± 0.006 | 0.013 | 0.001 | -0.21 | +0.01 | 175 |

## Stage spectra: all three spectra at B = 8, rate_lambda 1e3, weight_lambda 1, h = 0.2

- "preset": beta 1e4 and the PI's activation settings.
- "neg1e5": beta 1e5, with id and tanh at neg_lambda 1e5.
- No monitor (monitor_int 0).

| run | phi | dims/radii | fin | fit (mse/signal) | q̂1/q̂0 (pred) | dropped | off-block | mixing | nonneg | neg/mean abs rate | b/b* | b/b_emp | shift frac | prior/rate | drift mse | drift q | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| iso_preset | id+neg1 | [4]/[1.0] | y | 0.00119 ± 7e-05 | 1 ± 0 (1) | 0/8 | 0 ± 0 | 0 ± 0 | 0.495 ± 0.003 | 0.505 ± 0.003 | -0.00763 ± 0.002 | -0.00785 ± 0.002 | 0.0034 | 0.001 | -0.08 | +0.00 | 194 |
| iso_preset | relu | [4]/[1.0] | y | 0.0034 ± 0.0001 | 1 ± 0 (1) | 0/8 | 0 ± 0 | 0 ± 0 | 1 ± 0 | 0 ± 0 | -0.0588 ± 0.01 | -0.0604 ± 0.01 | 0.0034 | 0.001 | -0.06 | +0.00 | 170 |
| iso_preset | tanh+neg1 | [4]/[1.0] | y | 0.00144 ± 8e-05 | 1 ± 0 (1) | 0/8 | 0 ± 0 | 0 ± 0 | 0.496 ± 0.002 | 0.505 ± 0.003 | -0.00778 ± 0.003 | -0.00808 ± 0.003 | 0.0034 | 0.001 | -0.07 | +0.00 | 179 |
| iso_neg1e5 | id+neg100000 | [4]/[1.0] | y | 0.000135 ± 8e-06 | 1 ± 0 (1) | 0/8 | 0 ± 0 | 0 ± 0 | 0.939 ± 0.0005 | 0.00993 ± 0.0001 | 0.642 ± 0.001 | 0.666 ± 0.001 | 0.0034 | 0.001 | -0.29 | +0.00 | 196 |
| iso_neg1e5 | relu | [4]/[1.0] | y | 0.000414 ± 3e-05 | 1 ± 0 (1) | 0/8 | 0 ± 0 | 0 ± 0 | 1 ± 0 | 0 ± 0 | -0.0379 ± 0.006 | -0.039 ± 0.006 | 0.0034 | 0.001 | -0.31 | +0.00 | 167 |
| iso_neg1e5 | tanh+neg100000 | [4]/[1.0] | y | 0.000223 ± 9e-06 | 1 ± 0 (1) | 0/8 | 0 ± 0 | 0 ± 0 | 0.937 ± 0.0005 | 0.0115 ± 0.0001 | 0.635 ± 0.001 | 0.657 ± 0.001 | 0.0034 | 0.001 | -0.26 | +0.00 | 179 |
| two-lambda_preset | id+neg1 | [2, 2]/[1.0, 0.5] | y | 0.00128 ± 6e-05 | 1.94 ± 0.02 (1.99) | 0/8 | 0.0351 ± 0.006 | 0.758 ± 0.01 | 0.495 ± 0.002 | 0.505 ± 0.003 | -0.00874 ± 0.002 | -0.00938 ± 0.002 | 0.013 | 0.001 | -0.09 | +0.01 | 217 |
| two-lambda_preset | relu | [2, 2]/[1.0, 0.5] | y | 0.00359 ± 0.0001 | 1.61 ± 0.04 (1.99) | 0/8 | 0.0802 ± 0.01 | 0.751 ± 0.02 | 1 ± 0 | 0 ± 0 | -0.0443 ± 0.006 | -0.0467 ± 0.007 | 0.013 | 0.001 | -0.07 | -0.02 | 191 |
| two-lambda_preset | tanh+neg1 | [2, 2]/[1.0, 0.5] | y | 0.0016 ± 7e-05 | 1.94 ± 0.02 (1.99) | 0/8 | 0.0382 ± 0.006 | 0.75 ± 0.01 | 0.495 ± 0.002 | 0.505 ± 0.003 | -0.00826 ± 0.003 | -0.00875 ± 0.003 | 0.013 | 0.001 | -0.09 | +0.01 | 194 |
| two-lambda_neg1e5 | id+neg100000 | [2, 2]/[1.0, 0.5] | y | 0.00014 ± 8e-06 | 1.96 ± 0.01 (1.99) | 0/8 | 0.0165 ± 0.002 | 0.447 ± 0.01 | 0.935 ± 0.0008 | 0.0103 ± 0.0001 | 0.635 ± 0.003 | 0.667 ± 0.003 | 0.013 | 0.001 | -0.32 | +0.01 | 218 |
| two-lambda_neg1e5 | relu | [2, 2]/[1.0, 0.5] | y | 0.00048 ± 3e-05 | 1.73 ± 0.03 (1.99) | 0/8 | 0.0491 ± 0.01 | 0.734 ± 0.02 | 1 ± 0 | 0 ± 0 | -0.0406 ± 0.004 | -0.0432 ± 0.005 | 0.013 | 0.001 | -0.26 | +0.05 | 194 |
| two-lambda_neg1e5 | tanh+neg100000 | [2, 2]/[1.0, 0.5] | y | 0.000238 ± 1e-05 | 1.99 ± 0.02 (1.99) | 0/8 | 0.0187 ± 0.003 | 0.422 ± 0.01 | 0.931 ± 0.0006 | 0.0116 ± 0.0002 | 0.635 ± 0.003 | 0.668 ± 0.003 | 0.013 | 0.001 | -0.28 | +0.00 | 196 |
| two-d_preset | id+neg1 | [2, 4]/[1.0, 1.0] | y | 0.00214 ± 0.0001 | 1.2 ± 0.02 (1.03) | 0/8 | 0.0307 ± 0.003 | 0.763 ± 0.01 | 0.499 ± 0.001 | 0.501 ± 0.002 | -0.00247 ± 0.002 | -0.00269 ± 0.002 | 0.0051 | 0.001 | -0.03 | +0.00 | 221 |
| two-d_preset | relu | [2, 4]/[1.0, 1.0] | y | 0.00717 ± 0.0001 | 1.14 ± 0.02 (1.03) | 0/8 | 0.0663 ± 0.006 | 0.761 ± 0.01 | 1 ± 0 | 0 ± 0 | -0.0106 ± 0.003 | -0.0117 ± 0.004 | 0.0051 | 0.001 | -0.06 | -0.01 | 196 |
| two-d_preset | tanh+neg1 | [2, 4]/[1.0, 1.0] | y | 0.00281 ± 0.0001 | 1.21 ± 0.02 (1.03) | 0/8 | 0.0324 ± 0.003 | 0.743 ± 0.01 | 0.499 ± 0.001 | 0.502 ± 0.002 | -0.0029 ± 0.002 | -0.00328 ± 0.002 | 0.0051 | 0.001 | -0.01 | -0.00 | 196 |
| two-d_neg1e5 | id+neg100000 | [2, 4]/[1.0, 1.0] | y | 0.000248 ± 2e-05 | 1.19 ± 0.008 (1.03) | 0/8 | 0.0143 ± 0.001 | 0.501 ± 0.01 | 0.943 ± 0.0005 | 0.01 ± 7e-05 | 0.56 ± 0.002 | 0.621 ± 0.001 | 0.0051 | 0.001 | -0.28 | -0.01 | 222 |
| two-d_neg1e5 | relu | [2, 4]/[1.0, 1.0] | y | 0.00143 ± 7e-05 | 1.15 ± 0.02 (1.03) | 0/8 | 0.0384 ± 0.004 | 0.756 ± 0.01 | 1 ± 0 | 0 ± 0 | -0.0105 ± 0.003 | -0.0116 ± 0.003 | 0.0051 | 0.001 | -0.28 | +0.01 | 197 |
| two-d_neg1e5 | tanh+neg100000 | [2, 4]/[1.0, 1.0] | y | 0.000494 ± 8e-06 | 1.18 ± 0.007 (1.03) | 0/8 | 0.0169 ± 0.002 | 0.485 ± 0.01 | 0.936 ± 0.0004 | 0.013 ± 7e-05 | 0.55 ± 0.003 | 0.609 ± 0.002 | 0.0051 | 0.001 | -0.27 | -0.01 | 194 |

Per-sector weight ratios q^_a / (scale q_a) (each predicted 1), member means:
- two-lambda preset: id (1.02, 0.995), relu (1.18, 0.95), tanh (1.02, 0.995).
- two-lambda neg1e5: id (1.01, 1.00), relu (1.12, 0.97), tanh (1.00, 1.00).
- two-d preset: id (0.92, 1.07), relu (0.95, 1.04), tanh (0.92, 1.07).
- two-d neg1e5: id (0.93, 1.07), relu (0.94, 1.05), tanh (0.93, 1.06).

Block anisotropy (predicted 0): 0.02 to 0.12, largest for relu. No setting has a silent
neuron.

## Seed similarity against the split-half null

Final states of the spectra stage, B = 8, kappa = 10, 50 splits, split seed 0
(`fct.toy_analysis.split_half_similarity`):
- within: two random halves of one member's neurons;
- between: a half of one member against a half of another, at the same size.

| run, setting | sector | d | within (null) | between seeds | between - within |
|---|---|---|---|---|---|
| iso_preset, id + neg 1 | 0 | 4 | 0.332 ± 0.008 | 0.373 ± 0.003 | +0.041 |
| iso_preset, relu | 0 | 4 | 0.297 ± 0.01 | 0.39 ± 0.003 | +0.093 |
| iso_neg1e5, id + neg 1e5 | 0 | 4 | 0.313 ± 0.009 | 0.378 ± 0.004 | +0.066 |
| two-lambda_preset, id + neg 1 | 0 | 2 | 0.705 ± 0.01 | 0.756 ± 0.005 | +0.051 |
| | 1 | 2 | 0.712 ± 0.01 | 0.73 ± 0.006 | +0.018 |
| two-lambda_neg1e5, id + neg 1e5 | 0 | 2 | 0.651 ± 0.02 | 0.706 ± 0.006 | +0.054 |
| | 1 | 2 | 0.594 ± 0.02 | 0.68 ± 0.005 | +0.086 |
| two-d_neg1e5, id + neg 1e5 | 0 | 2 | 0.58 ± 0.02 | 0.657 ± 0.006 | +0.077 |
| | 1 | 4 | 0.267 ± 0.01 | 0.341 ± 0.003 | +0.074 |

SEs: within over the 8 members; between over the 56 ordered pairs, which are not independent,
so its SE is optimistic.

In every setting checked, between - within is +0.02 to +0.09.

A caveat on reading these: two halves of one member are complementary, since together they
make the member's Q~, which the energy drives toward isotropy within a sector. This may lower
`within` relative to two independent draws of one arrangement. The size of that effect was
not measured.

## GPU time

- Training wall time, summed over settings: probe 6 min, lr 14 min, rate 62 min, neg 12 min,
  spectra 59 min; 2.5 h in all.
- A first spectra attempt was stopped after about 7 minutes, because the MIR monitor refused
  the one-sector spectrum. It ran six processes, so about 0.7 h more of process time.
- Up to six processes shared the GPU at once, so the elapsed time was about 1.5 h.
