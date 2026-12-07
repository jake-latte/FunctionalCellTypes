---
type: data-science
complexity: simple
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# toy_adam: the energy minimum (MAP) of the `toy` objective, by Adam

Item toy-adam-preset: an Adam twin of the `toy` preset (`fct/presets/toy_adam.json`, and
`toy_adam_tiny.json` mirroring `toy_tiny`). `toy` samples the law exp(-beta L) with SGLD;
`toy_adam` finds the minimum of the same L, the MAP. latex/article/appendix/toy.tex is about
energy minima, so this is the run its predictions are stated for.

## The mapping

The loss divides every penalty by beta (`fct.train.loss_coefficients`: weight_lambda / (2 beta),
rate_lambda / (2 beta), neg_lambda / (2 beta), 1 / (2 beta bias_var)), so under SGLD only the fit
carries beta in the law. Adam's beta is 1 (`fct.config.law_beta`). The same L under Adam
therefore needs every penalty divided by the SGLD beta (1e5) and bias_var multiplied by it:

| field | toy (SGLD, beta 1e5) | toy_adam (Adam, beta 1) | loss coefficient (both) |
|---|---|---|---|
| weight_lambda | 1 | 1e-5 | 5e-6 |
| rate_lambda | 1e3 | 1e-2 | 5e-3 |
| neg_lambda (id, tanh) | 1e5 | 1 | 0.5 |
| bias_var | 1 | 1e5 | 5e-6 |

Checked in code, not by hand: `test_every_setting_carries_the_sgld_settings_loss` compares, for
each of the 9 settings of `toy`/`toy_adam` and of `toy_tiny`/`toy_adam_tiny`, the
`loss_coefficients` (equal to rel 1e-12) and each raw field (Adam's = SGLD's / beta).

Everything else is `toy`'s: the 3 spectra x linked activation axis, N 64, B 8, net.bias, online
batch 256, P 4096, D_out = K, the seeds, no monitor, lr 0.003125. No samples (sample_start 0,
sample_int 0, member_noise false).

`toy_adam` is the PI's run of 2026-12-07 (ROOT `toy-adam`, made with `exp init --preset toy`
and the --set/--axis overrides above) with one change, n_epochs 1.2e6 instead of 2e5, for
relu's slow mixing (below). `test_the_full_twin_is_the_pis_run_made_longer` pins that: with
n_epochs set back to 2e5 the preset is `same_experiment` as the PI's derivation, the
`sgld_step_version` marker it inherited from `toy` included (at 2e5 its exp hash and all 9
train hashes equal those of `toy-adam/exp.json`, checked read-only).

## Run length: the evidence

`scripts/toy_adam_convergence.py` trains every activation setting of one spectrum with the
preset's own training (`train_from_config`) and a monitor that measures every member 100 times
along the run on the evaluation set: the fit (mse / mean y^2), q^1/q^0, the off-block mass,
the mixing summary, the non-negative fraction, median b/b*, and each penalty part as the loss
carries it. `settle` reports per measure the end mean (second half), the jitter (sd / mean
there), a drift (last-quarter mean minus third-quarter mean, in sds: about 0 for jitter,
1.73 for a straight ramp) and the step from which it stays in its end band (mean ± max(3 sd,
1%)).

Runs (local RTX 4500, two or three at once, 2.1-2.6 ms/step): two-lambda and two-d, all three
activations, 2e5 steps; relu at both spectra, 1e6 steps; two-lambda id at lr 0.001 and relu at
lr 0.01, 2e5 steps.

### id and tanh: on the plateau by 1.2e5

Settled-by step (drift in sds in brackets) at lr 0.003125:

| measure | two-lambda id | two-lambda tanh | two-d id | two-d tanh |
|---|---|---|---|---|
| fit | 1e4 (+0.07) | 1.4e4 (-0.75) | 1e4 (-0.11) | 1e5 (-0.50) |
| q^1/q^0 | 1.2e4 (+0.39) | 1.2e4 (+0.33) | 8e3 (-0.03) | 8e3 (+0.27) |
| off-block | 1.4e4 (+0.09) | 1.4e4 (+0.24) | 5.6e4 (+0.30) | 1.2e4 (+0.28) |
| mixing | 1.8e4 (-0.16) | 1.6e4 (-0.05) | 4.4e4 (-0.15) | 1.22e5 (+0.30) |
| non-negative | 8e3 (+0.49) | 4e3 (-0.21) | 6e3 (-0.22) | 4e3 (-0.02) |
| b/b* | 1.6e4 (+0.14) | 1.4e4 (+0.17) | 1.6e4 (+0.01) | 1.6e4 (-0.03) |
| weight_l2 | 1.2e4 | 1.4e4 | 1.2e4 | 1.4e4 |
| bias_l2 | 9.8e4 (-1.29) | 8.6e4 (-0.86) | 8.2e4 (-0.53) | 4.4e4 (-0.09) |

The late settles of two-d tanh's fit and mixing are jitter crossing the band (drift 0.3-0.5),
not a trend. bias_l2 (|b|^2 + |c|^2, almost all |b|^2 at the end: 3.51 against 0.004 at
two-lambda id) falls slowly to about 1e5 and is flat after.

End values (mean over the second half, member mean; SGLD `toy-exp` end state in brackets):

| | fit | q^1/q^0 (pred) | off-block | mixing | non-neg | b/b* |
|---|---|---|---|---|---|---|
| two-lambda id | 4.0e-5 (6.8e-5) | 1.977 (1.97), pred 1.99 | 0.0018 (0.017) | 0.014 (0.236) | 0.925 (0.933) | 0.742 (0.672) |
| two-lambda tanh | 7.1e-5 (1.3e-4) | 2.00 (1.94) | 0.0018 (0.018) | 0.015 (0.233) | 0.924 (0.929) | 0.740 (0.679) |
| two-d id | 7.6e-5 (1.2e-4) | 1.154 (1.18), pred 1.03 | 0.0023 (0.026) | 0.020 (0.215) | 0.934 (0.938) | 0.644 (0.600) |
| two-d tanh | 1.5e-4 (2.3e-4) | 1.134 (1.15) | 0.0023 (0.022) | 0.020 (0.199) | 0.932 (0.934) | 0.637 (0.61) |

Penalty levels (two-lambda id, Adam end / SGLD logged mean late in `toy-exp`): weight_l2 5854 /
6047, rate_l2 5.09 / 5.23, neg_l2 0.0071 / 0.0079, bias_l2 3.5 / 5.7.

### relu: the mixing drifts

relu's fit, q^1/q^0, off-block mass, b/b* and penalties settle by 2e4, but its mixing (and
q^1/q^0 at two-lambda, by 0.01) keeps falling. 1e6-step runs:

| step | 5e4 | 1e5 | 2e5 | 4e5 | 6e5 | 7.5e5 | 8.5e5 | 1e6 |
|---|---|---|---|---|---|---|---|---|
| two-lambda relu mixing | 0.689 | 0.670 | 0.639 | 0.604 | 0.593 | 0.588 | 0.587 | 0.587 |
| two-d relu mixing | 0.739 | 0.737 | 0.733 | 0.724 | 0.714 | 0.706 | 0.700 | 0.692 |

- two-lambda: on its plateau, 0.587, from 7.5e5 (flat to ±0.001 to 1e6).
- two-d: falling by about 0.0025 per 5e4 at 1e6, no sign of slowing; every loss part is flat to
  four digits meanwhile, so this is a nearly flat direction of L. No run length in budget
  reaches its end.
- lr 0.01 at two-lambda: 0.708 at 2e4, 0.635 at 2e5, against 0.702 and 0.639 at lr 0.003125:
  the drift is not limited by the lr.

### The choice: n_epochs 1.2e6, save_int 1e4

- 10x the id/tanh plateau (1.2e5), 1.6x relu's two-lambda plateau (7.5e5).
- relu at two-d stays unconverged (caveat in the description).
- save_int 1e4: at most 1e4 steps (110 s at 11 ms/step) lost to a walltime kill.

### Minibatch jitter

Adam at a fixed lr does not settle on the minimum; the member mean jitters around it. Over the
second half of each run: fit 0.7-4%, mixing 3-6% (id, tanh), off-block mass 7-14%, q^1/q^0 and
the non-negative fraction below 0.1%, b/b* about 0.1%, the weight and rate penalties 0.01-0.1%,
the negativity penalty 0.5-0.9%. The jitter also sets a floor on the small measures: at lr 0.001
(two-lambda id) the mixing ends at 0.0089 and the off-block mass at 0.0012, against 0.0138 and
0.0018 at lr 0.003125, while the fit, q^1/q^0, the non-negative fraction, b/b* and the weight,
rate and negativity penalties agree within 4% (the fit) and 0.5% (the rest); the hidden-bias
norm is still falling at 2e5 at the lower lr (3.62 against 3.52). Against toy.tex's 0 these floors
matter only at the 0.01 level, and against SGLD's 0.2 mixing not at all. No lr schedule exists;
none was added.

## The PI's run (toy-adam, 2e5 steps)

- id and tanh (settings 0, 2, 3, 5, 6, 8): converged at 2e5 by the evidence above; usable as the
  minimum.
- relu (settings 1, 4, 7): the mixing is not at its plateau at 2e5 (two-lambda 0.639 against
  0.587; two-d 0.733 and still falling), and q^1/q^0 at two-lambda is 0.01 high. Everything
  else of relu is settled.
- `exp extend` grows B only, and n_epochs is in every train hash, so the PI's settings cannot be
  continued: a longer run needs a new ROOT. To redo only relu, submit indices 1, 4 and 7 of a
  `toy_adam` ROOT (below).

## SLURM commands for the PI (not submitted)

From the project root (`toy-adam-2` is a suggested new ROOT; `toy-adam` holds the PI's run):

    .venv/bin/python -m fct exp init toy-adam-2 --preset toy_adam
    bash jobs/fct_exp.sh toy-adam-2 --submit

Only the relu settings:

    bash jobs/fct_exp.sh toy-adam-2 --submit --index 1
    bash jobs/fct_exp.sh toy-adam-2 --submit --index 4
    bash jobs/fct_exp.sh toy-adam-2 --submit --index 7

Expected time: 1.2e6 steps at 11 ms/step (the slow end) is 3.7 h per setting, 33 GPU-hours for
all 9 (11 h for relu alone). The PI's `toy-adam` tasks ran at 4.5-12 ms/step (checkpoint
times), so 1.5-4 h per setting. With 4 tasks at once (the default) the array takes three
waves, about 11 h elapsed at 11 ms/step.

Verified with a dry run on a scratch ROOT (`tmp/toy-adam-dry`, `exp init --preset toy_adam`):
`--dry-run` printed `sbatch --array=0-8%4 ... jobs/fct_exp.sh <ROOT>`, each task
`python -m fct exp run <ROOT> --index $SLURM_ARRAY_TASK_ID --stage train`; `--status` listed
the 9 settings missing, -/8 members each.

## The notebook on Adam runs

`notebooks/build_toy.py` runs on an Adam ROOT unchanged in its cells. The sections that read
the chain or the SGLD noise say why they do not apply:
- the load text: "this run draws no chain samples (train.sample_int 0): Adam converges to one
  point, the minimum of the loss (...)", also for a partial setting (read from its latest
  checkpoint);
- MIR over the chain samples and the chain drift: the same reason, no figure;
- effective temperature: "does not apply: ... this run is optimised by Adam, which injects
  none";
- the seed comparison reads the end states only.
The intro says the notebook reads an SGLD (`toy`) or an Adam (`toy_adam`) run. Tests:
`toy_adam_tiny_root` (a done and a partial setting) in tests/test_toy_report.py and
tests/test_toy_view.py.

Checked on:
- a `toy_adam_tiny` ROOT trained through the CLI (all 9 settings): every section ran;
- the PI's `toy-adam` ROOT, read-only: iso / id (done) and two-lambda / id (partial at step
  150000, labelled PARTIAL in the load text and every title). `find -newer` afterwards listed
  only the running jobs' checkpoints.

## Files

- fct/presets/toy_adam.json, toy_adam_tiny.json; tests/fixtures/preset_hashes.json (two entries
  appended); PACKAGED and NOT_PYTHON_ERA_TEXT.
- tests/test_toy_adam_presets.py: values, the mapping per setting, the PI-run derivation, the
  schedule, the walltime at 11 ms/step, the tiny twin through the CLI.
- scripts/toy_adam_convergence.py: the convergence runs and tables.
- fct/toy_view.py (`no_samples_reason`, `load_text`), fct/toy_report.py (MIR, chain,
  temperature), notebooks/build_toy.py and toy.ipynb (intro).

## Merge (2026-12-07)
Review: merge. Independently confirmed on the PI's toy-adam (cluster, 2e5 steps): Adam mixing / off-block mass is
0.014 / 0.002 (two-lambda id), 0.015 / 0.002 (tanh), 0.020 / 0.002 (two-d id and tanh), against SGLD's 0.20-0.24 /
0.017-0.026. Mixing as "thermal" is inferred, not shown: the direct test is SGLD at a larger beta (thermal mixing
should fall roughly as beta^-1/2). Adam's 0.014 is a floor set by minibatch jitter (0.009 at lr 1e-3).
Recommended use: the PI's toy-adam is the converged minimum for id and tanh (settings 0, 2, 3, 5, 6, 8). Only relu at
two-lambda and two-d (indices 4 and 7) needs the 1.2e6-step preset in a new ROOT; iso relu (index 1) was not checked
for convergence and is optional. Low follow-ups: observed cluster speed 4.8-13.5 ms/step (1.6-4.5 h per setting, still
inside 8 h; the test's 11 ms premise is optimistic); no automated notebook test on an Adam ROOT; the ExpConfig comment
on sgld_step_version is stale for toy_adam; minor nits.
