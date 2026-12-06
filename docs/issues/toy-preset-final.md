---
type: data-science
complexity: simple
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# The final toy preset, its run length, and the SLURM commands (T5b)

Item T5b of `docs/issues/toy-program.md`:
- put the PI's chosen values into `toy` and `toy_tiny`;
- choose the run length from evidence;
- write the SLURM commands for the PI, and the plan of the results note that follows the run.

T5a (`docs/issues/toy-preset.md`) built the presets and did the tuning.

## PI decisions used (2026-12-06)

- neg_lambda 1e5 for id and tanh (relu keeps 0), with beta 1e5.
- rate_lambda 1e3, weight_lambda 1.
- SGLD step h = N lr = 0.2 (lr 0.003125 at N = 64). The tuning measured T_eff beta = 1.00-1.01
  there.
- Unchanged from T5a:
  - the 3 spectra x 3 linked activation settings;
  - N 64, net.bias, bias_var 1, D_out = K;
  - B 8, online batch 256, P 4096 evaluation set, member_noise, no monitor.

## The presets (fct/presets/toy.json, toy_tiny.json)

- `toy`:
  - beta 1e5;
  - linked axis `net.phi+train.neg_lambda` = [id, 1e5], [relu, 0], [tanh, 1e5];
  - n_epochs 4e6, save_int 1e5, posterior samples from 2.5e6 every 1e5 (16 per member).
- `toy_tiny`: the same values at N 16, B 2, batch 32, P 256, 300 steps on the CPU.
- Both descriptions are rewritten:
  - what the preset asks;
  - why neg_lambda must be large (the gauge argument below);
  - the law and the values, with their evidence;
  - the caveats: T_eff is an average over parameters, the two-d q-ratio anomaly, the
    unexplained mixing, and the seed-arrangement resolution of about 18 degrees.

Why neg_lambda must be large: for phi = id the law is invariant under h -> R h for every R in
O(N) (U -> R U, b -> R b, V -> R V). The fit, the rate term, the priors, the initial law and the
SGLD noise are all isotropic. Only the negativity term breaks that gauge symmetry.
- With neg_lambda << rate_lambda a member's neurons are a nearly random gauge choice.
- The per-neuron predictions (one sector per neuron, non-negative rates, b / b*, the seed
  comparison) would then read that random gauge and could not be tested.
- tanh is nearly linear at these rates and behaves the same.
- Only Q = W^T W is gauge-invariant at any neg_lambda.

Pins: the toy and toy_tiny entries of tests/fixtures/preset_hashes.json are recomputed from the
files (exp hash, the 9 train and solve hashes, and the relpaths of the id and tanh settings,
whose names now end in neg_lambda100000). No other entry changed (format kept, indent 1).

## Run length: the evidence

### The confirmation run

`scripts/toy_tune.py run final`: the chosen values on the two-lambda spectrum.
- B = 8, 1e6 steps, a sample every 5e4.
- One run per activation setting, the three trained at once on cuda:0.
- Tables in docs/results/toy_tuning_2026-12.md, section "Stage final".

The chain trajectory now also holds the non-negative fraction, the mixing summary and T_eff beta
per sample window (`chain_trajectory`, `temperature_windows`, the `trajectory` command).

| measure | id | tanh | relu |
|---|---|---|---|
| fit (mse/signal) | plateau by 2.5e5: 6-8e-5 | plateau by 2.5e5: 1.1-1.3e-4 | plateau by 2.5e5: 1.9-2.2e-4 |
| q̂1/q̂0 (pred 1.99) | flat from 5e4: 1.94-1.99 | flat from 5e4: 1.92-1.99 | wanders, no trend: 1.62-1.84 |
| off-block mass | flat: 0.015-0.024 | flat: 0.016-0.021 | wanders: 0.043-0.072 |
| non-negative fraction | flat from 5e4: 0.932-0.937 | flat from 5e4: 0.929-0.934 | 1 |
| mixing summary | falls throughout: 0.467 -> 0.287 | falls throughout: 0.439 -> 0.279 | flat from 1e5: 0.70-0.74 |
| T_eff beta | 1.01 -> 1.02 | 1.01 -> 1.02 | 1.00 |

The mixing is the slowest measure. A least-squares fit of m_inf + A exp(-t / tau) to the 20
samples:
- id: m_inf 0.266 ± 0.008, tau (4.6 ± 0.5)e5 steps (residual sd 0.0055);
- tanh: m_inf 0.240 ± 0.014, tau (6.1 ± 0.9)e5 steps (residual sd 0.0055).
- A fit linear in log t (no plateau) fits worse but is not excluded: residual sd 0.0075 and
  0.0094.

### The relaxation estimates at these values

The SGLD drift is -(h / beta) grad E, so a direction of curvature kappa in E relaxes in
beta / (h kappa) steps.
- The negativity term (kappa up to neg_lambda = 1e5): about 5 steps. h neg_lambda / beta = 0.2
  is the step's stability and temperature bound (`test_the_stiffest_penalty_keeps_the_step_stable`).
- The rate term on b (kappa = rate_lambda): 500 steps.
- The rate term on U's columns (kappa = rate_lambda lambda_a / K): 8e3 steps in the large
  two-lambda sector and 3.2e4 in the small one.
- The weight prior alone (kappa = weight_lambda): beta / (h weight_lambda) = 5e5 steps.
- The fitted mixing tau (4.6e5 and 6.1e5) is close to the last of these. The coincidence is
  noted, not derived. The estimates are per direction and leave out the couplings.

### The choice

- n_epochs 4e6, about 8 tau.
- Samples from 2.5e6 (about 5 tau, where exp(-5) leaves 0.7% of A, 0.0015 in the mixing, below
  its sample scatter of 0.0055) every 1e5, 16 per member.
  - Along the slowest mode, samples 1e5 apart are correlated (tau about 5e5). The 1.5e6 steps
    of samples are about 3 tau, so they hold a few independent draws per member of the mixing
    and the seed arrangement, and more of the fast measures.
- The other measures plateau 10x earlier, so they are sampled with a wide margin.
- If the log-t form were right instead, the mixing would fall a further 0.09 by 4e6. The
  results note measures the drift over the sampled half to tell the two apart.

### Wall time

- 2.6 ms per step at N 64, B 8, with three runs sharing the RTX 4500 (2633 s for 1e6 steps).
- 2.5 ms per step for one run alone, from the checkpoint times of a 20000-step run.
- So a step is bound by kernel launches, not by the GPU.
- 4e6 steps take 2.9 h per setting.
- Python's start-up from ceph took up to 10 minutes on the loaded local host.
- At half this speed a setting needs 5.8 h, still inside the 8 h header of jobs/fct_exp.sh.

## SLURM commands for the PI (not submitted)

From the project root:

    .venv/bin/python -m fct exp init toy-exp --preset toy
    bash jobs/fct_exp.sh toy-exp --submit

- The first line is `fct exp init toy-exp --preset toy`; the project installs no `fct` console
  script, so it runs as `python -m fct`.
- `toy-exp` is a suggested ROOT; any new directory works.
- 9 array tasks, one setting each, on one GPU each, at most 4 at once (`FCT_MAX_CONCURRENT`,
  default 4).

Expected GPU time:
- 2.9 h per setting at the measured speed, 5.8 h if the node runs at half speed;
- 26 GPU-hours in total (52 at half speed), plus start-up;
- about 9 h elapsed with 4 tasks at once (three waves), or about 3 h with
  `FCT_MAX_CONCURRENT=9`.

If a task hits the 8 h limit:
- `bash jobs/fct_exp.sh toy-exp --status` shows it as partial;
- `bash jobs/fct_exp.sh toy-exp --submit --index I` resumes it from its last checkpoint, losing
  at most 1e5 steps (about 4 minutes);
- a finished setting is skipped, so resubmitting the whole array is also safe.

No array split is needed beyond that, since a setting fits the limit at half the measured
speed.

Verified with a dry run on a scratch ROOT under the worktree's tmp/ (`fct exp init` with
`--preset toy`, then `--dry-run` and `--status`):
- `--dry-run` printed `sbatch --array=0-8%4 ... jobs/fct_exp.sh <ROOT>`, each task
  `python -m fct exp run <ROOT> --index $SLURM_ARRAY_TASK_ID --stage train`;
- `--status` listed the 9 settings as missing, -/8 members each.

## Plan for the results note (after the PI's run)

Read every setting with `fct.toy_analysis.load_toy_run` (the final weights) and its 16 posterior
samples (`fct.train.load_samples`). Report, per setting, the member mean ± SE over the 8 members.

Gauge-invariant (all 9 settings):
- the fit, eval mse / signal;
- the sector weights q^_a (`sector_weights`) and the ratios q^_a / (scale q_a) against toy.tex's
  q_a with the law's lambda_a and a_a and the prior shift (`ToyMeasures.weight_ratios`), with
  q^1/q^0 against its prediction (two-lambda 1.99, two-d 1.03);
- the off-block mass (`off_block_mass`) and the block anisotropy
  (`sector_block_anisotropy`), each predicted 0.

Per-neuron (meaningful for id and tanh because neg_lambda breaks the gauge; relu by
construction):
- the cross-sector mixing: the summary and the per-neuron distribution (`cross_sector_mixing`,
  `mixing_summary`), predicted 0;
- the non-negative fraction and the negative part (`nonneg_fraction`, `negativity`);
- b / b* and b / b_emp (`bias_ratio_predicted`, `bias_ratio_required`);
- silent neurons (`n_silent`).

Seeds (per sector):
- the rotation null (`rotation_null_similarity`): between seeds, the null, between - null. Do
  seeds share an orientation?
- each member's self-rotation against its gauge-reference self-rotation (`gauge_reference`,
  20 gauge draws), and the number of members more than 2 sd below it. Does a member have an
  arrangement beyond finite-N sampling at kappa = 10?
- the principal-angle comparison (`seed_comparison`) where the frame gap is clearly above 0.

Along the chain:
- the same measures on the 16 samples. Their drift over the sampled half checks the plateau
  (the mixing above all, exponential against log t);
- T_eff beta per window from param_msd;
- the autocorrelation of the mixing and of the seed measures across samples, to know how many
  independent draws the samples add to the seed comparison (the 18-degree limit came from
  final states alone).

## What I ran

- `scripts/toy_tune.py run final` (three runs at once, 45 min elapsed) and `trajectory final`.
- toy_tiny end to end through the CLI (`exp init --preset toy_tiny`, then `exp run` over all 9
  settings, then `exp status`): 9 done, 2/2 members each.
- The dry run above.

## Merge (2026-12-06)
Review: merge (a real CLI run of one setting on cuda:0 trained 8/8 members; a SIGKILL-and-resume run was bit-identical;
dry run array 0-8; sample budget 0.3-0.43 MB per setting). Worker full suite at bb24763: 4360 passed; main since then only
added spec files. Fast-forwarded to main. Low follow-ups, not blocking the submit: give the tau range (4-5.4 tau at
sampling start, not "about 5"); effective draws are ~1.5 per member for mixing, not "a few"; T_eff 1.00-1.03 in two stale
places; the plateau test should pin the resume cadence (save_int <= sample_int); say the run length was chosen on
two-lambda only.
