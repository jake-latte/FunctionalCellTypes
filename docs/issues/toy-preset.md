---
type: data-science
complexity: complex
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# The toy presets, their exp wiring, and the SGLD and penalty tuning (T5a)

Item T5a of `docs/issues/toy-program.md`: wire the toy task into the experiment layer, build
the presets `toy` and `toy_tiny`, and tune SGLD and the penalties on local runs. T5b (the final
preset values, the SLURM commands, the results note) follows the PI's choice of rate_lambda.

## PI decisions used (2026-12-04/05)

- Axes: latent spectra iso (d = 4, radius 1), two-lambda (d = (2, 2), radii (1, 0.5)), two-d
  (d = (2, 4), radii 1), always under the seeded rotation S; linked activation settings
  {id + neg_lambda 1, relu + neg_lambda 0, tanh + neg_lambda 1}. 9 settings.
- Fixed: L = 1, N = 64, net.bias, train.bias_var = 1, D_out = K, SGLD, B = 8.
- Online learning with batch 256 and independent member streams; data.P is the evaluation set.
- The fresh-sample control is dropped. A split-half null for the seed similarity is needed.
- beta and lr: tuned here. rate_lambda and weight_lambda: proposed here, the PI decides.

## Exp wiring (fct/exp.py, tests/test_exp_toy.py)

- `ExpConfig.toy: ToyParams` (sector_dims, sector_radii, D_out), defaulting to DataConfig's
  toy defaults, written to data.toy_sector_dims / toy_sector_radii / toy_D_out.
- `ExpConfig.task` accepts "toy", and a data.task axis may name it (`DATA_TASKS`). The modularity
  axes (`EXP_TASKS`) are unchanged.
- D_in of a toy setting is recomputed from its own sector dims, so a linked
  `data.toy_sector_dims+data.toy_sector_radii` axis works (D_in stays experiment-owned).
- Shared fields `batch_size` (`train.batch_size`) and `bias_var` (`train.bias_var`).
  net.bias was already shared; neg_lambda is set by the linked activation axis
  `net.phi+train.neg_lambda`, so it needs no shared field.
- `toy`, `batch_size` and `bias_var` are in `EXP_JSON_OMITTED_AT_DEFAULT`, so no existing
  exp.json text changes; they are in no hash beyond the Config fields they set, so no existing
  exp, train or solve hash moves (tests/test_exp_hashes.py passes unchanged).
- An experiment on the built-in (modularity) axes with batch_size set now has its combinations
  validated at load, so batch_size on a task without a sampler fails at load, naming it.
- `ExpConfig.monitor_int` may be 0, and `run_setting` then trains without a monitor. The MIR
  monitor needs two factor groups, and the iso spectrum has one sector. The toy measures read
  the final weights and the posterior samples. Every existing preset keeps its monitor.

- The modularity experiment (axes = null) refuses monitor_int 0 at load: its report and
  notebook read the MIR history. The other MIR readers (fct.report, fct.lrtune) refuse an
  unmonitored experiment by name when they run (`require_mir_monitor(..., monitor_int)`).
  Only a reader knows that it reads the MIR, so the check lives with the readers rather than
  being guessed from an experiment's axes.

## Rotation null for the seed similarity (fct/toy_analysis.py, tests/test_toy_similarity_null.py)

The first draft used a split-half null, comparing two halves of one member's neurons. Review
round 1 (H1) showed it reads low by +0.02 to +0.1 on laws with no seed structure:
- tight frames, each member a Haar O(N) rotation of one Gram, which is the phi = id law;
- stratified directions.

That is the size of every effect it had been used on, so it has been replaced.

`rotation_null_similarity(Ws, sectors, n_rotations, seed, kappa)` returns
`RotationNull(between, null, null_sd, n_rotations)`, each (B, B, M):
- between: sim(W_a, W_b);
- null: the mean over Haar rotations R, independent per sector in the sector basis, of
  sim(W_a, R W_b), at full N against full N. For a member law invariant under those rotations,
  R W_b has the law of W_b and is independent of W_a, so between = null in expectation;
- the diagonal of the null is a member against itself rotated: below 1 by as much as its
  arrangement is anisotropic.

Also added: `haar_orthogonal` (numpy PCG64) and `rotate_within_sectors`. The pairs are batched
(one einsum per sector and rotation).

Tests (12):
- tight frames at d = 2 and 4, stratified and iid directions sit at the null:
  - measured excess (between - null), mean over 6 replicates of B = 8, 40 rotations:
    +0.001 ± 0.004, +0.004 ± 0.003, 0.000 ± 0.000 and -0.002 ± 0.002;
  - asserted below max(3 SE, 0.005) and below 0.01, where the split-half bias was 0.02 to 0.1;
- a 45-degree four-cluster arrangement difference sits at least 0.15 below the null;
- a shared arrangement sits above it;
- a dense isotropic member has self-rotation > 0.95;
- the batched kernels equal `loading_similarity` pair by pair, including a silent neuron and
  two sectors;
- `rotate_within_sectors` keeps the other sectors and the norms;
- reproducible from the seed, NaN for an unloaded sector, bad inputs refused.

## Presets (fct/presets/toy.json, toy_tiny.json; tests/test_toy_presets.py)

`toy`:
- The 9 settings above, as linked axes `data.toy_sector_dims+data.toy_sector_radii` and
  `net.phi+train.neg_lambda`.
- N 64, B 8, batch 256, P 4096 (evaluation set), no monitor.
- SGLD with beta 1e4, weight_lambda 1, rate_lambda 1e3, lr 0.003125 (h = 0.2), 100000 steps,
  samples from 20000 every 8000.
- The penalties and beta are the recommendation below.

`toy_tiny`: the same design and values at N 16, B 2, batch 32, P 256, 300 steps, on the CPU.

Tests:
- the axes, the fixed fields and the online/SGLD/sample settings of every setting;
- the twin shares the full preset's design;
- toy.tex's predicted ratio of 2 at two-lambda;
- the tiny twin runs through `exp init` / `exp run` and reads back with `load_toy_run`.

Both presets are in PACKAGED, pinned in tests/fixtures/preset_hashes.json (appended, indent 1),
and listed among the files with no Python-era text. That list also gains the PI's
modularity_phase_transition, whose omission failed test_phase_transition_preset at 601b96b.


## Tuning (scripts/toy_tune.py; tables in docs/results/toy_tuning_2026-12.md)

Local runs on cuda:0. The stages:
- probe and probe_beta1e4: weight_lambda 1e-4;
- lr: step and beta at rate_lambda 1e3;
- rate: rate_lambda 0.1 to 1e3 at weight_lambda 1;
- neg: neg_lambda 1e4 and 1e5;
- spectra: all three spectra at B = 8, the preset's values and a strong-positivity variant;
- the rotation null on ten settings.

GPU time:
- 2.7 h of summed training wall time, plus about 0.7 h for a stopped first spectra attempt.
- Up to six processes shared the GPU, so the elapsed time was about 1.7 h.

### What can be measured, given the gauge symmetry of phi = id

For phi = id the law is invariant under h -> R h for every R in O(N):
- U -> R U, b -> R b and V -> R V leave the fit term (V^T h), the rate term (|h|^2), both
  priors and the bias prior unchanged;
- the initial law and the SGLD noise are isotropic too.

Only the negativity term breaks the symmetry.

- With neg_lambda 1 next to rate_lambda 1e3, a member's neurons are a nearly Haar-random
  gauge choice. Per-neuron quantities therefore read a random gauge at any temperature:
  - cross-sector mixing;
  - the non-negative fraction;
  - b / b*;
  - the per-neuron seed similarity.
- The same holds approximately for tanh in these runs, where the rates are small and tanh is
  nearly linear. That is why tanh tracks id.
- The gauge-invariant quantities are those of Q = W^T W: q^_a, the off-block mass and the
  block anisotropy.

The mixing of 0.70-0.80 and the non-negative fraction of about 0.5 at neg_lambda 1 are
therefore not evidence about the temperature. For phi = id with a weak negativity penalty,
b = 0 and symmetric rates are the energy minimum.

### Findings

- **The condition for the energy to shape Q.** It is an order-of-magnitude estimate for phi = id
  at beta -> infinity, not a derivation of the constant.
  - The energy at the optimum is the minimum over the scale of
    (rate_lambda / 2) lambda_k c_k^2 + (weight_lambda / 2) N^2 / c_k^2. Per latent direction k
    this is N sqrt(rate_lambda weight_lambda lambda_k).
  - The equipartition noise in U's (and V's) prior-and-rate-only directions has variance
    1 / (rate_lambda lambda_k) per entry (1 / weight_lambda for V).
  - So the squared-norm ratio of signal to noise in direction k's column of U is
    sqrt(rate_lambda weight_lambda lambda_k), with ||M|| = 1. The same holds for V.
  - The reviewer's estimate, which counts the noise of all K + D directions per neuron, is
    sqrt(rate_lambda weight_lambda lambda_a) ||M|| >> (K + D)/2. The two differ only in the
    constant.
  - Two-lambda (K = D = 4, ||M|| = 1, lambda = 0.25 and 0.0625) at weight_lambda 1:

    | rate_lambda | small sector | large sector | (K + D)/2 |
    |---|---|---|---|
    | 1e3 | 7.9 | 15.8 | 4 |
    | 1e2 | 2.5 | 5.0 | 4 |
    | 10 | 0.79 | 1.6 | 4 |

  - At weight_lambda 1e-4, rate_lambda 10 it is 0.008 and 0.016.
  - Measured (rate stage, id + neg 1):
    - q^1/q^0 is 1.20, 1.74 and 1.93 at rate_lambda 10, 1e2 and 1e3, against 1.52, 1.91 and
      1.99 predicted with the shift;
    - the off-block mass is 0.090, 0.070 and 0.039.
  - The agreement improves steadily as the estimate grows: the measured ratio is 79%, 91% and
    97% of the prediction. There is no sharp threshold, and the data do not fix the estimate's
    constant.
- **weight_lambda 1e-4** (probe_beta1e4: beta 1e4, h 0.5, rate_lambda 10; the rate stage's
  rate10 run but for weight_lambda). Its tables are reported, but no reading is taken from them.
  - The weights start from N(0, 1), which is their prior only at weight_lambda 1.
  - At weight_lambda 1e-4 the prior relaxation time beta / (h weight_lambda) is 2e8 steps, so
    the run's q^1/q^0, off-block mass and spread across members are all transients of that
    start.
  - The beta 1e3 probe is not used either: it confounds beta.
  - The case against weight_lambda 1e-4 rests on the estimate above (0.008 in the small sector)
    and on that relaxation time.
  - At the preset's weight_lambda 1 the initial law equals the prior, so nothing needs to relax
    from the start in the prior-only directions.
- **beta.**
  - At rate_lambda 1e3, beta 1e3 leaves the fit at 9-29% of the signal: the fit does not bind.
  - beta 1e4 gives 0.1-0.7%, and beta 1e5 (with neg_lambda 1e5) 0.01-0.14%.
- **Step and effective temperature** (M2).
  - beta param_msd / (2 h) over the last half of each run:
    - h = 0.2: 1.00-1.01 in every setting, at beta 1e4 and at beta 1e5;
    - h = 0.05 and 0.2 at beta 1e3: 0.99-1.01;
    - h = 0.5 at beta 1e4: 1.00-1.57 (id 1.57);
    - h = 0.8 at beta 1e3: 1.0-5.0;
    - h = 2: 6.9-27.6 at beta 1e4, and 24-85 at beta 1e5 with neg_lambda 1e4.
  - The h = 2 runs also lose the fit (1-27% of the signal) and the sector ratio.
  - At h = 0.2 the steps move the parameters as the injected noise alone would, to 1% on
    average over parameters. The sampled law is approximately the population law on that
    average. The estimator averages over parameters, so a few stiff directions could still
    run hot without moving it.
  - At h = 0.5 and 20000 steps the eval mse is still falling (drift -0.99 for id, i.e. it
    halves between the third and last quarters), and id runs 57% hot. h = 0.5 is not
    recommended.
  - Convergence at h = 0.2, 60000 steps:
    - q^1/q^0 drifts by at most 0.05;
    - the eval mse still falls by 1-9% at beta 1e4 and by 19-32% at beta 1e5, where it is
      0.01-0.14% of the signal.
- **neg_lambda** (per-neuron measures; the gauge argument above):
  - The PI's neg_lambda 1 leaves the non-negative fraction at 0.48-0.51 and b/b* near 0 once
    rate_lambda >= 10. That is the gauge-symmetric energy minimum of phi = id.
  - neg_lambda = 10 rate_lambda gives 0.59-0.80 (0.74-0.80 for id) and b/b* 0.12-0.37.
  - neg_lambda = 100 rate_lambda (1e5, beta 1e5, h 0.2) gives:
    - non-negative fraction 0.93-0.94;
    - b/b* 0.55-0.64;
    - mixing 0.42-0.50.
  - With strong neg_lambda the gauge is broken, so these per-neuron numbers mean something.
  - Its gauge-invariant effect: the off-block mass falls from 0.03-0.04 to 0.014-0.019, and
    q^1/q^0 at two-lambda is 1.96-1.99 against 1.99.
  - relu: non-negative by construction, b/b* -0.04 to -0.06, q^1/q^0 1.6-1.7 against 1.99.
- **Two-d:** q^1/q^0 is 1.14-1.21 against a predicted 1.03 in every variant. The
  per-sector ratios are (0.92-0.95, 1.04-1.07).
- **Seed similarity.** Two questions, two references.
  - Do seeds share an orientation? between - null is -0.010 to +0.004 in all ten settings
    checked, within about 2 of the optimistic SEs. No shared orientation is seen.
  - Does a member have an arrangement at all?
    - The rotation null cannot answer this. If each seed orients its arrangement
      independently, between = null = self-rotation whatever the arrangement (the reviewer's
      check: four randomly oriented clusters per member give between - null ~ 0 with
      self-rotation 0.65 at d = 2 and 0.30 at d = 4).
    - A member's self-rotation is below 1 even with no arrangement, because N directions are
      never rotation-invariant.
    - So each member is compared with its gauge reference (`gauge_reference`): the
      self-rotation of Q W, Q Haar in O(N). That keeps the member's Gram and gives the value
      of a gauge-only arrangement at this N and kappa: about 0.55-0.56 at d = 4 and
      0.86-0.87 at d = 2.
  - Measured (6 settings, final states, 20 gauge draws per member). Trained members sit at or
    above their reference:
    - self - reference is -0.009 to +0.046 in the iso and two-lambda settings;
    - 0 or 1 of 8 members are more than 2 sd below it.
  - The exception is two-d neg1e5 (id):
    - sector 0: 3 of 8 members are below their reference by more than 2 sd (mean
      -0.037 ± 0.03);
    - sector 1: the mean is -0.019 ± 0.008.
    - This is a weak hint of arrangement in one strongly positive setting. It is not
      resolved.
  - **So there is no anisotropy beyond finite-N sampling at the kappa = 10 scale (about 25
    degrees), except possibly two-d neg1e5.**
  - Resolution limit, from the reviewer's estimate: weak modulations below about 18 degrees
    are not resolvable at B = 8 from final states. The 11 chain samples per member were not
    used. They would add power only as far as they are decorrelated, which was not measured.
  - For id and tanh at neg_lambda 1, no arrangement is the gauge symmetry's prediction.
  - The earlier "between above the null by 0.02-0.09" came from the split-half null's bias and
    is withdrawn.

## Recommendation for the PI (not decided here)

- **weight_lambda 1, rate_lambda 1e3, beta 1e4, h = N lr = 0.2 (lr 0.003125 at N = 64), the same
  for id, relu and tanh.** The `toy` preset holds these.
  - The bias prior's pull is 1e-3 of the rate term's.
  - The prior shift is 1.3% of min(lambda + a^2) at two-lambda (0.3% iso, 0.5% two-d).
  - The fit is at 0.1-0.7% of the signal.
  - The step's effective temperature, averaged over parameters, is within 1% of 1/beta.
- **Trade-off along rate_lambda** (at weight_lambda 1):
  - Higher rate_lambda raises the estimate above and brings q^ and the off-block mass to
    toy.tex.
  - The cost is a stiffer loss (h max(rate_lambda, neg_lambda) / beta <= 0.2, with h <= 0.2 for
    the temperature), so more steps.
  - rate_lambda 1e2 is cheaper but sits at the estimate's threshold. Its shift is 13%, taken
    into the prediction exactly only for id, and q^1/q^0 is 1.74-1.85 against 1.91.
- **neg_lambda decides whether the per-neuron predictions can be tested at all.**
  - With neg_lambda << rate_lambda, phi = id is O(N)-gauge-symmetric, and the mixing,
    positivity, b/b* and seed comparisons read a random gauge.
  - toy.tex's positivity needs neg_lambda >> rate_lambda.
  - Proposal: neg_lambda = 100 rate_lambda (1e5) with beta 1e5 and h 0.2, the "neg1e5" runs.
  - That changes a PI decision, so the preset keeps neg_lambda 1 until the PI chooses.
- weight_lambda 1e-4 is not recommended:
  - by the estimate above the Gram is noise-dominated there;
  - its weights start off their prior, and the prior relaxes in 1e8 steps or more at any
    usable step.

## Open

- The mixing summary is 0.42-0.50 even with neg_lambda 1e5, against toy.tex's 0. It is
  meaningful there, because the gauge is broken, but it is not resolved: the positivity is
  still soft (6-7% of rates negative).
- At two-d, q^1/q^0 is 1.14-1.21 against a predicted 1.03, in every variant.
- No setting shows an arrangement beyond finite-N sampling at kappa = 10, except a weak hint
  at two-d neg1e5. Without an arrangement there is no symmetry breaking within a degenerate
  sector to compare across seeds.
  - Weak modulations below about 18 degrees are not resolvable at B = 8 from final states.
  - Possible next steps: the chain samples, a larger B, or a finer kappa.
- For T5b:
  - the SLURM commands;
  - the final n_epochs (the preset has 100000 steps; the spectra runs used 60000);
  - the results note.

## Review round 1 (FIX FIRST), fixed

- H1: the split-half null is replaced by the rotation null (above), with the reviewer's
  tight-frame and stratified laws as tests. The seed table is recomputed, and the "above the
  null" claims are withdrawn.
- M1: the gauge argument, the corrected reading of "half negative, mixing 0.8, b ~ 0", the
  weight_lambda 1e-4 probe rerun at beta 1e4, and the estimate with the reviewer's constant
  and its check.
- M2: the effective temperature, measured from the logged param_msd of every run (T_eff beta
  column).
- M3:
  - bias_l2 is now stored per setting. The "bias L2 near N / (rate_lambda + 1)" claim is
    dropped.
  - "h = 0.5 fine at 20000 steps" is corrected.
- LOW:
  - L1: the split-half null is removed. The rotation null has no splits; an unloaded sector
    is NaN for every rotation alike.
  - L2: `_mean_se` reports the non-finite count, and the tables show it.
  - L3: `null` with an unknown RUN, a missing INDEX or an index out of range exits with a
    message naming the valid values.
  - L4: TUNE_BASE pins every field a run depends on (no preset read). Every existing run is
    the same experiment as before, which `same_experiment` checked. The measures cache key
    holds `MEASURE_VERSION`, a hash of fct.toy_analysis and the measuring functions.
  - L5: status text is removed from the preset descriptions.
  - L6: the 147-character line went with the split-half null.
  - L7: 1dfa093 also added modularity_phase_transition to NOT_PYTHON_ERA_TEXT in
    tests/test_phase_transition_preset.py, which fixed that test's failure at 601b96b. The
    round-1 commit message names it.
  - L8: above (exp wiring).

## What I ran

- Targeted tests (presets, hashes, phase-transition preset, toy presets, exp toy, the null,
  toy analysis, report, lrtune, monitor): 365 passed.
- ruff check and ruff format --check on fct, tests and scripts: clean.
- Full suite at 9c774bd (tmp/full.log): 4300 passed, 16 warnings in 3824.73s. The only later
  commit, 5efa8f9, changes this file alone.

## Merge (2026-12-05)
T5a merged: review (fix first: the split-half null was biased, the equipartition and gauge claims), a fix round, a
confirmation review (text fix: self-rotation against a Haar O(N) reference), a second round. main (modularity presets,
online learning) was merged in. PM full suite at 037df11: 4309 passed. Fast-forwarded to main. The preset holds
neg_lambda 1, rate_lambda 1e3 and weight_lambda 1 pending the PI's choice (recommended: neg_lambda 1e5 with beta 1e5).
T5b (the final values, n_epochs, SLURM commands, results note) follows the PI's decision.
