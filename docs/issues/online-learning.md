---
type: infrastructure
complexity: complex
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Online learning: a fresh batch from the task's law at every step

Item T6 of docs/issues/toy-program.md. Training today is full-batch on one fixed sample of size
P. Online, every step draws a fresh batch from the task's law. T5 (the toy preset) uses it with
a batch of 256.

## PI decisions (2026-12-05)

1. Loss scale. Each step uses the MEAN over a fresh batch, an unbiased estimate of the
   population loss E[.] (as in toy.tex). SGLD's beta is the inverse temperature on that
   expectation, so P drops out of the data terms. The prior terms keep their beta convention.
2. Independent data streams per ensemble member. Each member draws its own batches from the
   same law (same S, M, teacher), from a seeded per-member generator: reproducible and
   resumable.
3. Batch size is a config field; the toy preset uses 256.

## Config

`train.batch_size: PosInt | None = None`.
- None is full batch, exactly as before: no hash, pin or fixture moves (the field is in
  `HASH_OMITTED_AT_DEFAULT`).
- An int turns online learning on (`TrainConfig.online`), and enters the hash.
- Why one field rather than `data.online` plus a size: no config can be online without a batch
  size, or carry a batch size it ignores. It is a train field because it changes how the data
  are used, not what the task is: the data section, and with it the cached dataset, is the same
  for a full-batch and an online run of one task.
- Refused at load (`Config`):
  - a task without a per-step sampler: position, object_action, what_where;
  - a centred linear teacher (`data.center`), whose offset is the mean of one fixed sample.

## The loss, written out

Notation: N the width, D the output dimension, R(W) the weight prior's quadratic form,
w = weight_lambda, r = rate_lambda, nu = neg_lambda, and beta = train.beta under SGLD (1 under
Adam, `law_beta`). Sums over i, l run over neurons and hidden layers. phi_- = min(phi, 0).

Full batch, on the dataset {x_p}, p = 1..P (unchanged):

    L_fb = (N/2) (1/(P D)) sum_p |y_p - f(x_p)|^2  +  (w / 2 beta) R(W)
           + (r / 2 beta) sum_p sum_{l,i} phi(h_li(x_p))^2
           + (nu / 2 beta) sum_p sum_{l,i} phi_-(h_li(x_p))^2

Online, on step t's batch B_t of n = batch_size fresh samples (one batch per member):

    L_t  = (N/2) (1/(n D)) sum_{p in B_t} |y_p - f(x_p)|^2  +  (w / 2 beta) R(W)
           + (r / 2 beta) (1/n) sum_{p in B_t} sum_{l,i} phi(h_li(x_p))^2
           + (nu / 2 beta) (1/n) sum_{p in B_t} sum_{l,i} phi_-(h_li(x_p))^2

E_t[L_t] = L_pop, the same expression with every batch mean replaced by E_x under the task's
law. The SGLD target is then

    exp(-beta L_pop) = exp( -(beta N / 2) E_x[|y - f|^2 / D]  -  (w / 2) R(W)
                            -  (r / 2) E_x[sum phi^2]  -  (nu / 2) E_x[sum phi_-^2] ).

So against full batch:
- The fit term is the same function in both: the mse was always a mean over the samples, so P
  never entered it. Online it is the batch estimate of E_x.
- The prior is unchanged: w / (2 beta) R, a N(0, I / w) prior for every beta.
- So is the bias prior of a net with biases (`train.bias_var`, from main's toy-bias-prior):
  (1 / (2 beta bias_var)) (sum_l |b_l|^2 + |c|^2) is added to L_t as it is to the full-batch
  loss, and never divided by the samples. A test checks an online SGLD run with biases.
- The rate and negativity terms were sums over the P samples. Online they are means over the
  batch, estimates of E_x. Their coefficients keep the 1 / (2 beta) convention, so beta L still
  carries the beta-free tilts (r/2) E[sum phi^2] and (nu/2) E[sum phi_-^2].
- **Consequence:** at equal rate_lambda, the online rate tilt is P times weaker than that of
  a full-batch run on P samples. An online run with r_online matches a full-batch run with
  r_full = r_online / P as P grows, and so does nu. The same holds for the toy analysis' prior
  shift: weight_lambda D_in / rate_lambda online, against weight_lambda D_in /
  (rate_lambda P) full-batch (`fct.toy_analysis.prior_shift`).
- Implementation: `LossCoefficients.per_sample` (set by `loss_coefficients` from
  `train.online`) divides the rate and negativity sums by the number of rows of x. The
  full-batch path returns the sum untouched, so it is unchanged bit for bit. This is the one
  change to `compute_loss`'s normalisation (`_over_samples`).

## SGLD

- The step rule is unchanged: step h = N lr (`sgld_step`), noise N(0, 2h / beta) per
  parameter, `law_beta`.
- The prior check (`_check_sgld_step_resolves_the_prior`, `prior_stiffness`) is unchanged, since
  the prior term is.
- The loss check under the whitened spatial prior (`_check_sgld_step_resolves_the_loss`) runs
  on the evaluation set with the per-sample loss: the Lanczos lambda_max of the Hessian of an
  estimate of L_pop. As before it is necessary, not sufficient. A batch's Hessian fluctuates
  around it, more so for small batches.
- **SGLD with minibatch gradients is approximate.** The step uses grad L_t = grad L_pop + e_t,
  with Cov(e_t) = C(theta) / n, C the per-sample gradient covariance. Per step this adds
  variance h^2 C / n to the injected 2h / beta. The stationary law is exp(-beta L_pop) only
  while h beta lambda_max(C) / (2n) << 1 (Welling and Teh 2011). Past that, the effective
  temperature is higher along the noisy directions. The bias shrinks with a smaller lr or a
  larger batch. Nothing measures it at run time.

## Steps, epochs, logging, checkpoints

- One "epoch" is one step: one fresh batch per member, one optimiser step. n_epochs, log_int,
  save_int, monitor_int, sample_start and sample_int all count steps.
- The history keys are unchanged, and the "epoch" key is the step index.
- The logged loss parts (mse, rate_l2, ...) are those of that step's batch: noisy one-batch
  estimates of the population values, not evaluation-set values. Online, rate_l2 is per sample.
- The monitor (MIR, spectrum) runs on the evaluation set, as it ran on the dataset.

## The evaluation set

- The dataset `make_dataset(cfg.data)` (data.P samples of data.seed, cached in
  data/dataset.pt as before) is the evaluation set of an online run.
- It also carries the task's fixed structure: the toy task's S and M, the teacher maps.
- data.P is therefore its size: configurable, as before.
- Training never reads its x or y. The monitors, the analyses, the toy measures and the SGLD
  start check read it.
- The streams cannot replay it: a stream seed equal to data.seed (mod 2^32) is refused
  (`data_stream_seeds`). On the CPU it would redraw the linear teacher's first latents.

## Per-step sampler and member streams

- `fct.tasks.draw_batches(cfg, reference, n, gens)` returns a `Batch(x, y)` of shape
  (B, n, D): n fresh samples per generator, drawn on the generators' device, with no CPU round
  trip and no loop over samples. `draw_batch` does the same for one generator.
  - Each member's random numbers come from its own generator, in its own calls. Every
    operation that could round by the shape it runs on runs per member, on a tensor whose shape
    does not depend on B: the reductions (the direction's norm), the transcendentals (the
    radius power u^(1/d)) and the maps by S, M or the teacher (one matmul per member). Only
    single IEEE products and sums are batched across members.
  - So member b's samples are those its generator gives alone, bit for bit, and the toy's
    are `_uniform_ball`'s draws mapped by S.
  - Tests: `test_a_batched_draw_gives_each_member_exactly_its_own_draw`, on the CPU and on CUDA,
    float32 and float64, with sectors of dimension 1, 3 and 5, n = 7 and 33, and 7 members.
    `test_an_extension_equals_a_from_scratch_run_with_real_power_radii` checks an extension
    2 -> 3 and 2 -> 5 with a 3-dim sector, batch 7, float64, on the CPU. Both fail on the
    earlier batched-power sampler and pass now.
  - The CUDA claim is tested on this host's cuda:0. The extension tests run on the CPU only.
  - toy: the sector balls (`_uniform_ball`, now on the generator's device; CPU draws are bit
    for bit those of before), mapped by the reference's S and M. No QR and no S or M redraw,
    unlike `resample`.
  - linear_teacher: latents uniform on [latent_min, latent_max], mapped by the reference's
    W_X and W_Y.
  - `ONLINE_TASKS` lists the two. The others are refused, since nothing needs them yet.
- `fct.online`:
  - `data_stream_seed(data.seed, train.seed, b)`: the first 4 bytes of a sha256, like
    `member_noise_seed`. `data_stream_seeds` refuses two members on one stream, or a stream
    on data.seed.
  - Before a run (and before an extension, over the whole grown ensemble),
    `train._check_stream_seeds` also refuses a stream seed equal to train.seed (the global
    RNG's seed) or to any member's noise seed: a generator of the same seed would draw
    correlated numbers.
  - `DataStreams`: one generator per member, on the net's device. `draw()` stacks the
    members' batches, (B, n, D) for an ensemble and (n, D) for a single net.
  - Member b's data depend on b alone, not on B.
  - A CUDA run draws other numbers than a CPU run, as the member noise does.
- `EnsembleMLP.forward` takes x (B, P, D_in), one batch per member, as well as a shared
  (P, D_in).

## Resume and extension

- Resume. `rng_state["data_streams"]` holds every member's generator state.
  - The checkpoint of step s is written before step s draws, so a resumed run draws exactly the
    batches of an uninterrupted run.
  - A checkpoint without stream states is refused by an online run, and the other way round
    (`_restore_data_streams`).
- Extension (`extend_trained`).
  - The new members' streams are seeded by their indices in the whole ensemble, and
    `append_members` concatenates the stream states.
  - Under Adam online, and under SGLD with member noise, the staging run keeps train.seed. Its
    members then equal a from-scratch run's bit for bit (for b0 >= 2, on the CPU).
  - **Under SGLD on the global noise stream (`member_noise` false), an extension is never bit
    for bit a from-scratch run**, online or not: the staging run takes `extension_seed`, so its
    new members draw other noise and, online, other data than a from-scratch run's members.
    They are new samples of the same law, independent of the old members.

## Readers that took the dataset for the training set

An online run's dataset is its evaluation set, so the readers that treat it as the training set
were swept:
- Refused with OnlineUnsupportedError:
  - the large-data readers (`large_data_view.experiment_settings`, which the large-data and
    linear-variants notebooks read through, and which labels its curves by nu = P / N and
    alpha = P / D), before any setting is read;
  - a `large_data` experiment with a `train.batch_size` axis (an ExpConfig validation error);
  - `lrtune.evaluate_setting`, whose train_mse would be the evaluation set's, before any file
    access.
  - The theories (below) already refuse online runs, and with them the linear-ring and
    linear-variants comparisons with the theory.
- Labelled: the results report (`report.SettingResult.scored_on`) says its metrics are "on the
  evaluation set (online learning)" instead of "on the training set".
- Left as they are, because they read the dataset as data, not as the training set:
  - the phase and exp views and spatial_exp, which take the MIR, tuning and lattice measures on
    the dataset (the evaluation set, which suits them);
  - the history's loss parts (a batch's, see above);
  - the sample store, which holds no data;
  - `analyse`, which serves the position task, and that task is refused online.

## Refusals (OnlineUnsupportedError, before any file access)

The theories of one fixed dataset:
- the mean-field solve: `run_meanfield`, `run_theory_meanfield`, `config_linear_problem`, via
  `_run_settings`;
- the linear theory: `network_parameters`, `theory_rate`;
- the Gibbs sampler: `problem_from_config`;
- the spatial mean-field inputs;
- the continuation: `config_problem_maker`;
- the exp and CLI solve stages.

The CLI reports the error in one line.

## Toy analysis

`fct.toy_analysis`:
- `population_law(cfg)` gives the toy law: (lambda_a, a_a) = (a_a^2 / (d_a + 2), radius). This
  is the formula `fct.tasks.toy` records, and a test checks it against `extras["lambdas"]`.
- `toy_measures(..., law=...)` predicts the sector weights, b* and the shift fraction from the
  law. It still reports the evaluation sample's lambda, radii, effective support and its
  prediction (`predicted_weights_sample`, `weight_ratios_sample`, `prediction` =
  "law" | "sample").
- `load_toy_run` sets `ToyRun.law` for an online run, and `run_measures(run)` applies it to
  every member.
- `prior_shift` has no factor P online.

## Tests (tests/test_online.py, 46)

- Config: the default, the hash rule, a positive size, the refused tasks and centring.
- Sampler:
  - the toy batch keeps S and M (y = M x exactly), with sector covariance lambda I within 5
    SE, the support inside the ball and reached, and no cross-sector covariance;
  - fresh consecutive draws, replayed by a seed;
  - the linear teacher keeps W_X, W_Y and per-latent bounds;
  - other tasks are refused.
- Streams:
  - the seeds depend on data seed, train seed and member;
  - collisions and a replay of the evaluation set are refused;
  - member b alone draws what it draws in the whole ensemble;
  - a single net is member 0;
  - the state round trips.
- Loss:
  - the per-sample loss by hand (tanh, three penalties), against the summed full-batch one;
  - the batch gradient is unbiased: phi = id with biases, where the population loss is exactly
    the loss on 2K sigma points. 800 batch gradients agree with it within 5 SE per component.
- Training:
  - every step trains on that step's stream draw, never on an evaluation sample, with no
    repeated sample; full batch trains on the dataset itself;
  - resume is exact (Adam and SGLD, B = 1 and 2);
  - a stream-less checkpoint is refused;
  - an ensemble member equals the single net on its stream;
  - an extended ensemble equals a from-scratch one bit for bit (Adam, and SGLD with member
    noise);
  - Adam online on a linear toy reaches A = M within 2% (evaluation mse < 1e-3 of the signal);
  - an SGLD online run (tanh, bias, neg penalty, B = 2) stays finite and reloads;
  - the whitened SGLD start check logs the per-sample Hessian's lambda_max.
- Refusals: all of the above, and the CLI's one line.
- Toy analysis: the population law, the online shift (with a compute_loss check), the
  measures with and without a law, and load_toy_run and run_measures online vs full batch.

## Results

- Review round 1 (merge after one MED fix) asked for: the reader sweep, LOW-2 (the stream
  seeds against train.seed and the member noise seeds), two tests that could not fail (the
  extension's collision check, the start check's per-sample loss), the append_members
  docstring, the profile, and this note on global-noise extension. All are done above.
  tests/test_online.py then had 58 tests (2 on CUDA, skipped without it). The targeted run
  (test_online, test_toy_analysis, test_lrtune, the large-data, report and hash files, tasks,
  extension, linear-variants view and exp): 1093 passed, ruff clean. No full suite.
- Confirmation review: FIX FIRST, one MED. The batched draw was not exact per member on the
  CPU, because the radius power ran on the stacked members.
  - Fixed: the norm and the power now run per member. The tests above that could not see it
    now can: sectors of dimension 3 and 5, an odd n, and an extension with a 3-dim sector.
  - The reader docstrings (phase_view, exp_view, spatial_exp) now name an online run's dataset
    as its evaluation set.
  - main 04e7471 (T2b toy-bias-prior) was merged in after the fix. Both sides are kept: the
    bias prior is a prior and is not divided by the samples online, and the hash lists leave
    out both bias_var and batch_size.
  - test_bias_prior's hand-built list gained batch_size too. New tests cover an online SGLD
    run with biases (finite, resume exact) and the bias prior being undivided.
  - After the merge: test_online, test_bias_prior, test_net_bias, test_toy_analysis,
    test_tasks, test_toy_task, test_ensemble_extend, the hash files, test_neg_penalty,
    test_train, test_lrtune and test_large_data_view gave 849 passed and 1 failed, the
    test_bias_prior list. With that fixed, test_bias_prior gives 24 passed. ruff is clean.
- Full suite at 6be0fbb (tmp/full.log): 3 failed, 4182 passed, 16 warnings in 3170.82s. All three
  failures were tests that rebuild a hash by hand and needed the new field left out at its
  default (test_schema, test_sgld_step_scale, test_spatial_prior). No hash moved. Fixed in
  6694d25, and those three files then gave 89 passed.
- ruff check and ruff format --check on fct and tests: clean.

## Profile (LOW-5, cuda:0 = RTX 4500 Ada)

One online step on the toy task (dims (2, 2)), N = 64, L = 1, bias, batch 256, timed over 50
steps after 5 of warm-up (tmp/profile_online.py, not committed). The draw is
`DataStreams.draw`; "fwd/bwd" is `_step` on a fixed batch.

Before batching the draw (one sampler call per member):

| B | optimiser | dtype | draw | fwd/bwd + step | whole step | draw share |
|---|---|---|---|---|---|---|
| 8 | adam | f32 | 1.59 ms | 1.77 ms | 3.68 ms | 43% |
| 8 | sgld, member noise | f32 | 1.69 ms | 3.11 ms | 4.86 ms | 35% |
| 1000 | adam | f32 | 114.8 ms | 4.2 ms | 123.2 ms | 93% |
| 1000 | sgld, member noise | f32 | 176.4 ms | 51.6 ms | 231.8 ms | 76% |
| 8 | adam | f64 | 1.54 ms | 1.67 ms | 3.40 ms | 45% |
| 8 | sgld, member noise | f64 | 1.54 ms | 2.32 ms | 3.97 ms | 39% |
| 1000 | adam | f64 | 108.8 ms | 13.9 ms | 121.3 ms | 90% |
| 1000 | sgld, member noise | f64 | 118.3 ms | 37.2 ms | 155.5 ms | 76% |

After (`draw_batches`). Per member, on shapes that do not depend on B: the RNG calls, the
direction's norm and division, the radius power u^(1/d), and the S, M or teacher matmuls.
Batched across members: only the products and sums (single IEEE operations). Re-measured
after the confirmation-review fix, which moved the norm and the power back to per member:

| B | optimiser | dtype | draw | fwd/bwd + step | whole step | draw share |
|---|---|---|---|---|---|---|
| 8 | adam | f32 | 0.69 ms | 1.31 ms | 2.32 ms | 30% |
| 8 | sgld, member noise | f32 | 0.76 ms | 1.65 ms | 2.41 ms | 32% |
| 1000 | adam | f32 | 84.9 ms | 4.1 ms | 88.8 ms | 96% |
| 1000 | sgld, member noise | f32 | 87.7 ms | 35.1 ms | 117.8 ms | 74% |
| 8 | adam | f64 | 0.75 ms | 1.26 ms | 2.18 ms | 34% |
| 8 | sgld, member noise | f64 | 0.74 ms | 1.59 ms | 2.59 ms | 29% |
| 1000 | adam | f64 | 79.2 ms | 14.4 ms | 105.0 ms | 75% |
| 1000 | sgld, member noise | f64 | 78.3 ms | 35.2 ms | 118.7 ms | 66% |

Reading the tables:
- The draw is about 1.4x faster than one sampler call per member, and 2x at B = 8.
- At B = 1000 it still dominates the step: about 80 ms, about 80 us per member, bound by kernel
  launches issued from Python.
- Why not batch more: a first version also batched the norm and the power across members and
  was about 2x faster at B = 1000 (50 to 65 ms). The confirmation review found it was not exact
  on the CPU. torch's CPU pow (and possibly a reduction) rounds an element differently, by 1
  ulp, depending on whether it falls in the vectorised body or the scalar tail of the buffer.
  So a member's samples depended on B, and with a 3-dim sector an extension did not equal a
  from-scratch run.
- Going further while staying exact would need a counter-based generator over members, which
  torch does not offer per member.
- At B = 8 the draw costs under 1 ms.
- The whole-step column is timed separately and has run-to-run noise of a few percent, so the
  parts need not add up exactly.

## Open (for the PI)

- **Rate scale.** At equal rate_lambda (and neg_lambda), an online rate tilt is P times
  weaker than a full-batch one on P samples. This is what decision 1 implies, but T5's
  rate_lambda must be chosen on the per-sample scale (about P times the full-batch value at
  equal strength).
- The minibatch SGLD bias is not measured at run time. A diagnostic, h beta lambda_max(C) /
  (2n) at the initial net, could be logged next to the step check if wanted.
- The history logs the batch's loss parts, not evaluation-set values. An evaluation-loss
  history key, computed every log_int steps on the evaluation set, would make curves smoother
  and comparable across batch sizes.
- The exp layer (presets, a shared `batch_size` field, the toy task in `ExpConfig.task`) is
  T5's. `train.batch_size` can already be an axis, as any Config field.

## Merge (2026-12-05)
Review: merge after MED-1 (the large-data and lrtune refusals), then a confirmation review: fix first (the CPU pow in
draw_batches was not bit-for-bit per member at d >= 3), fixed in round 2 with dims 3/5 and extension regressions.
main (toy-bias-prior) was merged in. PM full suite at 0906f98: 4232 passed. Fast-forwarded to main.
