---
type: data-science
complexity: complex
status: in review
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

## Split-half null for the seed similarity (fct/toy_analysis.py, tests/test_toy_similarity_null.py)

`split_half_similarity(Ws, sectors, n_splits, seed, kappa)` returns `SimilarityNull(within,
between, n_splits)`.
- within (B, M): two random halves of one member's neurons.
- between (B, B, M): a half of one member against a half of another, at the same size N/2.
- The diagonal of between is within. The splits come from numpy PCG64 seeded by `seed`.

Synthetic tests (10):
- two independent draws of one clustered arrangement sit at the null (within 0.03);
- arrangements rotated by 45 degrees sit well below it (between < 0.2, within > 0.8);
- an exact copy (shared neurons) sits above it;
- a single-direction member has a null of 1;
- the splits reproduce from the seed;
- an unloaded sector gives NaN;
- bad shapes and n_splits are refused.

## Presets (fct/presets/toy.json, toy_tiny.json; tests/test_toy_presets.py)

`toy`:
- The 9 settings above, as linked axes `data.toy_sector_dims+data.toy_sector_radii` and
  `net.phi+train.neg_lambda`.
- N 64, B 8, batch 256, P 4096 (evaluation set), no monitor.
- SGLD with beta 1e4, weight_lambda 1, rate_lambda 1e3, lr 0.003125 (h = 0.2), 100000 steps,
  samples from 20000 every 8000.
- The penalties are the recommendation below, pending the PI.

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
- probe;
- lr: step and beta at rate_lambda 1e3;
- rate: rate_lambda 0.1 to 1e3 at weight_lambda 1;
- neg: neg_lambda 1e4 and 1e5;
- spectra: all three spectra at B = 8, for the preset's values and the strong-positivity
  alternative;
- the split-half null on six settings.

GPU time: 2.5 h of summed training wall time, plus about 0.7 h for a stopped first spectra
attempt. Up to six processes ran at once, so the elapsed time was about 1.5 h.

What the numbers show:
- **The penalties carry no beta, so their scale sets the temperature of the representation.**
  - At weight_lambda 1e-4 and rate_lambda 10 (probe), the hidden layer behaves as if it were
    at equipartition:
    - the bias L2 is near N / (rate_lambda + 1);
    - half the rates are negative;
    - the mixing is 0.8;
    - b is near 0.
  - With weight_lambda 1, raising rate_lambda moves q^1/q^0 at two-lambda from 0.98 to 1.93
    (predicted 1.01 to 1.99, the shift included) and the off-block mass from 0.09 to 0.04.
- **beta.**
  - At rate_lambda 1e3, beta 1e3 leaves the fit at 9-29% of the signal: the fit does not bind.
  - beta 1e4 gives 0.1-0.7%, and beta 1e5 (with neg_lambda 1e5) 0.01-0.14%.
- **Step.**
  - h = 0.2 is stable and converged for all three activations: histories finite, the q-ratio
    drift over the last half at most 0.05.
  - At beta 1e5 the mse still drifts down by 19-32% between the last two quarters. It is at
    0.01-0.14% of the signal.
  - h = 0.5 is fine at 20000 steps.
  - h = 2 degrades the fit (1-27% of the signal) at beta 1e4 and 1e5. The minibatch gradient
    noise scales with h beta, so this is the likely cause; it was not measured.
  - Rule used: h max(rate_lambda, neg_lambda) / beta <= 0.2 and h <= 0.5.
- **neg_lambda.**
  - The PI's neg_lambda 1 has no measurable effect once rate_lambda >= 10: the non-negative
    fraction is 0.48-0.51 and b/b* is about 0.
  - neg_lambda = 10 rate_lambda gives 0.59-0.80 (0.74-0.80 for id) and b/b* 0.12-0.37.
  - neg_lambda = 100 rate_lambda (1e5, beta 1e5) gives 0.93-0.94 and b/b* 0.55-0.64. It also
    lowers the mixing from 0.75 to 0.42-0.50 and the off-block mass from 0.03-0.04 to
    0.014-0.019.
  - relu: non-negative by construction. b/b* is -0.04 to -0.06, and q^1/q^0 is 1.6-1.7
    against 1.99.
- **Seed similarity:** between seeds is 0.02-0.09 above the split-half null in all six
  settings checked.

## Recommendation for the PI (not decided here)

- **weight_lambda 1, rate_lambda 1e3, beta 1e4, h = N lr = 0.2 (lr 0.003125 at N = 64), the same
  for id, relu and tanh.** This is what the `toy` preset now holds.
  - The bias prior's pull is 1e-3 of the rate term's.
  - The prior shift is 1.3% of min(lambda + a^2) at two-lambda (0.3% at iso, 0.5% at two-d).
  - The fit is at 0.1-0.7% of the signal.
- Trade-off along rate_lambda (at weight_lambda 1):
  - Higher rate_lambda gets closer to toy.tex: the shift and the bias prior shrink, and
    q^1/q^0 approaches the prediction.
  - The cost is a stiffer loss (h <= 0.2 beta / max(rate_lambda, neg_lambda)) and so more
    steps.
  - rate_lambda 1e2 gives a shift of 13% (taken into the prediction exactly only for id) and
    q^1/q^0 of 1.74-1.85 against 1.91. It is cheaper.
- **neg_lambda is the open issue.**
  - toy.tex's positivity needs neg_lambda >> rate_lambda. The decided neg_lambda 1 leaves id and
    tanh without positivity at any rate_lambda that makes the energy, not the prior, set b.
  - Proposal: neg_lambda = 100 rate_lambda (1e5) with beta 1e5 and h = 0.2, the "neg1e5"
    variant measured above.
  - That changes a PI decision, so the preset keeps neg_lambda 1 until the PI chooses.
- weight_lambda 1e-4, the brief's example, is not recommended: the representation is then set by
  equipartition (probe). That is why the scan was run at weight_lambda 1.

## Open

- The mixing summary stays at 0.42-0.80 in every tuned setting, against toy.tex's 0. Not
  resolved. It falls with stronger positivity.
- At two-d, q^1/q^0 is 1.14-1.21 against a predicted 1.03, in every variant.
- The split-half null may be biased low: two halves of one member together make its Q~, which
  is driven toward isotropy, so they are complementary. A second null was not built. One
  option is the similarity of one member with itself at two well-separated chain samples.
- For T5b: the SLURM commands, the final n_epochs (the full preset has 100000 steps; the
  spectra runs used 60000), and the results note.

## What I ran

- Targeted tests (presets, hashes, phase-transition preset, toy presets, exp toy, the null,
  toy analysis): 276 passed.
- ruff check and ruff format --check on fct, tests and scripts: clean.
- Full suite at f2505e6 (tmp/full.log): 4297 passed, 16 warnings in 2383.10s. The only commit
  after it, 89e5719, touches scripts/toy_tune.py alone, which no test imports.
