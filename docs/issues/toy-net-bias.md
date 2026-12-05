---
type: infrastructure
complexity: complex
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Optional biases in the network (net.bias)

Work item T2 of `toy-program.md`. The toy model (latex/article/appendix/toy.tex) is
h = U z + b, f = V h + c. The hidden bias b lets the rates be non-negative for a symmetric,
zero-mean input, and the output bias c cancels V b. The fct MLP had no biases.

Superseded in part (2026-12-05): the output bias now enters as c / sqrt(N), the biases have a
Gaussian prior N(0, train.bias_var), and SGLD with biases no longer needs a rate penalty. See
`toy-bias-prior.md`; the sections below describe the design as merged on 2026-12-04.

## PI decisions (2026-12-04)
- An opt-in `net.bias: bool = False`, entering the hash only when true, so every existing hash
  is unchanged.
- Hidden biases b_l (one N-vector per hidden layer) and an output bias c (a D_out-vector).
- No prior on the biases. They are not in weight_l2. b is penalised only through the rate term
  (E‖h‖² when rate_lambda > 0), c only through the fit. Under SGLD the biases get Langevin
  noise like every parameter, and c's prior is flat (improper), confined by the MSE.
- The mean-field theories and the spatial priors refuse `bias = true` with a clear error.

## Acceptance criteria
1. With bias = false everything is bit for bit as before: pins, fixtures,
   tests/test_exp_hashes.py, and the model and train tests.
2. With bias = true, a linear L = 1 net trained with Adam fits y = M z + const to tight
   tolerance. With phi relu, zero-mean inputs and a target that needs offset neurons, the
   hidden bias is used.
3. weight_l2 excludes the biases; the rate penalty includes them through h.
4. EnsembleMLP members have independent biases.
5. Checkpoints and samples round-trip the biases. Old checkpoints without biases still load
   when bias = false.
6. Mean-field and spatial configs with bias = true are refused, as tested.
7. ruff is clean, and the full suite passes serially.

## Design
- **Where b enters.** b_l is added inside layer l's pre-activation:
  - h¹ = U x / √D_in + b_1;
  - h^{l+1} = g J_l φ(h^l) / √N + b_{l+1}.

  H (what `forward` returns) therefore holds the bias, and every reader of φ(H) sees the shifted
  rates: the rate penalty Σ φ(h)², T1's negativity penalty on min(φ(h), 0), the MIR and
  spectrum monitors, and the analyses. b is not scaled: it is in the units of h, like the
  pre-activation itself.
- **Where c enters.** Z = c_r Vᵀ φ(h^L) / N + c, where c_r is the readout gain
  (`readout_gain`: 1, or √D_out). c is not scaled by c_r. The gain normalises a sum over N
  neurons, so that the fit and the kernel stay O(1). c is one number per output, with no sum
  to normalise. A gain on it would only rescale its parametrisation, not change what the net
  can represent. With a flat prior it would not change the law either.
- **Storage.** There are two parameters, "b" of shape (L, N) and "c" of shape (D_out,). An
  ensemble has (B, L, N) and (B, D_out), member j's at index j. Only a net built with
  `bias = true` has them. A bias-free net has exactly the parameters, state dict and forward
  pass it had: a no-bias forward adds nothing, not even a zero, so H and Z are bit for bit the
  same. The parameter order is U, V, b, c, J.<k>. The module's own parameters come before the
  J list's, in the state dict as in the optimiser. `fct.train._append_optim` relies on these
  two orders agreeing, and they do.
- **Initialisation.** The biases start at 0 under both `net.init` laws ("standard" and
  "prior"). There is no prior to draw from, and they draw no random numbers. So a seed gives
  the same weights with or without biases, and at the start the same function. A test checks
  this.
- **Prior and loss.** `MLP.weight_l2` and `EnsembleMLP.weight_l2` sum the weights only
  (`fct.model.weight_items`; `BIAS_NAMES = ("b", "c")`). `effective_weights` returns the
  weights only. The loss is unchanged in form: 0.5 N mse + prior · weight_l2 + rate · rate_l2.
  The bias enters it only through h (rate_l2) and Z (mse). LOSS_VERSION and MODEL_VERSION do
  not move, because a bias-free net's loss and forward pass are unchanged.
- **SGLD.** `fct.sgld.SGLD` steps every parameter, so the biases get gradient and noise.
  Member noise streams cover them like the weights.
- **SGLD with rate_lambda = 0 is refused.** `Config` raises a ValueError when
  `net.bias and train.optimizer == "sgld" and train.rate_lambda <= 0`. I refused rather than
  warned, because a warning would let a sampler run on an improper posterior and fill a
  sample store with meaningless draws. The fix is cheap (set rate_lambda > 0, or use Adam),
  and refusing at load time costs nothing. Without the rate term, b has no restoring force
  for any φ. For φ = id the direction (b, c) → (b + δ, c − c_r Vᵀδ / N) leaves the output
  unchanged, so it is exactly flat. With rate_lambda > 0 the law is proper in b for φ = id,
  since the rate term grows like |b|². Adam is allowed with rate_lambda = 0: an optimiser
  converges to some point of a flat valley.
- **Hash.** `"net.bias": False` is in `HASH_OMITTED_AT_DEFAULT`. It is also a shared
  `ExpConfig` field `bias`, omitted from exp.json at its default
  (`EXP_JSON_OMITTED_AT_DEFAULT`), so no exp.json text and no exp hash moves.
- **Refusals.** `fct.config.BiasUnsupportedError` (a ValueError) is raised by
  `refuse_bias(net_cfg, reader)`:
  - the mean field: `fct.meanfield._run_settings`, first, so `run_meanfield`,
    `run_theory_meanfield` and `config_linear_problem` refuse, and through it the
    continuation, ring_meanfield and linear_variants_view. `meanfield.solve` refuses a
    comparison net that has biases (`_check_single_net`). Each refuses before any file
    access;
  - the linear theory: `fct.linear_theory.network_parameters`, and through it everything in
    linear_theory and linear_ring;
  - the Gibbs sampler: `fct.gibbs.problem_from_config`;
  - the spatial mean field: `fct.spatial_meanfield.spatial_meanfield_inputs`;
  - the spatial prior: a `Config` validator refuses `spatial` together with `net.bias`. A net
    with biases cannot be whitened (`MLP._set`), and `make_weight_penalty` already refuses a
    parameter the spatial factors do not cover.

  The refusals inside the theory functions also catch a config built by `model_copy`, which
  skips the validators.

## Reader checklist
Every reader of the network's parameters, and what it does with biases:

| reader | result |
|---|---|
| `MLP.__init__`, init "standard" / "prior" (`make_net`, `_make_member`, `make_net_from_config`) | handles: biases are zero, no draw; under "prior" W is scaled and the biases stay 0 |
| `MLP.from_weights` | handles: optional `b`, `c`, both or neither, shapes checked |
| `MLP.forward`, `EnsembleMLP.forward` | handles (Design) |
| `weight_l2` (MLP, ensemble per member) | excludes the biases |
| `effective_weights` | weights only |
| `EnsembleMLP.__init__` / `member` | stacks and slices the biases per member; refuses members that differ in having them |
| `fct.train.compute_loss` | the rate term includes b through h; the mse includes c; the prior excludes both |
| `make_weight_penalty` / `spatial_weight_penalty` / `_correlate` | spatial with bias refused at config; the penalty path also refuses uncovered parameters |
| `_check_sgld_step_resolves_the_prior` | unchanged: the biases add no prior curvature |
| `fct.sgld.SGLD`, `MemberNoise` | handle: generic over parameters |
| Adam | handles: generic |
| checkpoints / final.pt (`_payload`, `_restore`, `_net_from_payload`, `load_trained`, `load_latest_checkpoint`) | handle: the state dict holds b and c; the net is built from the config. A bias-free checkpoint loads under bias = false; under bias = true it is refused by the hash, and by `load_state_dict` (missing keys) |
| ensemble extension (`append_members`, `_append_optim`, `trained_member_count`) | handle: generic over state dict entries; the member count is read from U |
| samples (`sample_state`, `write_sample`, `merge_sample`, `SampleSet`, `sample_net`) | handle: generic over state dict entries; `sample_net` builds from the config |
| `member_parameter_count` (sample budget) | counts the biases (they are stored) |
| monitors: MIR (`make_mir_monitor`) and spectrum (`make_spectrum_monitor`) | handle: they read φ(H) / H from the forward pass, which holds b |
| `fct.analyse` (`grid_predictions`, `get_grid_predictions`) | forward-based. The cache fingerprint is now `net_fingerprint`, the sum of squares of every parameter, which equals the old weight_l2 bit for bit without biases |
| `fct.exp_view.layer_rates`, `phase_view` (MIR views, `ensemble_outputs`) | forward-based |
| `phase_view.weight_kernels` | weights only (via `effective_weights`): kernels of the weight matrices, which the biases are not |
| `fct.large_data` (`hidden_features`, `order_parameter`, `observables`, `as_net`) | a net is forward-based; a bare weight mapping with extra keys (b, c) is refused (a test covers this); `as_net` loads strictly |
| `fct.large_data_view` | via `sample_net` and the forward pass |
| `fct.report`, `fct.draw`, `fct.exemplar`, `fct.explanations` | forward-based, or through the mean field (refused) |
| mean field (`meanfield`, `linear_meanfield`, `ansatz_meanfield`, `continuation`, `ring_meanfield`, `linear_variants_view`) | refuse |
| linear theory (`linear_theory`, `linear_ring`), Gibbs (`gibbs`, `gibbs_scan` through `linear_theory`), `spatial_meanfield` | refuse |
| `fct.spatial`, whitening | refused at config; `Whitening` cannot be built with biases |
| `ExpConfig` → `NetConfig` (`_base_config`) | passes `bias`; any axis may name `net.bias` |

## Tests (tests/test_net_bias.py, written first, then made to pass)
- Off: the default is false, and the hash is unchanged by an explicit false, and moved by
  true. A bias-free net holds only its weights. With zero biases, the weights and the forward
  pass are bit for bit the bias-free net's. The parameter order is the state dict order.
- Forward: each b_l is added to its pre-activation, and c to the output, not scaled by the
  gain (L = 1, 3). `effective_weights` returns only the weights. `from_weights` takes both
  biases or neither, with shapes checked.
- Learning:
  - Adam fits y = M x + const with a linear net to mse < 1e-10. Without biases the mse
    stays > 1.
  - relu on x ∈ [−1, 1] (zero mean, symmetric) fitting relu(x − 0.3): with the hidden bias
    trained the mse is < 1e-4. With it frozen at 0 (c still trained) the mse is more than 30
    times larger, and the trained |b| reaches over 0.1.
- Penalties: weight_l2 is unchanged by the biases and receives no bias gradient. With
  U = J = V = 0 and φ = id, rate_l2 = P Σ_l |b_l|², and its gradient on b is 2 P b.
- Ensembles:
  - members hold independent biases, the forward pass is each member's, and `member` gives
    them back;
  - weight_l2 is per member, without biases;
  - the gradient on each member's bias is its own;
  - mixing members with and without biases is refused;
  - `make_net` with B > 1 builds the biases.
- SGLD moves b and c.
- Round trips:
  - final.pt (Adam);
  - an interrupted run resumed equals an uninterrupted one, bit for bit (Adam and SGLD);
  - SGLD samples with B = 2 hold b and c, and `sample_net` gives the float32 values, also
    for one member;
  - a bias-free state dict loads under bias = false and is refused under bias = true.
- Refusals: SGLD with rate_lambda = 0 (while SGLD with a rate term and Adam without one
  load); a spatial prior; `config_linear_problem`, `run_theory_meanfield` and `run_meanfield`
  (nothing written); `meanfield.solve` with a biased comparison net; the linear theory; and
  `large_data.hidden_features` given bare weights with biases.
- Experiments: `bias` is omitted from exp.json at its default and reaches the setting's
  `NetConfig`.

## What I ran
- The new tests: 31 passed.
- Targeted existing suites (model, ensemble, train, train pins, config, config constraints,
  readout, sgld, sgld samples, analyse, whitened and spatial prior, phase view, ensemble
  readers, large data) with the new tests: 654 passed after one test fix.
  `test_train_section_hashes_hold_the_loss_version` builds the expected hash payload by hand
  and deletes every field omitted at its default, so it now deletes `net.bias` too. The hash
  itself did not move: the pinned hashes pass unchanged.
- `ruff check` and `ruff format --check` on fct and tests: clean.
- The full suite, serially, to tmp/full.log: 3995 passed, 3 failed. Two of the failures are
  hand-built pins that also had to leave out `net.bias`: the default-omission table in
  tests/test_schema.py and the SGLD step-rule hash payload in tests/test_sgld_step_scale.py
  (the hash itself did not move). Both are fixed in review round 1. The third,
  `test_a_trained_scaled_readout_survives_reloading_and_the_view`, lost its session fixture's
  directory under tmp/pytest during the run, and it passes when run again.

## Open for the PI
- **Saturating φ under SGLD.** For a φ that flattens out on a half-line (relu exactly, and
  sigmoid and tanh asymptotically), the law is improper in b even with rate_lambda > 0. A
  hidden bias deep in the flat region makes the neuron constant, and no term of the loss
  grows there. For relu it is exactly flat: a dead neuron gets zero gradient from every term,
  so b_i random-walks. T1's negativity penalty does not help: min(φ, 0)² is 0 for relu and
  bounded for tanh. The config check refuses only rate_lambda = 0. Should SGLD with biases
  also require φ = id, or a weak prior on b? The PI's decision was "no prior", so I have not
  added one. Under Adam, or SGLD at the toy's settings over finite runs, this may not matter
  in practice. (Raised again in review round 1 as MED-2.)

## Review round 1 (verdict: merge)
Fixed on this branch:
- LOW-1: `BiasUnsupportedError` is in the CLI's `USER_FIXABLE_ERRORS`, so it is reported in
  one line with no traceback. Tested.
- LOW-2: tests for the refusals that only `model_copy` reaches, since it skips the config
  validator: `gibbs.problem_from_config`, `spatial_meanfield_inputs`, and a whitened `MLP`
  given biases.
- LOW-3: the `hidden_features` refusal test now matches `got also ['b', 'c']`.
- LOW-4: the `run_meanfield` docstring lists `BiasUnsupportedError` among its refusals
  before any file access.
- LOW-6: `MLP.from_weights` (through `_check_biases`) refuses biases whose dtype or device
  differs from U's. Tested.
- The two stale pins from the full suite (see "What I ran").

Not done: LOW-5 (it would move a source pin) and LOW-7 (a rename).

Both MED items were resolved by the PI on 2026-12-05 and implemented in `toy-bias-prior.md`:
MED-1 by the scaling Z += c / sqrt(N); MED-2 by a Gaussian prior on every bias (train.bias_var),
which makes the law proper in b for every phi, so the rate_lambda > 0 requirement was removed.

OPEN FOR THE PI at the time (RESOLVED, see above):
- **MED-1: the output bias c makes SGLD about N times stiffer.** Under the loss
  0.5 N mse, c enters Z unscaled, so its curvature is about N / D_out. A weight's
  curvature is O(1), set by its prior, because the 1/N readout shrinks its data term. At an
  SGLD step sized for the weights, c is about N times stiffer, so it caps the stable step. One fix would be to scale it
  like the rest of the readout, Z += c / sqrt(N) (or c / N). That changes the parametrisation
  of c, not what the net can represent. It needs a decision on the scaling, and the model
  version would have to move with it.
- **MED-2: the law in b is improper for relu and tanh even with rate_lambda > 0** (see the
  open question above). Dead relu neurons have zero gradient in b from every term, and the
  tanh rate penalty is bounded in b. The SGLD validator refuses only rate_lambda = 0. The
  options are to require phi = id for SGLD with biases, to add a weak prior on b (against
  the PI's "no prior" decision), or to accept it for finite runs.

## Merge (2026-12-04)
Review: merge, after one round of LOW fixes. main (toy-task) was merged in; the test_schema table keeps both net.bias and the toy fields.
PM full suite at 96debc8: 4019 passed. Fast-forwarded to main. MED-1 (c/sqrt(N)) and MED-2 (SGLD with relu/tanh
and biases) stay open for the PI, before T5 chooses an optimiser.
