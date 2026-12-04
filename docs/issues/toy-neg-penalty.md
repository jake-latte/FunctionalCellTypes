---
type: infrastructure
complexity: simple
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Penalise negative firing rates (toy program, T1)

The toy model (latex/article/appendix/toy.tex) needs hidden rates h >= 0, implemented softly.
See docs/issues/toy-program.md.

## What was built

- `train.neg_lambda: NonNegFloat = 0.0`. The loss gains `neg_lambda / (2 beta) * sum min(phi(h), 0)^2`
  over samples, neurons and every hidden layer, with the rate penalty's beta convention
  (`fct.train.neg_coefficient`; beta = train.beta for SGLD, 1 for Adam).
- `LossCoefficients.neg` (default 0.0), built by `loss_coefficients(tc)`, the existing constructor.
- History key `neg_l2` (the raw sum, per member for an ensemble), present only in runs with
  `neg_lambda > 0`; the log line shows it then. Runs without it log exactly the old keys, so old
  caches load, resume and extend (`_append_history` compares key sets of runs of one config), and
  every reader of `weight_l2` / `rate_l2` (phase_view, draw, notebooks) is untouched. The loss-curve
  figure (`fct.draw.LOSS_STYLES`) does not draw `neg_l2`.
- Hash: `train.neg_lambda` is in `HASH_OMITTED_AT_DEFAULT`, so it enters the train hash only when
  > 0 and every existing hash is unchanged. `LOSS_VERSION` / `RATE_FREE_LOSS_VERSION` are not
  bumped: a config without the term has exactly the loss of before, and one with it is told apart
  by the field itself in the hash (`hashed_loss_version` is unchanged and independent of it).
- Mean field refuses it: `solve_settings` (hence `run_meanfield`, `run_theory_meanfield`,
  `meanfield_problem` and the provenance derivation, all before file access) raises
  `NegativityPenaltyUnsupportedError` (a ValueError) naming `train.neg_lambda`;
  `fct.linear_theory.theory_rate` refuses it too.
- Not done: the SGLD run-start stability check (`prior_stiffness`) accounts for the weight prior
  only, as before; the negativity term's curvature is not added to it.

## Acceptance criteria and results (tests/test_neg_penalty.py)

1. Value equals a hand computation on a net with known pre-activations, phi in {id, tanh, relu};
   relu gives 0 and a zero gradient contribution; two-layer net sums both layers. Pass.
2. Gradient matches autograd of the hand formula and central finite differences. Pass.
3. With `neg_lambda = 0` the loss parts have the old keys and values (the loss is the old
   expression bit for bit), a run is bit-for-bit the run of a TrainConfig built without the field
   (Adam and SGLD), and hashes of rate-free / rate / SGLD configs are unchanged
   (also tests/test_exp_hashes.py and the pin tests in the full suite). Pass.
4. Adam and SGLD runs include it (loss differs, `neg_l2` logged, reload round-trips); the SGLD
   coefficient times beta is beta-independent and equals the rate penalty's. Pass.
5. Ensembles apply it per member (parts and loss equal the members' singles; history has a member
   axis). Pass.
6. Mean-field refusal tested (`run_meanfield`, `_config_provenance`, `theory_rate`). Pass.
7. ruff check and ruff format --check clean.

Full suite, serial (tmp/full.log, 3 h on a loaded host): 7 failed, 3991 passed. The 7 were tests
that rebuild a legacy hash payload by hand from the config dump and so had to drop the new
default-omitted `neg_lambda` like their siblings (test_config_constraints x3, test_schema,
test_sgld, test_sgld_step_scale, test_spatial_prior); no pinned hash moved. After that edit those
files plus test_exp_hashes, test_prior_convention and test_neg_penalty were rerun: 392 passed. The
whole suite was not rerun after the edit.

## Notes for T5 (not implemented)

- LOW-1: the SGLD run-start stability check covers only the weight prior. For non-whitened SGLD
  the negativity term's curvature limits the step: roughly N*lr*neg_lambda*P*lambda_max/(beta*D_in)
  < 2 is unchecked, and there is no NaN guard, so a too-large neg_lambda diverges silently.
- LOW-4: `neg_lambda` is not a shared field of `ExpConfig`, so an experiment cannot sweep or
  preset it through exp.json yet.

## Merge (2026-12-04)
Review: fix first (the Gibbs refusal, a circular test, a mid-run resume test, LOWs), all fixed. main (toy-task, toy-net-bias)
was merged in. PM full suite at a1afe03: 4052 passed. Fast-forwarded to main. The SGLD stability notes above go to T5.
