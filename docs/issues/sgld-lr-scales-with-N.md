---
type: infrastructure
complexity: complex
status: in progress
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Make train.lr intensive: the SGLD step is N * lr

PI decision (2026-11-17), general rather than specific to the large-data experiment. The
SGLD step size is lr_step = N * train.lr, with N = net.N, so `train.lr` becomes the intensive
quantity. Concretely, theta <- theta - N lr grad L + sqrt(2 N lr / beta) xi. Adam is
unchanged, since the PI asked for the SGLD step only.

## Why there is a stability check
In the loss 0.5 N mse + weight_lambda/(2 beta) |W|^2:
- the data term's curvature per weight is O(1/N) (readout V^T phi / N), so N lr keeps the
  data dynamics N-independent;
- the prior's curvature per weight is weight_lambda / beta, independent of N, so the Euler
  step is stable on the prior only while N lr weight_lambda / beta stays below the existing
  bound.

The run-start step checks `_check_sgld_step_resolves_the_prior` and
`_check_sgld_step_resolves_the_loss` must therefore use the effective step N lr. The
non-spatial prior must be covered too: today the check is applied only under a spatial prior,
and a bound must also apply without one. The PI chose this rule knowing that large N will hit
the bound. A run that breaks it is refused, with N, lr and the bound in the message.

## Migration (PI: keep old runs' steps)
- Every preset and test config that uses SGLD gets `lr -> lr / N` (its own N), so its actual
  step is unchanged.
- Bump `LOSS_VERSION` (or add the rule to the hashed train payload) so that a cache written
  under the old meaning of lr is refused, not silently read with a new meaning.
- Provide a migration note or tool for existing exp.json files (`fct/exp_migrate.py` exists
  for this purpose): rewrite lr, and re-stamp hashes of finished settings whose step is
  unchanged. Document in docs/design.md.
- The notebooks that set lr for SGLD runs: list them and convert their values. Notebooks the
  PI has modified locally (linear_ring, modularity, phase_transition*, playground, spatial)
  are not touched; the PM lists the needed edits for the PI instead.

## Acceptance criteria
- An SGLD step with lr equals the old step with N lr, bit for bit, for several N.
- Each migrated preset produces the same trajectory as before its migration, bit for bit, on
  a short run.
- The step check refuses N lr weight_lambda / beta beyond the bound, with and without a
  spatial prior.
- Adam is untouched (its hashes and trajectories are unchanged). The full suite is green.
