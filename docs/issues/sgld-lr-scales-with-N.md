---
type: infrastructure
complexity: complex
status: done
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

## Decisions
- Where N enters: `fct.config.sgld_step` (N * lr) is the one place lr becomes a step; it is
  applied in `fct.train._make_optimiser`, so the `SGLD` optimiser's own lr is the step and its
  temperature diagnostic `last_msd / (2 lr)` stays correct.
- Hash: SGLD train hashes fold in `SGLD_STEP_VERSION` 2 (key `sgld_step_version`); Adam hashes
  do not carry it and keep theirs, so LOSS_VERSION was not bumped.
- Rule marker (review M1): every exp.json that trains with SGLD states
  `sgld_step_version: 2` (`ExpConfig.sgld_step_version`; `exp init` writes it, every SGLD
  preset has it, `exp migrate-lr` adds it). One without it is refused, naming
  `exp migrate-lr` and the hand edit. Adam exp.json omit it. It enters no hash and no
  directory name. exp.json is therefore the authority on the rule, and `exp migrate-lr`
  converts and marks a folder without runs too.
- spatial_tiny and spatial_n_scan (PI decision 2026-11-17, review M2): they vary net.N, so one lr
  cannot keep their old steps. They take a fresh intensive lr, chosen so that the step at the
  smallest N is the old 0.01 and the run-start prior check passes far below 1 at the largest N;
  the step grows with N, as intended. spatial_tiny lr 2.5e-3 (steps 0.01, 0.02; check 2.4e-5,
  8.0e-4); spatial_n_scan lr 1.5625e-4 (steps 0.01 .. 0.16; check 5.2e-4 at every N, the
  floored prior's stiffness falling as 1/N). Their old caches are stale; their hashes are
  re-pinned.

## Review
A fresh reviewer verified the migration independently against a real old-rule folder built
with the base code (byte-for-byte equal to a fresh folder), and that the pinned fixture
differs only in its hashes. It found: H1, the notebook step-check tables and text (spatial,
spatial_exp, phase_transition_exp) understating the step by N; H2, the overlap with the PI's
locally modified files, handled by the PM at merge; M1, an unstarted old SGLD exp.json read
silently under the new meaning (the marker above); M2, the N-axis spatial presets (above); M3,
run descriptions that printed only the intensive lr (now `fct.config.lr_text`: lr and step
N lr); M4, a description note placed after the text it referred to; and low items: L1,
load_config errors in the migration not wrapped as a MigrationError; L2, the device of
re-stamped tensors undocumented; L3, the MAX_ULPS comment disagreeing with its value; L4, a
private writer used across modules; L5, lr versus step wording in docs/design.md; L6,
unexplained pinned versions in a test; L7, a harmless extra step-check call in lrtune's
evaluation (left as it is); L8, the branch behind main (fixed by merging main). All but L7 are
fixed on the branch.

A confirmation review rated the branch mergeable: it verified the marker against bypasses
(optimizer axes, `with_axes`, `exp extend`, the CLI paths), checked that Adam exp.json texts
and hashes are unchanged and that `exp migrate-lr` is safe on folders without runs. It found
N1, `exp migrate` refusing a legacy SGLD sweep.json with a message pointing to `exp migrate-lr`,
which needs the exp.json that was never written (now the sweep is validated with the marker,
its exp.json written unmarked, and the command says to run `exp migrate-lr` next); and N2,
`save_exp` writing an unmarked SGLD exp.json from an unvalidated `model_copy`, which
`exp migrate-lr` would divide by N a second time (now `save_exp` validates again). Both are
fixed and tested.
