---
type: infrastructure
complexity: simple
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Audit a cached mean-field result against the solver's health checks before using it

Raised by the review of `outer-run-health-guard` (2026-10-28). `max_h2_prior_ratio` is hashed
only off its default, and no hash covers the health checks themselves, so a meanfield cache
written before the outer-gradient run was checked keeps its hash and `load_meanfield` /
`run_meanfield` return it, even where the current solver would have retaken or rejected a step
(escaped chains, divergences, resets, an ESS drop) and produced a different result, or raised
`UnhealthySolveError`. Moving the hashes would invalidate every cache, including the large
majority the checks never touch; auditing the cached history finds the affected ones.

## Plan
1. A pure function `audit_history(history, solver_cfg) -> list[str]` in `fct.meanfield`: the
   outer steps and layers whose recorded outer-gradient run fails what `_sampler_sound` checks
   and the history records: `hmc_h2_ratio` > max_h2_prior_ratio, `hmc_reset` > 0,
   `hmc_div` / (n_chains x n_trans_outer) > max_div_frac (HMC), and under importance sampling
   an `hmc_ess_frac` drop below min_ess_drop x that of the step before (the step-to-step h2
   growth needs the inner point before, which the history does not hold: say so, do not guess).
2. `load_meanfield` and `run_meanfield` (on a cache hit) run it: a non-empty audit refuses the
   cache loudly (a `StaleCacheError` subclass naming the steps, layers and values), with an
   explicit opt-out for inspection (e.g. `allow_unhealthy=True`) that logs the findings.
3. The CLI and the exp status report such a cache as one line / a distinct status
   ("unhealthy"), not as fresh.

## Acceptance criteria
- Unit tests on synthetic histories: a history with one step at h2/prior 3e3 (or one reset, or
  a divergence fraction above the bound) is refused with the step and value in the message; a
  clean history loads unchanged; the opt-out returns it and logs the findings.
- Every existing cache fixture and test cache passes the audit (the pinned solves, the
  exemplar's defaults).
- design.md (cache section) states what is audited, what cannot be (h2 growth), and why the
  hash does not cover it. Full suite green; ruff clean.

## Also (from the re-review of outer-run-health-guard)
- The eps-collapse check cannot be audited either: `eps_ref` (the warm-up step size) is not
  stored in the history. Name it alongside h2 growth as not checkable.
- A checkpoint saved before `n_retry_outer_run` / `outer_run_dropped` existed resumes without
  those columns for the whole history, including steps run under the guard (`_outer_step`
  appends only keys the restored history has). Backfill them with NaN on restore, or document it.

## Result
- `fct.meanfield.audit_history(history, solver)` and `UnhealthyCacheError(StaleCacheError)`;
  `load_meanfield` and `run_meanfield` (cache hit, before solving) audit and refuse, with
  `allow_unhealthy=True` logging the findings. `exp status --stage solve` shows `unhealthy`
  (counted apart), `exp run` / `fct solve` refuse in one line.
- Audited: h2/prior bound; under HMC resets and the divergence fraction; under importance
  sampling the absolute `min_ess_frac`. Not auditable (the reference is not stored): h2 growth,
  eps collapse (`eps_ref`), the importance ESS drop (`ess_ref`) and MC error growth (`mc_ref`).
- A sampled history lacking an audited column (none exist: all have been in HISTORY_KEYS since
  the solver was written) skips that check with an `UnauditedCacheWarning`.
- Exact linear histories (any `exact_*` column) are not audited; a history of neither kind
  raises `MalformedHistoryError` (status `malformed`).
- A checkpoint missing a history column resumes with it completed as NaN, except the net columns
  and the audited ones (absent stays absent, with the warning); `load_meanfield` returns the same
  completed history.
- No hash changed.

## Record
Review round 1: found / fixed
- Exact caches before cd3d303 lack `exact_error_estimate` and were refused: any `exact_` key now
  marks the exact solve (test with a pre-cd3d303 history).
- The relative importance ESS check compared with the previous outer run, not the solver's
  `ess_ref`, and refused accepted solves: dropped (a real accepted importance solve, seed 7,
  min_ess_drop 0.8, now passes); the absolute `min_ess_frac` check added with boundary tests;
  MC error growth named as not auditable.
- Premise corrected: no real sampled cache lacks the audited columns; `setting_unaudited` and the
  `, N unaudited` count removed, the warning kept as a defensive path.
- `run_meanfield` audits from the memory-mapped history plus the hash, with no second
  `require_exact_linear` and no second full load.
- Restore completes every missing `HISTORY_KEYS` column (not only the guard ones);
  `load_meanfield` does the same; an old checkpoint resumes end to end.
- A malformed history is its own status (`malformed`) and error, not "stale"; public
  `history_from_lists`; `exp status` reads each final.pt once (`read_payload`); the refusal
  message names the failing check without guessing when it was solved; the warning points at the
  caller; tests for h2 exactly at the bound and the exemplar defaults.

Review round 2: found / fixed
- NaN-backfilled audited columns made the audit refuse a resumed solve the solver accepted:
  `complete_history` no longer completes `AUDITED_COLUMNS`; a test resumes such a checkpoint and
  loads it with the warning and no findings.
- Per-check predicates (`_h2_ok`, `_div_ok`, `_reset_ok`, `_ess_floor_ok`) are shared by the
  solver and the audit.
- `MalformedHistoryError` is user-fixable for `fct solve` and `fct plot` (one line).
- A hash-matching final.pt without a history is `MalformedHistoryError` in `solve`/`run_meanfield`,
  `load_meanfield` and `malformed` in `exp status` (no KeyError on one path, "done" on another).
- `run_setting` reuses the findings of its one `_solve_state` read.
- The audit moved into `solve`'s cache-hit path (and the sampled hit path), after hash and
  provenance (`_check_provenance`), before completion; `run_meanfield` just passes
  `allow_unhealthy`. `check_cache_health` is in the design.md API block, `_findings` has a
  docstring, `unaudited_columns` is private.
- Merged main (readout gain); no pinned hash moved.
