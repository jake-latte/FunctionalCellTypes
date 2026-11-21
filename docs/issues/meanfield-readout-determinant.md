---
type: infrastructure
complexity: complex
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Put the readout determinant term into the mean-field action, and solve on all P points

Follow-up to `meanfield-readout-gain` (its review, 2026-11-21). PI decisions, 2026-11-21: include
the term in the solver, **globally** (every solve, with a hash bump), and the exact linear solve
uses **all P training points by default**.

## Why
Integrating out the D_out readout columns gives, per N, the term
S_det = (D_out / 2N) log det(I + Φ_L / α_eff) = (γ/2) log det(α_eff I + Φ_L) + const, with
γ = D_out / N (`latex/notes/large_data_saddle_point.tex` eq. 4.2; the review confirmed the
coefficient by integrating V out of fct's own `MLP.forward` and `compute_loss`). The action of
`fct/meanfield.py` omits it, so the solver equals the note's saddle only as γ → 0. The size of
the error (relative, in Φ): with readout "N", about 0.07·γ at β = 10 (0.1–0.9% for the
linear_variants finite preset, 3% at β = 1e3); with sqrt_D_over_N, about 0.45·γ (63–67% at the
large_data ratio γ = 1, where it flips tr Φ from 1.3× to 0.82× the prior's). So without it the
solver is unusable on the large_data and linear_variants extensive presets.

Separately, `_make_problem` solves on `meanfield.n_points` (default 100) points, with α from that
n, not from the network's `data.P`; on large_data (P = 128…2048) the solve is a 100-point problem,
and nothing warns.

## Plan
1. **The term.** ∂S/∂Φ_L gains +(γ/2) A, where A = (α_eff I + Φ_L)⁻¹ is already computed, so the
   last layer's conjugate becomes Φ̂_L = −2c A YYᵀ A + γ A. Equations (a), (b), the hidden layers
   and the tilts below L do not change. In the range basis, A = blockdiag((αI + Φ_r)⁻¹, α⁻¹ I):
   the range block gains γ(αI + Φ_r)⁻¹ and the null block of Φ̂_L gains (γ/α) I, which the
   closed-form `lift` must carry. The same term goes into the sampled path's last-layer gradient
   so the two paths keep one action, though the sampled path stays unreachable for now
   (deferred). Report the term in the history (e.g. `s_det`) and, if the solver reports an
   action value, include it.
2. **γ.** γ = D_out / net.N, read from the config (net.N is already hashed in `net`).
3. **Points.** For the exact phi = id solve, n_points defaults to `data.P` (all training points),
   so α_eff = λ P D_out / (β c_r²) matches the network. An explicit smaller `meanfield.n_points`
   is still allowed; then log one line that it is a subset problem with α from that subset.
   Check that the cost at P = 2048 is fine (measure).
4. **Hashes.** A hashed action version moves every solve hash deliberately; regenerate the pinned
   meanfield/solve hashes (presets, fixtures) in one commit that says why. Old caches must become
   *stale*, never silently loaded. The train/data/net hashes do not move.
5. **Docs.** design.md (the action, the hash version, the points rule), the module docstrings,
   and a short addition to the notes giving the modified equation (c) and the null-block lift.

## Acceptance criteria (tests first)
- Per-mode oracle at finite γ: an independent solve of the note's per-mode saddle *with* the
  +γ R term agrees with the exact solve to 1e-8 relative, at several γ (1, 1/2, 1/8, 1/64),
  c² ∈ {1, D}.
- Large data: on the large_data constants (P = 2N, D = N, β = 10, λ = 1) the solve now equals
  `scripts/large_data_theory.py`'s finite-γ saddle (with γR) to 1e-6 relative at N = 16…128; the
  previous O(1) gap test is replaced.
- γ → 0: with N → ∞ at fixed D, the solve tends to the old action's (difference ∝ γ).
- Null-block lift: the lifted Φ̂_L's null-space block equals (γ/α) I plus the old term to
  round-off.
- n_points defaults to P for the exact solve; an explicit subset logs its line; the α recorded in
  the payload is from the points used.
- Every solve hash moved, and is pinned anew; an old-version cache is reported stale, not loaded.
- Full suite green; ruff adds no errors.

## Also fold in (low findings of the readout-gain confirmation review, same code)
1. `_check_provenance` refuses a cache when the cfg overrides both alpha and learning_prefactor
   even though the gain then has no effect: compare the effective constants (and now gamma /
   action version / points used), and the gain only when it affects them.
2. `load_meanfield` reads final.pt with only the hash check: run the same provenance check there.
3. The `solve` docstring says the hash does not cover D_out — wrong. State the real gaps.
4. The fixture provenance: commit a small script under scripts/ that regenerates any fixture
   this item creates.
5. `_checked_gain_squared`: reject bool, convert to float first, and check the derived constants
   are normal floats, not just c_r².
6. Add one test of provenance on the sampled checkpoint payload path.

## Result (tests in `tests/test_meanfield_readout_determinant.py`)
- **The term.** `fct/linear_meanfield.py:last_tilt` is (c) with + γA; `lift_tilts` gives the null
  block -2c a_n a_nᵀ + (γ/α) I; `fct/meanfield.py:_last_stein_target` carries + γA on the sampled
  path. `LinearProblem.gamma`, `_Problem.gamma`; `solve(..., gamma=0.0)` (0 = N → ∞ at fixed
  D_out; a direct solve knows no width), `run_meanfield` passes D_out / net.N. History key
  `s_det` = (γ/2) ln det(I + Φ_L/α) (exact: from the r × r range block; sampled: next to
  trace_term / learning_term). There is no total action value to add it to.
- **Per-mode oracle** (brentq on the note's per-latent equation with + γR), γ ∈ {1, 1/2, 1/8,
  1/64} × c² ∈ {1, D}: worst relative error in Φ 8.7e-11.
- **Autograd oracle**: ∂S/∂Φ = ∂S/∂Φ̂ = 0 of the Gaussian action with (γ/2) ln det(αI + Φ_L), L = 1,
  2, 3, singular Φ0, γ = 1/4 and 1, below 1e-8.
- **Null block**: P_n Φ̂_L P_n = P_n[(γ/α)I - 2c YYᵀ/α²]P_n to 1e-12, and (c) holds densely to 1e-10;
  at Y = 0, Φ̂_L = γA.
- **Large data** (P = 2N, D = N, β 10, λ 1, γ = 1): the solve equals the finite-γ saddle of
  `scripts/large_data_theory.py` to 9.7e-9, 9.6e-9, 1.7e-8, 1.2e-8 at N = 16, 32, 64, 128;
  tr Φ / prior's is 0.83, 0.74, 0.82, 0.88 (1.29–1.36 without the term). The old O(1) gap tests
  are gone.
- **γ → 0** (D = 16 fixed): distance to the γ = 0 solve 0.386, 0.212, 0.0566, 0.0286, 0.0144 at
  γ = 1, 1/2, 1/8, 1/16, 1/32 (halving).
- **Points**: `meanfield.n_points` defaults to None = all training points
  (`MeanFieldConfig.points(P)`); an explicit smaller n logs one "subset problem" line;
  final.pt records `n_points` and the α of the points used. `run_meanfield` refuses a dataset
  whose P or D_out is not the config's (`fct.data.task_dims`).
- **Cost at P = 2048** (large_data N = D = 1024, rank-3 inputs, γ = 1): 10 sweeps, 3.1–3.4 s on
  16 CPU threads (the old action took 29 sweeps, 6.2 s). The iteration is r × r; the P × P lift
  and history are formed densely per sweep and cost seconds, so nothing was optimised.
- **Hashes**: `fct.config.MEANFIELD_ACTION_VERSION = 2` is folded into every hash holding the
  meanfield section (key `meanfield_action_version`). Moved and re-pinned: every "solve" entry of
  `tests/fixtures/preset_hashes.json` (all 17 presets), `meanfield_hashes.json` (default
  a3e5ccd2d603 → dabdc87d34c8 / 1d7593e6a04d → a53b8eae5d01; legacy faf9422d60cc → 6c435a65d018 /
  ce1a12f2a0e5 → 708d099a39ca), the default id result hash b5eaf795243a → e14dcc2627e5, the RESULT
  pins of test_prior_convention, test_readout and test_sgld. No data, net or train hash moved (the
  regeneration script checks it for the presets). A v1 cache is `stale` in `exp status` and
  refused by `run_meanfield` / `load_meanfield`; a final.pt without the record is refused under
  any hash.
- **Fixture**: `meanfield_exact_linear_readout_n.pt` now pins the new action (γ = 1/2), written by
  `scripts/regenerate_meanfield_fixtures.py` (which also rewrites the preset solve pins).
- **Fold-ins**: (1) the record compares action version, n_points, gamma and all four effective
  constants, and the readout gain only while the cfg leaves alpha or learning_prefactor to it;
  (2) `load_meanfield` checks the record built from the config (`_config_provenance`);
  (3) `solve`'s docstring states the real gaps; (4) the regeneration script; (5) the gain is
  converted to float (bool refused, 10**200 and 10**400 give the ValueError), and prior_scale,
  alpha and learning_prefactor must be normal positive floats; (6) a unit test of the record on
  the sampled checkpoint path (`_solve_sampled` resume with another gamma is refused).

## Open for the PI
- **Convergence at γ ≈ 1 with α ≪ Φ and L ≥ 2** (follow-up item linear-meanfield-convergence).
  In the damped Picard iteration γA feeds Φ_L back into the last tilt with gain
  ≈ γ(Φ_L/(α + Φ_L))² per sweep. Harmless on large_data (α comparable with Φ: 10 sweeps at γ = 1)
  and on every shipped preset (review round 1 checked them). At γ near 1 with α far below the
  kernels and L ≥ 2 the contraction per sweep tends to 1: measured 0.998 per sweep on the tiny
  preset (N = D_out = 8, γ = 1, α = 1.6e-5), residual 6e-8 at the 10⁴-sweep cap. The Y = 0
  reference solve and then the data solve each run to the cap before UnconvergedSolveError, so
  such a failure is slow as well as loud. At L = 1 the per-mode root is unique for every γ (the
  reviewer's correction of my earlier "γ > 1 does not contract" claim). The exp-solve pipeline
  tests use the tiny preset at N = 32 (γ = 1/4). An implicit last-layer update I tried (Φ_L as
  the positive root of φ² + (α + (γ−1)k)φ − αk = 0 per eigenvalue k) converged at L = 1 in 150
  sweeps but made L = 2 slower and P = 2048 take 52 sweeps instead of 10, so it was reverted.
- **Presets with an explicit `meanfield.n_points = 100`** keep solving a 100-point subset (now
  logged): phase_transition (id, P = 128), linear_ring and linear_ring_equivalence (id, P = 256),
  spatial_exp's id axis (P = 128), and linear_ring_tiny (P = 32 < 100, so its solve stage still
  refuses). Removing the key would make them solve on all points; not done, since it changes
  what those presets state.

## Record

### Implementation (worker, 2026-11-21)
Tests first (`tests/test_meanfield_readout_determinant.py`, 44 of 46 failing before the code),
then the code. The first full suite: 44 failures, all expected hash pins except two kinds: the
exp-solve pipeline tests on the tiny preset at γ = 1 hit the sweep cap (see "Open for the PI"),
and `test_meanfield`'s sampled-run helper had to pass γ as `run_meanfield` does. Both fixed;
the pins re-pinned in one commit.
Second full suite: 3458 passed, 2 skipped (19 min); ruff: the pre-existing errors only.

### Review round 1 (2026-11-21): found / fixed
The reviewer confirmed the maths, hashes and presets (no shipped preset is in the slow regime).
Found, and fixed (the new tests are in `tests/test_meanfield_readout_determinant.py`, section
"review round 1"; they were written alongside the code this round, not strictly before it):
- MEDIUM: `gamma` had a default of 0.0, so a caller could drop the term by omission. It is now a
  required keyword of `solve`, `_solve_sampled`, `_make_problem` and `LinearProblem`; every caller
  passes it (tests wanting the γ → 0 limit pass 0.0); `notebooks/exemplar_reference.py` passes
  D_out / N and its docstring says so.
- γ, the gain, β and the points were derived twice (run_meanfield and `_config_provenance`).
  Now once, by `solve_settings(cfg, P, D_out)`; a test checks the written record is the expected
  one, with and without n_points.
- Merged main (ddeeba6, the cache-health audit). The order on every cache hit is hash, record,
  audit, completion (`load_meanfield`, `solve`, the sampled hit). `fct.exp._solve_state` also
  checks the record (`record_matches`; a mismatch is "stale"), tested. `write_final` of
  `tests/test_cache_health_audit.py` writes the record, and its resumed-solve test stamps the
  config's record on a solve made of another problem. No hash beyond the v2 bump moved (the
  merge leaves preset_hashes.json and meanfield_hashes.json as they were; their tests pass).
- LOW: the convergence limit restated (above; docstring and design.md without measured timings
  or planning references, pointing at linear-meanfield-convergence).
- LOW: `n_points = None` means all P only for the exact solve; the sampled solve keeps 100
  (`SAMPLED_DEFAULT_POINTS`, `MeanFieldConfig.points(P, phi)`), documented and tested. The
  regeneration script computes and checks both fixtures before writing either, and refuses
  presets without pins (and pins without presets), tested. `_as_real` refuses bool, numpy bool,
  str and bytes for the gain and gamma, tested. Over-long lines wrapped.
- Suite after the merge (OMP_NUM_THREADS=4, one run, 12 min): 3505 passed, 2 skipped, 14 failed,
  all in tests/test_exp_solve.py, whose merged-in status tests wrote final.pt without the record
  (now stale by the record check). Their helpers now write the setting's record; that file then
  passed in full (48). ruff: the pre-existing errors only (fct/exp.py TRY004, the notebook and
  test_large_data_exp I001).

### Confirmation review (2026-11-21): approved pending M1; found / fixed
- M1: `fct.exp._done_without_net` checked only the hash, so a net-less final.pt with a matching
  hash but another record was deleted and re-solved ("solved without the net, but the net is
  trained now") although its status said stale. It now requires the hash, the record
  (`record_matches`) and a history; that case raises StaleCacheError and leaves the file. Test
  first (it failed on the old exp.py): `test_a_netless_solve_with_a_wrong_record_is_refused_...`.
- L1: regression test of the check order, an unhealthy history with a wrong gamma record:
  StaleCacheError (not UnhealthyCacheError) from load_meanfield and run_setting, status stale.
- L2: the run_meanfield spy in tests/test_exemplar.py forwards readout_gain and gamma.
- L4/L5: the history phrasing in the n_points comment removed; with n_points unset the sampled
  solve's error names "the default 100 points"; the listed over-long lines wrapped.
- L3 (note): design.md and the config comment state that n_points unset and an explicit equal
  value hash differently; not canonicalised.
- Touched tests (exp, meanfield, config, cli, exemplar, pins and hash files: 740) pass; ruff: the
  pre-existing errors only.
