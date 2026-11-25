---
type: data-science
complexity: complex
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# W8b: continue the spatial saddle point in β and λ_max, and find where it stops existing

Program: `docs/issues/spatial-linear-meanfield-program.md`. Branch `spatial-mf-continuation`,
from 001e1d1 (FCT main). PI decisions: continue in both β and λ_max (a phase diagram per d,
which is W8c); one hidden layer first (L = 1).

## What was built
- `fct.linear_meanfield.solve_linear(..., start=None)`: an optional warm start from given
  tilts (L, P, P), projected onto the problem's range block. `start=None` is the cold solve
  from the prior, unchanged bit for bit. The cold solve calls `_iterate` exactly as before.
  Tilts of the wrong shape, or tilts the prior cannot carry, are a ValueError.
- `fct/continuation.py` (new, pure):
  - `ParamPath(start, stop, scale="log", step, min_step, max_step, grow, shrink,
    easy_sweeps=50, max_change=0.1, retrace_rtol=1e-5, retrace_above=100, predictor=True)`.
  - `continue_saddle(make_problem, path, settings, *, dampings, start, on_step) -> Path`. Each
    solve starts from the secant prediction of the tilts from the last two accepted points. If
    that fails, it starts again from the last accepted point. The step adapts: it shrinks on a
    failure or a refusal, and grows after an easy step (at most easy_sweeps sweeps and a
    change of at most half the cap). Each attempt is recorded as a `PathStep`:
    - the parameter, whether it converged, and the sweeps;
    - the smallest per-mode margin (`saddle_margins`);
    - tr C and tr Φ per layer;
    - the relative change of the plain kernels against the previous accepted step, and dΦ/dp
      (a finite difference);
    - the Picard amplification error_estimate / residual;
    - the failure or refusal.
  - `locate_boundary(make_problem, path, settings, *, rtol=1e-6, max_bisections, dampings,
    on_step) -> Boundary`: brackets the endpoint between the last accepted and the nearest
    failed step and bisects it to rtol.
  - `classify_endpoint(path, boundary, *, window=1e-2, near=4, min_decades=1) ->
    Classification(kind, evidence)`.
  - `with_parameter(cfg, "beta" | "lambda_max", value)` and `config_problem_maker(cfg,
    dataset, name)`. These rebuild the problem through `config_linear_problem` on a validated
    copy of the config, so the β → (α, c, readout) and λ_max → kernels mappings are the repo's
    own. β is set where `resolve_beta` reads it (meanfield.beta if set, else train.beta), and
    Adam is refused.
- `scripts/spatial_continuation.py PRESET SETTING [--beta-stop] [--lambda-max-stop
  [--lambda-max-beta]] [--rtol] [--max-sweeps] [--out]`. It takes the setting as one phi = id
  network on the CPU. It finds a solvable start by halving β (the cold solve at the back-off
  dampings), continues the saddle point to the stop, and brackets and classifies the endpoint
  if there is one. With `--lambda-max-stop` it does the same in λ_max at a fixed β. It writes
  `<preset>_<setting>_<param>_path.csv` (every solve) and `..._boundary.csv` (the bracket and
  the verdict with its evidence), and logs one line per solve to stderr.

### Two guards that keep the path on one branch (found while testing; not in the plan)
- Without them, natural continuation crossed the L = 2 fold of the ground-truth problem below:
  one β step landed on another branch, and the path carried on there.
- Continuing: a converged step whose plain kernels moved by more than `max_change` (10%) is
  refused, and the step is shrunk.
  - A jump to another branch moves the kernels by a finite amount however small the step, so
    a jump of more than 10% is never accepted. **A jump to a branch less than 10% away is not
    caught by the cap.** Where the last accepted step's amplification is at least
    `retrace_above` (100), so near a fold, a step must also retrace.
  - Near a normalisability boundary Φ diverges, so the cap stalls the path there. Its steps
    shrink with the distance.
- Bracketing: a converged step must retrace. Solved back at the last point from the new one,
  the kernels must return to within `retrace_rtol`.
  - A step that does not return is a failure of kind `jump`. A step whose solve back fails is
    kind `retrace solve failed`, which says nothing about a jump.
  - The path's own failed step is first solved again from the last accepted one. If it
    converges, the bracket moves on. So the bracket's upper end is always a solve made from its
    lower end.
  - `resolved` requires the bracket to reach rtol with an upper end that is an unsolved step
    or a jump, never a failed solve back.
  - The cap is not used while bracketing, since it would stall at a boundary.
  - If the path ended on refused steps alone, `locate_boundary` first steps outward
    (min_step, 2 min_step, ...) until one fails.

### Classification
- d is the distance to the bracket's midpoint. The points used are the accepted points with
  4 bracket widths ≤ d ≤ 1% of the parameter. Their power-law exponents in d are fitted: ν_m
  for the margin, ν_t for Σ tr Φ, ν_s for dΦ/dp and ν_a for the amplification ≈ ‖(I - J)⁻¹‖.
  - **normalisability boundary**: ν_m ≥ 0.5 and ν_t ≤ -0.5. The margin goes to 0 and tr Φ
    diverges; a simple boundary has ν_m = 1, ν_t = -1.
  - **fold**: ν_m < 0.25, a positive margin at the end, ν_s ≤ -0.25, ν_a ≤ -0.25, and an
    amplification of at least 10 at the end. The margin stays bounded away from 0 while dΦ/dp
    and ‖(I - J)⁻¹‖ diverge; a simple fold has ν_s = ν_a = -1/2. A steep but smooth crossover,
    where the solver gives up with I - J regular, is not a fold.
  - **undetermined**: everything else, with the reason. This includes the following cases:
    - the bracket is not resolved;
    - there are fewer than 3 points, or they span less than one decade of d;
    - the solve stopped with a positive margin, but dΦ/dp and ‖(I - J)⁻¹‖ do not both diverge.
- **Deviation from the brief.** The brief also called "stops converging with a positive margin"
  a fold. I do not, because of this case:
  - Before the guards, the fold problem had jumped to another branch. There, warm-started solves
    hit the sweep cap at isolated β although the branch continued: the margin was 0.07, ν_s was 0
    and the neighbours converged in about 10 sweeps.
  - Calling that a fold would have been wrong. It is reported as "undetermined: the solve
    stopped with a positive margin but dPhi/dp does not diverge".

## Where a branch can end (theory; for the PI to check)
- **Proposition (proof sketch; the reviewer's, algebra re-derived here).** Take γ ≥ 0,
  λ_r ≥ 0 and μ_o ≥ 0. Then every per-mode margin at every saddle point, at any L, is bounded
  below. So no branch reaches the normalisability boundary at finite parameters; it can only
  end at a fold, or run off to infinity.
  - Notation: at a saddle, mode q (weight w_q = multiplicity / N) of layer l has margin
    ε = λ_min(M_q), M_q = I + λ_q S T_{l,q} S, unit eigenvector v, and u = S v.
  - M_q⁻¹ ⪰ v vᵀ / ε, so (a_K) gives C_l ⪰ (w_q λ_q² / ε) u uᵀ.
  - With λ_r ≥ 0, ε = vᵀ M_q v ≥ 1 + λ_q² uᵀ Ĉ_l u.
  - **Top layer.**
    - The γ term of (c_K) is PSD.
    - Cauchy–Schwarz in A_o, together with uᵀ A_o u ≤ |u|² / (α + μ_o κ |u|²), κ = w_q λ_q²/ε,
      gives μ_o (uᵀ A_o ỹ_o)² ≤ |ỹ_o|² / (α κ).
    - So uᵀ Ĉ_L u ≥ -(2c/α) ‖Y‖²_F ε / (w_q λ_q²). With 2c/α = β / (P D_out):
      **ε_{L,q} ≥ 1 / (1 + β ‖Y‖²_F / (P D_out w_q))**.
  - **Inner layers.**
    - Let Σ' = s λ_{q'} C_l be the prior of mode q' of layer l + 1. Then
      (I + T'Σ')⁻¹T' = Σ'^{-½} (I - M'_{q'}⁻¹) Σ'^{-½}, and I - M'⁻¹ ⪰ (1 - 1/ε')I.
    - The bound on C_l gives uᵀ Σ'⁻¹ u ≤ ε / (s λ_{q'} w_q λ_q²).
    - Hence **ε_{l,q} ≥ 1 / (1 + Σ_{q'} w_{q'} max(0, 1/ε_{l+1,q'} - 1) / w_q)**, and induction
      from the top layer bounds every layer.
  - With λ_r < 0 the boundary can be reached, but only where the prior itself loses
    normalisability. The boundary ground truth uses that as a test construct.
  - **Checked numerically** on phase_transition setting 6. The top-layer bound is about
    50–70× below the actual margin in the condensed stretch of my path (β ≈ 1.69e3–1.75e3),
    and 10× at β = 1e4 (the reviewer's solve: margin 5.39e-6, bound 5.39e-7).
    - Before the condensation it is far looser, up to 1e5× at β = 1250.
    - The bound is β-dependent and goes to 0 only as β → ∞.
  - The same sketch is in `fct/continuation.py`'s docstring. The classification does not
    assume it; it reads the numbers.
- **No fold at L = 1 in the shared basis: evidence, not proof.**
  - The note's prop:unique covers γ = 0 only.
  - In the shared basis each data mode at L = 1 solves one scalar equation in ĉ on (ĉ*, ∞). Its
    residual is positive at ĉ* (c → ∞, the readout tilt → 0) and negative as ĉ → ∞, so a root
    always exists.
  - It is unique when the data term dominates the readout determinant (then the residual is
    monotone). Otherwise only the scan speaks.
  - `scripts/l1_root_count_scan.py` (committed; rerun on this branch: 12150 combinations, every one with exactly one root) counts roots on a grid:
    - N ∈ {16, 64, 256};
    - D_out ∈ {4, 16, 64, 128}, with D_out ≤ N;
    - target y ∈ {0, 0.1, 0.3, 1, 3, 10};
    - λ_r ∈ {0, 0.3, 3};
    - β ∈ {0.1, 1, 10, 100, 1e4};
    - bulk gap ∈ {0.1, 0.5, 0.9};
    - σ ∈ {0.1, 1, 10, 100, 1000}.
  - Its limits:
    - the shared basis;
    - one data mode, with its target on one output and all μ_o = 1;
    - one spectrum shape: N - 1 random eigenvalues in [0, gap) under one isolated top mode;
    - γ fixed at D_out / N;
    - a finite grid (40000 points in ĉ - ĉ* over 22 decades), so roots closer than its
      spacing are not resolved.
  - So the fold ground truth is at L = 2.
- **Consequence.** The brief's ground truth ("β* where 1 + λ s (λ ĉ + λ_r) s = 0 for the top
  mode") does not exist at L = 1 with λ_r ≥ 0. The normalisability ground truth is instead a
  spectrum-scale path (the λ_max analogue) with λ_r < 0.

## Ground truth (tests/test_continuation.py; all from scalar roots by scipy, not the code)
| case | exact | found (rtol 1e-7) | rel. error | verdict | exponents |
|---|---|---|---|---|---|
| boundary: L = 1, P = 2 shared basis, λ_r = -0.2, γ = 0, spectrum scale κ | κ* = 1/(λ_top s0 x_max abs(λ_r)) = 3.3333333333 (brentq on the prior margin; closed form to 1e-14) | 3.3333334451 | 3.4e-8 | normalisability boundary | ν_m 0.997, ν_t -0.994, ν_s -1.65 over 4.2 decades; margin at the end 1.5e-8 |
| fold: L = 2, P = 1, D_out = 4, γ = 1/4, β | β_f = 8.5403365262 (F = 0 with det ∂F/∂v = 0, central differences; two roots at 0.999 β_f) | 8.5403364544 | 8.4e-9 | fold | ν_m 0.015, ν_t -0.011, ν_s -0.55 over 4.0 decades; margin 0.414; amplification 4.2e4 |

The other tests in that file:
- The κ path's points, up to 1% below κ*, equal the L = 1 scalar root (brentq) to 1e-9.
- β from 0.1 to 1e6 at L = 1 with λ_r = 0.2 and γ = 0.25 reaches its stop. Every step
  converges, the margins stay positive, and the steps equal the scalar root to 1e-8.
- A ring config (linear_ring_tiny) continued in β over [β/4, 4β] agrees with cold solves at
  every step to 1e-9, and tr Φ changes by a bounded amount per unit ln β.
- `with_parameter` and `config_problem_maker`:
  - α halves when β doubles, and equals `config_linear_problem`'s at the config's β.
  - λ_max is the top eigenvalue of every hidden spectrum and of K_out.
  - Adam, an unknown name and λ_max without a spatial section are refused.
- The interface: an unsolvable start is refused, and so are bad paths. A path that reached its
  stop has no bracket. A path can run downwards. The step record flattens to a row.

tests/test_linear_warm_start.py:
- An explicit zero start is the cold solve bit for bit (`torch.equal` on the point, every
  sweep's residual equal), under both accelerations.
- A start at the saddle point converges in one sweep.
- The six-decade problem that defeats η = 1 from the prior converges at η = 1 from a nearby
  problem's solution, in fewer sweeps.
- Bad shapes and non-normalisable starts are refused.

tests/test_spatial_continuation_script.py:
- The ring reaches its stop, and the CSV files have no bracket.
- The start search halves β on the shrunk L = 2 phase config.
- `main` writes both files.
- On the shrunk L = 2 phase config the script finds a fold at β = 431.676 with margin 0.32.
  The W4 reviewer had found the turning point independently at ≈ 431.6 with margin 0.34-0.45.

## Demonstration: phase_transition setting 6 (d = 2, λ_max = 0.5, L = 1, P = 128, N = 512)
Command, run at 79aa7ad: `python scripts/spatial_continuation.py phase_transition 6
--lambda-max-stop 0.99 --lambda-max-beta 10000`. The defaults were --max-sweeps 2000,
--rtol 1e-6 and dampings 1, 1/2, 1/4. At 79aa7ad a step tried the predicted start only; the
fallback to the last point came in cc9e10a. It took 310 s for β and 70 s for λ_max on 8
threads. The CSVs are in tmp/spatial_continuation/ (not committed).

**β, from 1250 to the preset's 1e4 and beyond.**
- The start search halved the preset β: 1e4, 5000 and 2500 failed from the prior, and 1250
  converged.
- The path was followed to β = 1751.2990, where the bracket closed to a relative width of
  9.8e-7.
- Verdict: **undetermined**. The solve stopped with a positive margin (1.54e-4), and dΦ/dβ does
  not diverge:
  - over 3.1 decades of distance the exponents are ν_m = 0.01, ν_t = -0.01 and ν_s = 0.00;
  - dΦ/dβ stays at 0.0374;
  - the amplification is ≈ 1.
- Along the way (accepted points):

| β | min margin | tr Φ | tr C | sweeps |
|---|---|---|---|---|
| 1250 | 0.371 | 0.0200 | 0.00386 | 3 |
| 1416 | 0.192 | 0.0232 | 0.00535 | 3 |
| 1498 | 0.096 | 0.0291 | 0.00822 | 3 |
| 1548 | 0.0352 | 0.0483 | 0.0178 | 3 |
| 1600 | 1.06e-3 | 1.02 | 0.506 | 7 |
| 1649 | 3.57e-4 | 2.99 | 1.49 | 42 |
| 1700 | 2.15e-4 | 4.96 | 2.48 | 11 |
| 1751 | 1.55e-4 | 6.88 | 3.44 | 11 |

- **This is where the W4 reviewer saw "margin → 0, tr Φ without bound, β ≈ 1.6–1.7e3".** It is
  not a normalisability boundary, and not a fold.
  - Between β ≈ 1550 and 1600 the top spatial mode condenses: tr Φ grows by a factor of 20
    in 3% of β.
    - The crossover is smooth at N = 512. In the reviewer's independent solve, the top mode's
      share of tr Φ goes from 0.33 at β = 1471 to 0.98 at 1595; its middle, 0.5 → 0.95, takes
      about 3.5% of β.
    - Whether it sharpens with N is untested.
  - After that, tr Φ keeps growing, at about 0.037 per unit β around 1.7e3, and the margin
    falls roughly like 1/tr Φ.
    - margin × tr Φ is 1.06e-3 near β ≈ 1.6e3, close to the top mode's weight 1/512 times
      λ_max 0.5. That is the condensate of one mode, w λ²σ / m.
    - It drifts to 1.27e-3 at β = 1e4.
  - The growth is sublinear. The reviewer's independent solve (scipy hybr on the 2 × 2 range
    block) found tr Φ = 235 and margin 5.39e-6 at β = 1e4, continuous and normalisable all the
    way from β = 1000.
  - Both are smooth in β and finite at every finite β, as the theory above says they must be
    at λ_r = 0.
- **The stall is the iteration's.** Run from just below the stall (tmp/past_stall.py), the
  warm-started solve converges:
  - at β = 1752 in 19 sweeps;
  - at β = 1760 and 1800 in about 1.0e4 to 1.1e4 sweeps, with Anderson and max_sweeps 20000.
  - Margins there: 1.54e-4, 1.47e-4 and 1.22e-4. tr Φ: 6.92, 7.22 and 8.69, on the same
    straight line.
  - So the 2000-sweep cap of the run, not the branch, ended the path. Damped Picard at η = 0.1
    fails there at once (residual rose).
- With the fallback to the last point's tilts (cc9e10a), a rerun of the β path
  (`--beta-stop 20000`, log in tmp/demo6c.err) passed 1751.
  - I stopped it by hand after 22 minutes at β = 1830.0 (margin 1.09e-4, tr Φ 9.78). It was
    still on the same straight line.
  - By then it had 159 accepted steps and 100 failed solves. The steps were about 1 in β,
    with 10–90 sweeps each.
  - At that rate β = 1e4 is out of reach; this is the corrector problem under Open.

**λ_max at the preset's β = 1e4, from 0.125 towards 0.99.**
- The start search: 0.5 and 0.25 failed from the prior, and 0.125 converged.
- The same condensation happens between λ_max ≈ 0.195 (margin 0.066, tr Φ 0.0052) and 0.200
  (margin 1.7e-4, tr Φ 1.0).
- The path stalls at λ_max = 0.20273 (bracket width 6.9e-7).
- Verdict: **undetermined**. The margin is 6.3e-5, and ν_m = 0.24, ν_t = -0.25 and ν_s = 0.00
  over 1.0 decade. dΦ/dλ_max is constant at 640.
- So at the preset's β every setting with λ_max ≥ 0.5 lies deep in the condensed phase, far
  beyond where this iteration can follow the branch with a 2000-sweep cap.

## What ran
- tests/test_linear_warm_start.py, test_continuation.py, test_spatial_continuation_script.py,
  test_linear_meanfield.py, test_linear_spatial.py and test_meanfield_spatial.py, run
  together: 158 passed, 2 failed.
  - The two failures were tests that replace `_iterate` with a three-argument stand-in, which
    the warm-start call broke.
  - Fixed in 8c2fef1: the cold solve calls `_iterate(reduced, settings, report)`.
  - test_linear_meanfield and test_linear_warm_start were then rerun: 62 passed.
- ruff check and ruff format --check on the new and changed files: clean.
- An earlier full-suite run had 51 errors and 12 failures, all FileNotFoundError under
  tmp/pytest. My own concurrent pytest run had reset the shared basetemp. That run is
  discarded.
- Full suite, serial, alone, on 79aa7ad (tmp/full.log): `3894 passed, 16 warnings in
  2593.52s (0:43:13)`.
- Only fct/continuation.py changed after that (cc9e10a, the fallback start), and the doc.
  Then test_continuation, test_spatial_continuation_script and test_linear_warm_start:
  25 passed.

## Open
- **For the PI: the failures on the phase_transition presets are the iteration's, as far as
  this evidence goes.** (HIGH; it changes what W8c should map.)
  - On setting 6 the saddle point exists, is normalisable, and continues smoothly through the
    reviewer's β ≈ 1.6–1.7e3 and at least to β = 1800.
  - The top spatial mode condenses near β ≈ 1.55–1.6e3, or near λ_max ≈ 0.2 at β = 1e4. After
    that, tr Φ grows (sublinearly) and the margin falls roughly like 1/tr Φ.
  - The reviewer's independent solve confirms that the branch exists up to the preset's
    β = 1e4.
  - No normalisability boundary or fold was found. The theory says none can exist at λ_r = 0
    at finite β.
  - What ends every path here is the solver: in the condensed phase a warm-started step needs
    about 1e4 sweeps or fails.
  - So "where the saddle stops existing" is, for these settings, "where Picard + Anderson
    stops following it". The phase diagram in W8c should record the condensation point (the
    margin and tr Φ jump), which continuation finds cheaply, rather than an endpoint.
  - Reaching the preset's β = 1e4 (tr Φ = 235 and margin 5.39e-6 there, by the reviewer's
    solve) with this module needs a better corrector in the condensed phase, e.g. Newton–Krylov on the tilts or a
    parametrisation by the condensate. That is W4a's or a new item's business. The
    fallback rerun above shows how far the present iteration gets.
- **Check the proposition** ("Where a branch can end"). It is a proof sketch, checked
  numerically. The note's spatial section could carry it if the PI agrees.
- **The classification deviates from the brief** on "stops converging with a positive margin"
  (see Classification): that case is "undetermined" unless dΦ/dp and ‖(I - J)⁻¹‖ both
  diverge.
- **No fold at L = 1 in the shared basis** is a scan result (scripts/l1_root_count_scan.py,
  with the limits listed above), not a proof. The fold ground truth is at L = 2.
- **Anderson depth.** At β = 1760 and 1800 on setting 6, depth 20 took exactly as many sweeps
  as depth 5 (10424 and 11222). That suggests almost every extrapolation there is refused and
  the damped sweep does the work. Worth a look in W4a.
- **Cost.**
  - The bracketing's retrace doubles each bisection solve.
  - Each failed step costs up to max_sweeps per damping tried. The script tries three
    dampings, with a 2000-sweep cap by default.
  - `config_problem_maker` rebuilds the populations (`build_spaces`) at every step: cheap
    beside a solve at N = 512.
- **Not done** (W8c): the phase diagram over d and λ_max; L = 2 on the presets.

## Review round 1 (reviewed 36bd168: science holds; fix first, small fixes)
The reviewer solved setting 6 independently (scipy hybr on the 2 × 2 range block,
tmp/review-w8b/). The branch is continuous and normalisable from β = 1000 to 1e4; at β = 1e4 the
margin is 5.39e-6 and tr Φ = 235. The reviewer also turned the argument into the proposition
above. Main (04d769b: W8a no_saddle, W9 gibbs) was merged first (79c08d7), without conflicts.
1. **MED-HIGH, `locate_boundary` and the fold verdict.**
   - The path's failed step is now solved again from the last accepted step before
     bracketing. If it converges, the bracket moves on (outward search).
   - `resolved` needs an upper end that is an unsolved step or a jump.
   - "fold" now also needs the amplification ‖(I - J)⁻¹‖ to diverge (ν_a ≤ -0.25) and to reach
     at least 10 at the end. In the demo it stayed ≈ 1 at the stall.
   - Tests:
     - a failed step on a branch that goes on does not resolve: "no failed step ... do not
       mark an endpoint";
     - a synthetic steep approach with dΦ/dp ~ d^(-1/2) is "undetermined" with a bounded
       amplification and "fold" with a diverging one;
     - the fold and boundary ground truths are unchanged.
2. **MED, a failed solve back.** It is now failure kind `retrace solve failed`, not `jump`
   (`retrace_distance` returns None). Tested.
3. **MED, docs.**
   - The proposition, written as a proof sketch with my own check of the algebra and of the
     bound on setting 6: 50–70× below the margin around β ≈ 1.7e3, and 10× at 1e4.
   - The L = 1 no-fold claim stays evidence, with its limits listed, and the scan is committed
     (scripts/l1_root_count_scan.py; rerun: 12150 combinations, one root each).
   - The extrapolation is corrected: tr Φ = 235 and margin 5.39e-6 at 1e4, sublinear growth,
     and margin × tr Φ from 1.06e-3 to 1.27e-3.
   - Added: the crossover is smooth at N = 512, and the N-dependence is untested.
4. **LOW, the 10% cap.** Its limit is stated: a jump to a branch less than 10% away is not
   caught. While continuing, a step must also retrace when the last accepted amplification is
   at least `retrace_above` (100).
5. **LOW, the cold-solve branch.** `solve_linear` always calls `_iterate(..., start=...)`. The
   two test stand-ins in tests/test_linear_meanfield.py accept start. test_linear_warm_start
   (bit for bit) and test_meanfield_pins pass.
6. **LOW, the boundary test's docstring.** It says that λ_r < 0 is a test construct for the
   classifier's arithmetic on the prior's own boundary.
7. **Nits.**
   - `is None` defaults for --beta-stop and --lambda-max-beta.
   - The lines over 100 characters in continuation.py are wrapped.
   - The `_iterate` docstring is reflowed.

The demonstration was not rerun after these changes. Its verdicts were "undetermined", and the
stricter fold rule cannot turn them into a fold. The bracket's location could move, since the
upper end is now solved again from the lower end; the stall is the iteration's either way.

Ran:
- test_continuation: 20 passed.
- test_spatial_continuation_script, test_linear_warm_start, test_linear_anderson,
  test_meanfield_readout_gain, test_meanfield_pins and test_linear_meanfield, together:
  150 passed.
- ruff check and format: clean.
- Full suite, serial, alone, on 28296ef (tmp/full2.log): `3967 passed, 16 warnings in
  985.08s (0:16:25)`.

## Merge (PM, 2026-11-25)
Confirmation review of round 1 (9aa4f75), verdict merge:
- every round-1 fix is correct; the cold solve is bit for bit and NO_SADDLE_REACH_VERSION needs no bump;
- the margin proposition was re-derived and checked on 113 random solved problems;
- the L = 1 root-count scan reproduces: 12150 combinations, 0 without exactly one root;
- 245 targeted tests passed; full suite 3967 passed on 28296ef (docs-only after that).
The open LOW items go to W8c as its first commit:
1. under accel "none" the fold amplification measures the iteration rate (refuse or tag the verdict);
2. the stale module docstring about jumps and folds;
3. picard_amplification is no longer diagnostic only;
4. validate retrace_above, plus tests for the retrace branch and RETRACE_FAILED → unresolved;
5. the issue text on the cold solve contradicts itself;
plus the nits.
