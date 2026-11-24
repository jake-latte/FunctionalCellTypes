---
type: data-science
complexity: complex
status: in review
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# W6b: the finite-gamma mean field against the SGLD ensembles on the rings

Program: docs/issues/spatial-linear-meanfield-program.md (W6; the PI: "rings first"). Branch
`spatial-mf-ring-ensembles`, from 6e2672f (FCT main). It builds on W5 (`load_ring_theory`, the
theory-only solve of an ensemble) and W6a (`fct/ring_meanfield.py`).

## Criteria
1. In the ring analysis, the exact finite-gamma mean field is a second prediction beside
   `predicted_spectra`:
   - its spectra D (K x N) come from the cached theory solve, with the per-mode moments rebuilt
     (they are not saved);
   - every statistic the analysis reports (lag1, lagl, band, ratio, the q = 0 share) is set
     beside both predictions, with the same delta-method SE and falsification rule;
   - the `predicted_spectra` path is unchanged.
2. Ground truth first, on synthetic ensembles of a known spectrum D_true:
   - the comparison recovers D_true's statistics;
   - the rule rejects a wrong prediction at the rate its shift implies;
   - a prediction equal to D_true is falsified at no more than the nominal rate.
3. End to end on linear_ring_tiny, locally: train, the solve stage, the view. The resulting
   table is a pipeline check and is labelled as one.
4. Exact commands for the PI's SLURM runs, dry-run.
5. Analysis functions with tests; a script printing the table for a ROOT; a notebook section;
   docs/results/ring_ensembles_vs_theory_2026-11.md.

## What was built
- `fct/linear_ring.py` (additive):
  - `delta_method_se_of(statistics, D, B)`, the delta method for any statistic and spectrum.
    `delta_method_se(law)` now calls it, with bit-identical results (tested).
  - `pipeline_bounds_at(delta_se)` and `pipeline_fails(...)`. `pipeline_bounds(law)` is
    unchanged.
  - `compared_list(K)` and `compared_statistics(law)`: the primary statistics, then the q = 0
    shares.
  - `compare_predictions(law, latent, {name: D}, seed) -> TheoryComparison`. It runs one
    bootstrap over members, shared by every prediction. Each `PredictionCheck` holds the
    predicted values, the delta-method SEs at that prediction's law, `disagree` (the 3-SE rule)
    and `pipeline_fails`.
- `fct/ring_meanfield.py`:
  - `theory_point(theory)`;
  - `cached_theory_spectra(cfg, dataset, theory)` rebuilds the per-mode moments with
    `spatial_solution` at the saved point (C and the last sweep's tilts). It refuses a cache
    whose rebuilt C or plain Phi misses the saved one by more than `REBUILD_RTOL` = 1e-6
    (measured 2e-14 on tiny, 3e-13 on linear_ring), and a solve without a spatial prior.
- `fct/ring_view.py`:
  - `mean_field_spectra(run)`;
  - `compare_with_theory(run)`, against `predicted_spectra` and the mean field;
  - `theory_table`, `theory_section` and `theory_tables`. A setting that is not trained, or not
    solved, is reported instead, the latter with the exact `exp run ... --stage solve` command.
- `scripts/ring_ensembles_vs_theory.py ROOT [--index ...] [--out MD] [--csv CSV]`.
- `notebooks/build_linear_ring.py`: a last section, "Two predictions", with its thresholds
  filled in from the library. The committed notebook is rebuilt from the builder.
- Docs: docs/design.md (the theory-only solve's readers, the ring notebook), README (the ring
  notebook), docs/results/ring_ensembles_vs_theory_2026-11.md and its
  `ring_ensembles_vs_theory_2026-11/linear_ring_tiny_pipeline.{md,csv}`.

## Results
The full tables are in docs/results/ring_ensembles_vs_theory_2026-11.md.

- **Ground truth** (tests/test_ring_ensembles_vs_theory.py: 200 ensembles of B = 256 from
  linear_ring_tiny setting 3, with D_true = `predicted_spectra` and D_true = the mean field in
  turn):
  - the statistics are recovered, with spread / delta-method SE of 0.91-1.06;
  - a true prediction is falsified at most 3 of 200 times per statistic (nominal 0.54), and the
    pipeline rule never fails it;
  - a wrong prediction (shift 0.2-3.3 SE) is rejected at the normal-theory rate on every
    statistic: 0.63 against 0.633 expected at 3.3 SE, and 0.19 against 0.26 at 2.4 SE.
- **linear_ring_tiny pipeline check** (the full preset, no overrides, about 30 s a setting on
  the CPU; settings 0, 2 and 3 trained, then the solve stage, the script and the executed
  notebook):
  - nothing is flagged against either prediction by either rule;
  - |z| is at most 1.84 against `predicted_spectra` and 1.53 against the mean field.
  It is labelled as not a scientific result: at beta 0.25 the preset does not test the data
  term.
- **Resolution of the real runs.** On linear_ring the two predictions differ by at most 0.29 SE
  at B = 32 (0.58 at B = 128). So the 3-SE rule cannot prefer either; that would take about
  3400 members. The shift has the sign of the offset recorded in linear_ring's description.

## Tests and checks run
- tests/test_ring_ensembles_vs_theory.py: 17 passed (before the implementation: ImportError at
  collection).
- Run one file at a time: test_linear_ring 19 passed, test_ring_view 31, test_ring_meanfield
  17, test_linear_ring_estimator 15, test_exp_theory_solve 12, test_notebook_format 11, and
  test_build_linear_ring 15 (with its slow executions; its fixture now solves setting 0's
  theory).
- ruff check and ruff format --check on fct, tests, scripts and notebooks.
- `jobs/fct_exp.sh` with --list, --status and --dry-run --index 0, and `jobs/fct_solve.sh` with
  --dry-run --index 0 and --status, on scratch ROOTs of linear_ring and linear_ring_equivalence:
  valid. Nothing was submitted.
- A theory-only `exp run --stage solve` of linear_ring and linear_ring_equivalence: 5-6 s each
  on the CPU.

## Full suite
Serial, on c636318 (tmp/full.log): `3863 passed, 16 warnings in 1307.72s (0:21:47)`, EXIT 0.

## Awaiting the PI
The SLURM runs: the exact commands are in docs/results/ring_ensembles_vs_theory_2026-11.md,
section "Awaiting the PI's SLURM runs". In short:
- `exp init` of linear_ring-exp and linear_ring_equivalence-exp;
- `bash jobs/fct_exp.sh ROOT --list / --dry-run --index 0 / --submit --index 0`;
- `exp run ROOT --stage solve`;
- `scripts/ring_ensembles_vs_theory.py ROOT`, or the notebook.

## Unresolved
- linear_ring_equivalence needs about 22 GPU hours (its description) against the scripts' 8 h
  walltime. It resumes from its checkpoints (every 10^6 epochs), so it needs about three
  submissions. A longer `-t` would need a change to jobs/fct_exp.sh.
- The brief quoted 9-13 GPU hours per parametrisation. The preset descriptions say about 2
  minutes for linear_ring (whitened) and about 22 hours for linear_ring_equivalence (penalty).
  The note uses the descriptions.
- At the presets' B the real runs cannot separate the two predictions (see Results). Separating
  them needs far larger B, or a geometry where gamma = D_out / N is larger (a smaller N). That
  choice is the PI's.
