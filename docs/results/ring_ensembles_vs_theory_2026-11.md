# The ring ensembles against `predicted_spectra` and the finite-gamma mean field (2026-11)

This note sets the SGLD ensembles of the linear-ring presets beside two predictions of each
setting:
- `predicted_spectra`, the N -> infinity ring theory;
- the finite-gamma mean field: the exact spatial saddle point of the finite-P, finite-N action,
  with the readout's (n/2) log det term (gamma = D_out / N) that `predicted_spectra` leaves out.
  It is solved once per setting by the experiment's solve stage and read as tuning-map spectra
  (docs/results/ring_meanfield_vs_predicted_2026-11.md compares the two predictions with each
  other).

No real ensemble exists yet. This note has three parts:
- the ground-truth checks of the comparison;
- a pipeline check on `linear_ring_tiny`, which is **not a scientific result**;
- the commands for the PI's SLURM runs.

Reproduce the comparison of any trained ROOT with

    uv run python scripts/ring_ensembles_vs_theory.py ROOT [--out MD] [--csv CSV]

The notebook `notebooks/linear_ring.ipynb` shows the same tables in its last section.

## The comparison

For each trained setting, every member contributes its final-state spectrum (one sample per
member, as in the rest of the ring analysis). The statistics are those of the member-averaged
spectrum over the kept frequencies:
- R(1)/R(0) and R(ell)/R(0) per mode;
- the band share per mode;
- the mode-1/2 band power ratio;
- the q = 0 share per mode. This is a secondary statistic: it is reported, not used as a
  falsifier.

Each statistic has a bootstrap SE over members. It is set beside each prediction's value with
two verdicts (`fct.linear_ring.compare_predictions`):
- **3 SE**, the experiments' rule (`disagrees`): |observed - predicted| > 3 bootstrap SEs. A
  failure is a candidate falsification until it persists after `exp extend` to 4B members.
- **pipeline**, the pipeline test's rule (`pipeline_fails`): |observed - predicted| beyond
  3 x 1.35 delta-method SEs, or a bootstrap SE above 1.35 of them. The delta-method SEs are
  taken at that prediction's own law (`delta_method_se_of`), so each prediction implies its own
  SEs.

The `predicted_spectra` path of the analysis is unchanged. Its delta-method SEs are bit-for-bit
the same (tested).

The mean field is read from the cache, not re-solved. The solve saves C, the plain Phi and the
last sweep's tilts, but not the per-mode moments. `fct.ring_meanfield.cached_theory_spectra`
rebuilds the moments with `spatial_solution` at the saved point and checks that they give back
the saved C and Phi:
- the rebuild error is 2e-14 on linear_ring_tiny and 3e-13 on linear_ring and
  linear_ring_equivalence;
- the spectra match a fresh solve to 4e-13;
- a cache that misses its own kernels by more than 1e-6 is refused. A 1% change of C is caught
  (tested).

## Ground truth: synthetic ensembles of known spectrum

The tests are in tests/test_ring_ensembles_vs_theory.py. The setting is `linear_ring_tiny`,
setting 3 (whitened), with B = 256 members.

Each member's tuning maps are a real stationary Gaussian field of a known spectrum D_true. This
is the law the delta-method SEs assume. The maps go through the same `mode_spectra` call as the
monitor. There are 200 replicate ensembles for each of two truths:
- D_true = `predicted_spectra`;
- D_true = the mean field at the preset's gamma = 0.25.

Each ensemble is compared with three spectra: the two predictions and a wrong one. The wrong
spectrum is the mean field's correction amplified fivefold, which puts it 0.2-3.3 SE from either
truth.

| check | result |
|---|---|
| member-mean statistics average to the truth's | yes, within 4 SE / sqrt(200), both truths |
| their spread across ensembles / delta-method SE at the truth | 0.91-1.06 (9 statistics x 2 truths) |
| the bootstrap SE the 3-SE rule uses: its mean / delta-method SE | 0.98-1.00; / spread across ensembles 0.94-1.10 (tests: within 5% and 12%) |
| a prediction equal to the truth, falsified by the 3-SE rule | at most 3 of 200 per statistic (nominal 0.27%, 0.54 of 200); bound in the test: 4 (exceeded with probability 2.4e-4 at the nominal rate, 4.9e-3 at twice it) |
| a prediction equal to the truth, failed by the pipeline rule | never (0 of 1800 per truth) |
| the wrong prediction, rejected at the rate its normal shift implies | every statistic within 3 binomial SEs + 0.02 (table below); the rate is ordered by the shift |

Rejection rates of the wrong prediction (truth = `predicted_spectra`). The shift is in units of
the delta-method SE at the truth. The expected rate is Phi(-3 - |shift|) + Phi(-3 + |shift|).

| statistic | mode | shift | expected | measured (3 SE) | measured (pipeline) |
|---|---|---|---|---|---|
| R(1)/R(0) | 1 | -3.34 | 0.633 | 0.630 | 0.175 |
| R(1)/R(0) | 2 | -0.42 | 0.005 | 0.000 | 0.000 |
| R(2)/R(0) | 1 | -3.22 | 0.586 | 0.570 | 0.155 |
| R(2)/R(0) | 2 | -0.40 | 0.005 | 0.000 | 0.000 |
| band share | 1 | -2.86 | 0.446 | 0.400 | 0.030 |
| band share | 2 | -0.36 | 0.005 | 0.000 | 0.000 |
| band power ratio | 1/2 | -2.36 | 0.261 | 0.190 | 0.185 |
| q = 0 share | 1 | -1.93 | 0.142 | 0.125 | 0.035 |
| q = 0 share | 2 | -0.25 | 0.004 | 0.005 | 0.000 |

With the mean field as the truth, the shifts are 0.2-2.7 SE. The 3-SE rule's measured rates
were 0.46, 0.425, 0.29, 0.11 and 0.10 against expected 0.40, 0.36, 0.25, 0.15 and 0.08 on the
five statistics shifted most. The pipeline rule is the weaker test by design: its tolerance is
4.05 SE, so that it needs no follow-up run.

The rates are within the tolerance but not a match to the noise: with `predicted_spectra` as the
truth the measured 3-SE rate lies below the normal prediction on every strongly shifted
statistic (by up to 0.07, on the ratio), and with the mean field as the truth mostly above it
(by up to 0.065). The likely causes are the skew of the ratio-of-means statistics, which the
normal approximation ignores, and the bootstrap SE's few-percent excess over the spread with
`predicted_spectra` as the truth (1.04-1.10). The tolerance would catch an SE wrong by about 10%,
not a few-percent miscalibration.

## Pipeline check on `linear_ring_tiny` (NOT a scientific result)

**What this is.** This is a check that the pipeline runs end to end on real SGLD ensembles:
- `exp init`;
- `exp run` (train);
- `exp run --stage solve` (theory alone, B = 256);
- the view (script and notebook, both executed without error).

**What it is not.** It is not a test of either theory. `linear_ring_tiny` is the pipeline
preset at beta = 0.25, where the prediction is within 0.15 SE of the prior alone (its
description). Its two predictions differ by at most 0.58 SE at B = 256 (table below).

**How it was run.** The full preset, with no `--set` overrides: B = 256, 10^4 epochs, CPU. Each
setting took about 30 s on 4 threads. Settings 0, 2 and 3 were trained. Setting 1 was not run:
the penalty's step check refuses it at run start, by design. Outputs:
`ring_ensembles_vs_theory_2026-11/linear_ring_tiny_pipeline.{md,csv}`. The diagonal of the
preset (settings 0 and 3) is shown here.

On linear_ring_tiny the two parametrisations have the same predictions to the digits shown
(docs/results/ring_meanfield_vs_predicted_2026-11.md).

**Setting 0** (penalty, lr = 3.75e-05), 256 members:

| statistic | mode | observed | bootstrap SE | predicted_spectra | z | 3 SE | pipeline | mean field | z | 3 SE | pipeline |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R(1)/R(0) | 1 | 0.882206 | 0.004379 | 0.883219 | -0.23 | no | no | 0.880788 | +0.32 | no | no |
| R(1)/R(0) | 2 | 0.884945 | 0.003761 | 0.882874 | +0.55 | no | no | 0.88253 | +0.64 | no | no |
| R(2)/R(0) | 1 | 0.605818 | 0.01423 | 0.608011 | -0.15 | no | no | 0.600383 | +0.38 | no | no |
| R(2)/R(0) | 2 | 0.611722 | 0.01228 | 0.606927 | +0.39 | no | no | 0.605845 | +0.48 | no | no |
| band share | 1 | 0.764897 | 0.01233 | 0.774814 | -0.80 | no | no | 0.768457 | -0.29 | no | no |
| band share | 2 | 0.784473 | 0.01201 | 0.773915 | +0.88 | no | no | 0.773016 | +0.95 | no | no |
| band power ratio | 1/2 | 7.0031 | 0.4987 | 7.37434 | -0.74 | no | no | 7.12595 | -0.25 | no | no |
| q = 0 share | 1 | 0.331904 | 0.02223 | 0.314479 | +0.78 | no | no | 0.307279 | +1.11 | no | no |
| q = 0 share | 2 | 0.295651 | 0.02066 | 0.31344 | -0.86 | no | no | 0.312408 | -0.81 | no | no |

**Setting 3** (whitened, lr = 3.125e-04), 256 members:

| statistic | mode | observed | bootstrap SE | predicted_spectra | z | 3 SE | pipeline | mean field | z | 3 SE | pipeline |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R(1)/R(0) | 1 | 0.876438 | 0.003989 | 0.883219 | -1.70 | no | no | 0.880788 | -1.09 | no | no |
| R(1)/R(0) | 2 | 0.88349 | 0.003883 | 0.882874 | +0.16 | no | no | 0.88253 | +0.25 | no | no |
| R(2)/R(0) | 1 | 0.585934 | 0.01291 | 0.608011 | -1.71 | no | no | 0.600383 | -1.12 | no | no |
| R(2)/R(0) | 2 | 0.606619 | 0.01271 | 0.606927 | -0.02 | no | no | 0.605845 | +0.06 | no | no |
| band share | 1 | 0.753281 | 0.01296 | 0.774814 | -1.66 | no | no | 0.768457 | -1.17 | no | no |
| band share | 2 | 0.772234 | 0.01265 | 0.773915 | -0.13 | no | no | 0.773016 | -0.06 | no | no |
| band power ratio | 1/2 | 6.66285 | 0.4767 | 7.37434 | -1.49 | no | no | 7.12595 | -0.97 | no | no |
| q = 0 share | 1 | 0.294577 | 0.01945 | 0.314479 | -1.02 | no | no | 0.307279 | -0.65 | no | no |
| q = 0 share | 2 | 0.304997 | 0.01898 | 0.31344 | -0.44 | no | no | 0.312408 | -0.39 | no | no |

**Result.** Nothing is flagged by either rule, against either prediction. Setting 2 (whitened at
the small lr, in the CSV) is not flagged either. One draw of 256 members cannot tell the two
predictions apart here (next section), so the smaller |z| against the mean field on mode 1 means
nothing.

## What the real runs can resolve

Before reading the real runs, it helps to know how far apart the two predictions are. The
table gives the largest |mean field - predicted_spectra| over the compared statistics, in
delta-method SEs at `predicted_spectra`, at the preset's B and at the fourfold follow-up:

| preset | B | largest shift (statistic) | at 4B |
|---|---|---|---|
| linear_ring_tiny (all settings) | 256 | 0.58 (R(1)/R(0), mode 1) | 1.16 |
| linear_ring | 32 | 0.29 (R(1)/R(0), mode 1) | 0.58 |
| linear_ring_equivalence | 32 | 0.29 (R(1)/R(0), mode 1) | 0.58 |

On linear_ring, every shift is negative. The shifts are 0.17-0.29 SE at B = 32 on R(1)/R(0)
and R(2)/R(0) of the three modes, and at most 0.22 on the band shares, 0.06 on the ratio and
0.03 on the q = 0 shares.

What follows from this:
- At B = 32 and its follow-up B = 128, the 3-SE rule cannot prefer one prediction over the
  other. Both will pass or fail together.
- A 3-SE shift gives the 3-SE rule only about 50% power. Putting the two predictions 3 SE apart
  on R(1)/R(0) of mode 1 takes about 32 x (3 / 0.289)^2, about 3400 members; separating them
  reliably (about 84% power, a 5-SE shift) takes about 32 x (5 / 0.289)^2, about 9600.
- The real runs test the two predictions jointly. The mean-field column says how much of a
  deviation the readout term accounts for.

At B_max = 128 the mean field moves the R(Delta)/R(0) statistics by -0.57 to -0.58 SE on mode 1
and by -0.35 to -0.43 SE on modes 2 and 3. Which run can show that:
- **Mode 1 on linear_ring (whitened) cannot.** Its description records a bias of the whitened
  lr on mode 1's R(1)/R(0) and R(2)/R(0) of -1.2 to -1.3 SE at B_max (lr 0.96 against 0.2):
  twice the mean-field shift, in the same direction. A mode-1 deviation there cannot be
  attributed to the readout term.
- **Modes 2 and 3 are less confounded.** The same lr bias is at most 0.25 SE there. The
  description also records an earlier run with an offset of -0.5 to -1.0 SE on modes 2 and 3,
  present at lr 0.2 too and attributed to the theory's finite-N error. The mean field's -0.35 to
  -0.43 SE points the same way; that it accounts for part of the offset is a hypothesis for the
  real run.
- **linear_ring_equivalence (penalty) is the cleaner comparison.** Its lr is 0.9 of the
  penalty's check, which inflates only the floored modes the statistics leave out; no lr bias
  on the kept statistics is recorded for it (none was measured, unlike the whitened path's).

## Awaiting the PI's SLURM runs

The training and solve stages are on FCT main already. The view (this branch) is needed only for
the last step.

**ROOT names.** These names follow the project's convention of ROOTs at the top of the checkout
(`linear_finite-exp`, ...); choose others if you prefer. linear_ring and linear_ring_equivalence
have the same exp hash, so they need separate ROOTs. Each has one setting (`--index 0`). The
`--index 0` / `--index 3` diagonal is `linear_ring_tiny`'s, which runs on the CPU in about 30 s a
setting, so it needs no SLURM (block 4).

**Costs**, from the preset descriptions:
- linear_ring takes about 10 ms per epoch on an RTX 4500 Ada, so about 2 minutes of GPU time
  for 10^4 epochs.
- linear_ring_equivalence takes about 22 GPU hours for 10^7 epochs. That is longer than the
  scripts' 8 h walltime (`#SBATCH -t 0-08:00`). There is no handler that saves at the end of the
  walltime, so a timed-out job keeps only its last checkpoint, written every 10^6 epochs (about
  2.2 h). An 8 h job therefore keeps 3 x 10^6 epochs, and 10^7 epochs need at least 4 jobs
  (3 + 3 + 3 + 1), about 30 GPU hours of allocation, more on a slower GPU: plan on 4-5
  submissions of the same line, or request a longer `-t`. `--status` shows the setting as
  `partial` until it is done.

**Dry runs.** The `--list`, `--status` and `--dry-run` lines below were run on ROOTs made the
same way in a scratch directory. They printed one setting each (`0
linear_teacher/s0000_beta10`) and the sbatch commands `--array=0 ... jobs/fct_exp.sh ROOT` and
`--array=0 ... jobs/fct_solve.sh ROOT`. Nothing was submitted.

From the FCT checkout:

```bash
cd /ceph/scratch/jlaherty/Projects/FunctionalCellTypes

# 1. The two experiments (separate ROOTs: same exp hash)
uv run python -m fct exp init linear_ring-exp --preset linear_ring
uv run python -m fct exp init linear_ring_equivalence-exp --preset linear_ring_equivalence

# 2. Train: check, dry-run, submit (one setting each, index 0)
bash jobs/fct_exp.sh linear_ring-exp --list
bash jobs/fct_exp.sh linear_ring-exp --dry-run --index 0
bash jobs/fct_exp.sh linear_ring-exp --submit --index 0

bash jobs/fct_exp.sh linear_ring_equivalence-exp --list
bash jobs/fct_exp.sh linear_ring_equivalence-exp --dry-run --index 0
bash jobs/fct_exp.sh linear_ring_equivalence-exp --submit --index 0
#    ~22 GPU h against an 8 h walltime: 4-5 submissions; after each job ends, check and
#    resubmit until "done"
bash jobs/fct_exp.sh linear_ring_equivalence-exp --status

# 3. The theory, once per setting, without the members (seconds on a CPU: run it locally,
#    before or after training; or on SLURM with jobs/fct_solve.sh)
uv run python -m fct exp run linear_ring-exp --stage solve
uv run python -m fct exp run linear_ring_equivalence-exp --stage solve
#    SLURM alternative:
bash jobs/fct_solve.sh linear_ring-exp --dry-run --index 0
bash jobs/fct_solve.sh linear_ring-exp --submit --index 0
bash jobs/fct_solve.sh linear_ring_equivalence-exp --submit --index 0
bash jobs/fct_solve.sh linear_ring-exp --status

# 4. Optional, the pipeline preset's diagonal (CPU, ~30 s a setting; the --submit lines also work)
uv run python -m fct exp init linear_ring_tiny-exp --preset linear_ring_tiny
uv run python -m fct exp run linear_ring_tiny-exp --index 0
uv run python -m fct exp run linear_ring_tiny-exp --index 3
uv run python -m fct exp run linear_ring_tiny-exp --stage solve
#    or: bash jobs/fct_exp.sh linear_ring_tiny-exp --submit --index 0   (and --index 3)

# 5. The comparison (needs this branch): tables of observed vs predicted_spectra vs mean field
uv run python scripts/ring_ensembles_vs_theory.py linear_ring-exp \
    --out tmp/linear_ring_vs_theory.md --csv tmp/linear_ring_vs_theory.csv
uv run python scripts/ring_ensembles_vs_theory.py linear_ring_equivalence-exp \
    --out tmp/linear_ring_equivalence_vs_theory.md --csv tmp/linear_ring_equivalence_vs_theory.csv
#    the notebook, both parametrisations side by side (last section: both predictions)
uv run python notebooks/build_linear_ring.py "$PWD/linear_ring-exp" \
    --set 'SETTING={"train.beta": 10.0}' \
    --set "TWIN_ROOT=\"$PWD/linear_ring_equivalence-exp\"" \
    --set 'TWIN_SETTING={"train.beta": 10.0}'

# 6. The follow-up of a candidate falsification: four times B (32 -> 128), then steps 2 and 5
uv run python -m fct exp extend linear_ring-exp --by 96
bash jobs/fct_exp.sh linear_ring-exp --submit --index 0
```

Steps 3 and 5 also run as soon as the experiments exist, before any training. The view then
lists each setting as **Not trained**. A setting that is trained but not solved is listed with
the `exp run ... --stage solve` line that solves it.
