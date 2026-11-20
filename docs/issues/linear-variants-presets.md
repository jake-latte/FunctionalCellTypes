---
type: infrastructure
complexity: simple
status: in review
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Presets for the linear-teacher variants, finite and extensive

Item 4 of `linear-variants-program`, to the PI's decisions of 2026-11-20 and the recommendation of
`docs/results/large_data_2026-11.md`.

## What is built

Presets `linear_variants_finite` and `linear_variants_extensive`, with tiny twins
`linear_variants_finite_tiny` and `linear_variants_extensive_tiny` (CPU, seconds), and SLURM
wrappers `jobs/linear_variants_finite.sh` and `jobs/linear_variants_extensive.sh`.

- Tasks, on the first axis: (i) orthonormal teacher, `orthonormal_scale = "variance_matched"`,
  latents on [-1, 1], centred; (ii) Gaussian teacher, same latents, centred; (iii) as (i) with
  half-widths 1, 0.7, 0.4.
- L = 1, phi = id, linear_teacher, K = 3, no spatial prior; readout `sqrt_D_over_N`, float32,
  B = 8, weight_lambda 1, no rate penalty, beta 15.
- Finite: P = 256, D_in = D_out = 16, N in {128, 256, 512, 1024}: 3 x 4 = 12 settings.
  Extensive: the `large_data` block (nu = alpha = 2), N in {64, ..., 1024}: 3 x 5 = 15 settings.
- Step fixed at h = N lr = 0.0128 at every N (lr = 0.0128 / N). The prior relaxation time is
  1/r = beta / h = 1171.875 epochs. Burn-in 17600 epochs (15.02 relaxation times), 101 samples one
  relaxation time apart (`sample_int` 1172), `n_epochs` 134800: a window of 100 relaxation
  times, 115 in all. This is `large_data` at N = 1024 (spacing about 1 and window about 100
  relaxation times, 101 samples), carried to the new beta and step.
- The data seed is the experiment's fixed `seeds.data`, shared by every setting: the data are
  shared across seeds; network initialisation and the Langevin noise differ.
- `monitor_kind` is `mir`: the spectrum monitor refuses centred latents (its frame needs the mean
  direction), so `large_data`'s monitor cannot be kept.

## Departure from the brief's wording: linked axes

The task axis and the N / lr pair cannot be written as axes today: an experiment's axes are a
Cartesian product of single Config fields. The three tasks set five fields together (teacher,
orthonormal_scale, center, latent_min, latent_max), and a product would include Gaussian maps with
a variance-matched scale, which is refused. N and lr must move together for a fixed step. So an
axis key may now name several fields joined by `+`, each of its values being a list with one entry
per field (`"net.N+train.lr": [[128, 1e-4], ...]`). No new Config or ExpConfig field: the existing
`axes` mapping takes the new key syntax. Existing experiments contain no `+`, so every existing
hash is unchanged (the pins prove it). A field may be on one axis only; experiment-owned fields and
`data.task` cannot be linked; the large-data and B-axis rules read the linked fields too
(`fct.exp.axis_fields`, `axis_values`; tests/test_linked_axes.py).

Setting directories read their values: `s0014_ortho+vm+center+latent_min-1_-0.7_-0.4+latent_max1_0.7_0.4_N1024+lr1.25e-05`
(each linked entry short, only nested or long ones hashed; single-field labels are unchanged).
`exp init --set` of a field any axis varies (plain or linked) is refused, since the axis would
win silently. Other readers (`fct.report.setting_label`, `fct.ring_view`) split linked axes into
their fields with `axis_items`.

## Timing (RTX 4500 Ada, cuda:0, float32, B = 8, task (i), `exp run` on 300 and 900 epochs)

| preset | N | s / epoch |
|---|---|---|
| extensive | 64, 128, 256, 512, 1024 | 0.0013, 0.0022, <0.001 (unresolved), 0.0035, 0.0171 |
| finite | 128, 256, 512, 1024 | 0.0019, 0.0023, 0.0004, 0.0009 |

Small N are launch-bound and below the resolution of a 600-epoch difference (startup is about
5 s), so 0.004 s per epoch bounds the extensive N <= 512 and 0.0025 the finite ones. Extensive
N = 1024 takes 134800 x 0.0171 s = 38 minutes (large_data measured 0.0178). SLURM limits: extensive
3 h (3.5 times slower slowest eligible card: 2.2 h), finite 1 h (bound 6 minutes). Both are far
below the partition limit (10 days); if a task is cut off, `exp run` resumes from its checkpoint
(every 10000 epochs), as `large_data` does.

## Tests

`tests/test_linear_variants.py`: both presets and twins load; the task axis expands to the three
data configs; N axis, N lr = 0.0128, beta 15; the schedule from beta and h (relaxation time
computed in the test); the data hash is the same across net seeds and different across tasks; the
twins train through `exp run`; the wrappers dry-run. `tests/test_linked_axes.py`: the mechanism.
Pins of the four presets appended to `tests/fixtures/preset_hashes.json`; no existing pin moved.
`tests/test_exp_hashes.py`'s helper now drops `center` and `orthonormal_scale` from the
reconstructed pre-teacher hash only while at default (a centred Gaussian task hashes `center`).
