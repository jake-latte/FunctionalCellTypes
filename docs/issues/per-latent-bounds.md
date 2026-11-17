---
type: infrastructure
complexity: simple
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Per-latent uniform bounds for the linear teacher

PI brief (todo.md, 2026-11-16): the latents Z (P x K) of the linear teacher
X = Z W_X^T, Y = Z W_Y^T are iid uniform; give each of the K latents its own
bounds, to manipulate the symmetries of the dataset. First piece of a new
large-data experiment.

## What to change
- `DataConfig.latent_min` / `latent_max` and `LinearTeacherParams.latent_min` /
  `latent_max` accept a float (the same bounds for every latent, as now) or a list of
  exactly `n_latents` floats. Mixed is allowed (a scalar broadcasts).
- Load-time validation (`check_latent_interval`): list length == n_latents, every
  per-latent interval non-empty with finite width; messages name the field and the
  latent index.
- Draw `z[:, i] = lo_i + (hi_i - lo_i) * rand`; scalar bounds keep the draw bit for
  bit (same generator calls, same order), so datasets, caches and hashes of scalar
  configs do not move. Lists appear only in configs that use them.
- Every reader of the bounds handles per-latent bounds or refuses them loudly: the
  linear-teacher generator, the latent lattice test set, the experiment's
  `_task_fields`, the `phase_view` data-match check, the spectrum-monitor frame check.

## Acceptance criteria
- Scalar bounds: dataset bit-identical to the old formula; preset hashes unchanged.
- List bounds: each column in its own interval, sample mean and variance match
  (lo_i+hi_i)/2 and (hi_i-lo_i)^2/12; lo_i == hi_i, a wrong length or a non-finite
  width raises naming the latent index.
- An exp.json with per-latent bounds round-trips through expand / setting_config.
- Every other reader covered by a test; ruff clean; full suite green.

## Readers of the bounds
- `fct/tasks.py::linear_teacher` (draw) and `latent_lattice_dataset`: per-latent, tested.
- `fct/exp.py::_task_fields`: passes the bounds through unchanged, tested.
- `fct/phase_view.py` (`_check_matches_training`, `random_test_set`): regenerate through
  `make_dataset` / `resample`, so they follow the lists; tested.
- Spectrum-monitor frame check (`_validate_spectrum_frames`, `fct.spectrum.latent_basis`) and
  `fct/linear_theory.py::theory_parameters`: judge the generated latents, not the config
  fields, so they apply their own rule to per-latent data; tested for the monitor.
- `fct/linear_theory.py::uniform_latent_s2(P, K, a)`: takes an explicit scalar `a`, reads no
  config; unchanged.

## Review
A fresh correctness and style review found no correctness bug, verified hash stability
against the base and bit-identical scalar draws, and raised 4 low findings (duplicate axis
values, design.md gaps, a loose allclose test, schema docstring and wrapper), all fixed.
Noted for later: notebook prose and the spectrum-monitor thresholds assume one shared latent
interval.
