---
type: infrastructure
complexity: complex
status: in progress
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Specify an experiment by N, nu and alpha (large-data limit of the linear teacher)

PI brief (todo.md, 2026-11-16), item 1. The goal is a single-hidden-layer network with the
non-spatial prior (`spatial = None`) trained on the linear teacher X = Z W_X^T, Y = Z W_Y^T,
with m = n = D (`data.D_in` already serves both). The limit is P, N, D -> infinity at fixed
ratios and fixed K. N is the main axis, and nu and alpha stay fixed.

## Proposed design (PM)
- `ExpConfig` gets an optional `large_data: {nu, alpha}` block. When it is set, each
  setting derives `data.P = round(nu * N)` and `data.D_in = round(P / alpha)` from its own
  `net.N`, with nu = P/N and alpha = P/D (PI, 2026-11-17). It then refuses a
  top-level `P` or a `linear_teacher.n_features` that disagrees, and refuses an axis on
  `data.P` or `data.D_in`. The derived values are written into each setting's config.json
  and setting.json, so readers see plain P and D.
- Rounding: round to the nearest integer and record the realised ratios P/N and D in
  setting.json, so the notebook plots against the realised ratios, not the nominal ones.
- Everything else stays fixed across N: K, latent bounds, teacher, weight_lambda, beta,
  the intensive lr, phi, L = 1, B. The SGLD step itself grows as N * lr (item
  `sgld-lr-scales-with-N`), so this item depends on that one.
- Preset `fct/presets/large_data.json` (full) and `large_data_tiny.json` (pipeline check, CPU,
  seconds): axis `net.N`, SGLD, `spatial: null`, L = 1, linear teacher, per-latent bounds
  (from `per-latent-bounds`).

## Acceptance criteria
- expand() of a large_data exp gives, for every N on the axis, P and D_in equal to the rounded
  formulas. A conflicting P, n_features or axis raises naming the field.
- Hashes and directory names of every existing preset are unchanged (`tests/test_exp_hashes.py`).
- `large_data_tiny` trains end to end through `fct exp run ROOT --index i` in a test.
- A SLURM script for the full preset is written under `jobs/` and NOT submitted.
