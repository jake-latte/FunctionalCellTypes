---
type: infrastructure
complexity: simple
status: in progress
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Add exact centring and variance-matched orthonormal maps to the linear teacher

Item 1 of `linear-variants-program`, to the PI's decisions of 2026-11-20. The linear teacher
(`fct/tasks.py` `linear_teacher`, config `fct/config.py` DataConfig) already has `teacher:
gaussian | orthonormal` and per-latent bounds. The three tasks of the program need two additions:

- `linear_teacher.center: bool = False`. When true, the sample mean of Z over the P training
  points is subtracted exactly, before X and Y are formed. State how held-out points are treated
  (subtract the TRAINING mean, so the map is a fixed affine transform).
- `linear_teacher.orthonormal_scale: Literal["unit", "variance_matched"] = "unit"`. With
  "variance_matched" the orthonormal maps are multiplied by sqrt(D/K) (each map's own D: D_in for
  W_X, D_out for W_Y). Their Gram W^T W is then (D/K) I, and the expected feature variance matches
  the Gaussian maps' (entries N(0, 1/K)). Only valid with `teacher = "orthonormal"`; otherwise it
  is refused.

Both fields are hashed only at their non-default values, so every existing preset's hash is
unchanged (pinned-hash tests prove it). `fct.linear_theory`'s orthonormal-teacher checks
(`_check_orthonormal_teacher`) must either accept the scaled maps with the scale carried into
sX2 / sY2, or refuse them clearly. Pick one, say which, and test it.

## Acceptance criteria
- center = true: the training Z has zero mean to 1e-12 (float64), and X and Y inherit it.
- variance_matched: W^T W = (D/K) I to 1e-12. The empirical feature variance of X matches the
  Gaussian teacher's within sampling error at D = 1024 (state the tolerance from the theory).
- With the commutator [XX^T, YY^T] for an orthonormal teacher, either scale gives zero to
  rounding error (XX^T is proportional to YY^T). Gaussian maps give a nonzero commutator.
- Hash stability of every existing preset. Refusal of variance_matched with a Gaussian teacher.
- README/design doc updated.
