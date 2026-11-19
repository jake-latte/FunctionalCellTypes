---
type: data-science
complexity: complex
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Saddle point and single site of the large-data limit, iid prior (`latex/notes/large_data_saddle_point.tex`)

The PI asked on 2026-11-19 for the saddle-point equations and the single-site problem of the
network that the large_data preset samples. The limit is N, P, D -> infinity at fixed
nu = P/N and alpha = P/D, under the iid prior, in the formalism and style of
`latex/sections/01_setup.tex`. The local run had shown that the preset samples the prior, and
the note's order counting says which change gives a nontrivial limit.

## Result
- The sites factorise under the iid prior.
- The note gives the forward and backward saddle-point equations and the single-site measure
  of K effective weights. For phi = id it gives the exact finite-N density of Q.
- Order counting:
  - with beta = O(1), as in the code, the saddle point is the prior;
  - beta ~ b sqrt(D) is the marginal scaling, with critical b_c;
  - beta ~ N, which is the same as summing the loss over samples, makes the network
    interpolate, but Phi ~ sqrt(N);
  - a readout scale of sqrt(D)/N gives both an O(1) fit and Phi = O(1).
- The PI chose the readout option (b) on 2026-11-19; see large-data-readout-scale.
- Checks: `latex/notes/scripts/check_large_data_saddle_point.py` (numpy, about 10 s) and
  `large_data_realised_teacher.py`, which gives the realised-teacher predictions and the
  scatter of b_c through `fct.tasks.linear_teacher`.

## Acceptance criteria
- The note builds with no warnings.
- Every approximation is explicit.
- The numerical checks pass.
- A fresh review agrees.
