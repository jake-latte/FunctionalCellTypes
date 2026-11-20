---
type: infrastructure
complexity: simple
status: todo
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Write the latex note on the linear mean-field fixed-point iteration

After `linear-meanfield-solver` settles its interface. A self-contained note
`latex/notes/linear_meanfield_iteration.tex` (same preamble/macros convention as the other
notes in `latex/notes/`) that:
- starts from the action S(Φ, Φ̂) in `fct.meanfield`, and the mapping of (β, λ_w, λ_r) onto
  (prior_scale, α, λ_r, c) (`network_constants`);
- derives the Gaussian single site for φ = id, its exact normaliser, and equations (a)–(c) of
  the solver item, including the Σ⁻¹-free form of (a) and the normalisability condition;
- states the damped Picard iteration exactly as implemented (initialisation, ordering of the
  layer updates, damping and its halving rule, the stopping residual, failure modes);
- reduces L = 1 to the per-mode scalar equation used as the test oracle, and relates it to the
  existing linear notes (`linear_solution_limits.tex`, `large_data_saddle_point.tex`) where they
  overlap (same equation in a different normalisation, or not);
- names every symbol with its code identifier.

## Acceptance criteria
- Builds with `latexmk -pdf -outdir=build` in `latex/notes`.
- Every equation numbered (a)–(c) matches the code (a reviewer checks each against
  `fct/meanfield.py` line by line).
- A fresh reviewer checks the derivation.
</content>
</invoke>
