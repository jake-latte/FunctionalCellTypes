---
type: infrastructure
complexity: simple
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# W3: the spatial mean-field inputs from a config

Program: `docs/issues/spatial-linear-meanfield-program.md` (W3). Branch `spatial-mf-inputs`, from
064012f. PI decisions applied: any symmetric K (random embeddings too), general K_in and K_out, the
floored spectrum under the penalty. Not wired into `run_meanfield` / `exp` (W4).

## Acceptance criteria
1. On `linear_ring_tiny`, penalty and whitened, the hidden spectra equal `network_parameters`' lam
   (1e-12, sorted multisets with multiplicity), grouped exactly (at most N/2 + 1 distinct values).
2. On a `phase_transition` setting (random embedding, d = 2, lambda_max, non-scalar K_in and K_out)
   the spectra equal the eigenvalues of `fct.spatial`'s sampled covariance (S_floored^2 under the
   penalty, K whitened) to 1e-10; the OutputKernel, K_in and Phi0 reproduce the sampled ones.
3. Consecutive layers share a population: hidden layer l's spectrum is that of `spaces[l].post`,
   which is `spaces[l + 1].pre`.
4. L = 1 on `linear_ring_tiny` solves from these inputs (at the config's own eta = 1, which was
   accepted) and matches `ansatz_free_kernel` at gamma = 0 to 1e-8 (C~ = C + delta I).
5. No hash moves, `linear_theory`'s tests pass unchanged, ruff clean.

## Interface
- `fct/spatial_meanfield.py` (new, so that `fct.meanfield` and the numpy ring theory stay as they are):
  - `spatial_meanfield_inputs(cfg, dataset) -> SpatialMeanfieldInputs(kernels, Phi0, K_in)`;
    `kernels` is for `LinearProblem.spatial`, `Phi0 = input_kernel(X, K_in)` for `LinearProblem.Phi0`.
    ValueError: no spatial section, `net.phi != "id"`, or a dataset of the wrong shape.
  - `sampled_kernel(pop, floored)`: K, or S_floored^2 = M^-1 under the penalty (symmetrised).
- `fct/linear_theory.py`: the spectrum rule is now one function, `sampled_spectrum(pop, floored, ring)`
  (K's spectrum, floored at `pop.report.floor` under the penalty; exact circulant spectrum for a
  ring, `eigvalsh` otherwise), which `network_parameters` calls. Its results are unchanged.
- The 1 / weight_lambda of Cov(W) is not in the kernels; it is the solver's `prior_scale`.
- Hidden spectra cover d = 1 grid as a ring; every other population (random embedding, d > 1) uses
  `eigvalsh`, so a spectrum from a random embedding has no multiplicity structure.
- Under the penalty, K_in and K_out are the floored kernels (the ones the run samples), which differs
  from K only where those are rank-deficient to below `min_rel_eig`.

## What ran
`tests/test_spatial_meanfield_inputs.py` (12 passed); `test_linear_theory.py`, `test_linear_spatial.py`,
`test_teacher_variants.py` (173 passed with it); `tests/test_exp_hashes.py` (64 passed); `ruff check`
and `ruff format --check` clean.

## Review round 1 (fixes)
- The random-embedding test now has floored modes in the input, hidden and output populations
  (min_rel_eig 0.3), asserts they exist, and asserts the penalty and whitened K_in and K_out differ.
  Mutation: `sampled_kernel` ignoring `floored` now fails the penalty case (it passed before).
- `spatial_meanfield_inputs(cfg, dataset, n_points=None)` builds Phi0 on the first n_points points;
  tested with n_points < P. `LinearProblem.__post_init__` refuses a Phi0 that is not P x P with P
  the rows of Y (a shape check only; the non-spatial path is otherwise unchanged).
- Test docstring corrected; the ring path is also compared with eigvalsh of the sampled kernel
  rebuilt from K and the floor in the test.
- Whitened kernels are S S (the kernel sampled); the symmetrisation is applied to that product only.
- `sampled_spectrum`, `ring_spectrum` and their helpers moved to `fct/spatial.py`; `linear_theory`
  imports them (`lt.ring_spectrum` still exists). `floored` is computed once; the dataset check is
  `meanfield._check_dataset_sizes`; `lin.F64` is used; the tests' dict is `CPU64`.
- Ran: the new file (14), test_linear_theory, test_linear_ring, test_linear_without_ansatz,
  test_linear_spatial, test_linear_meanfield (212 passed together), test_exp_hashes (passed), ruff.

## Merge (PM, 2026-11-23)
Review: a fresh adversarial reviewer found the maths correct. The linear_theory refactor is
bit-identical on every linear_ring* setting, the ring spectrum equals eigvalsh of the sampled
kernel to 3e-15, and the floor follows the lambda_max rescaling as training does. Round 1 fixed:
- the penalty test now makes the floor bind on the input, hidden and output kernels; the
  ignore-the-floor mutation now fails;
- n_points is respected, and LinearProblem checks the Phi0/Y shapes;
- the ring has an independent eigvalsh oracle;
- the whitened kernel is S @ S;
- sampled_spectrum moved to fct/spatial.py.
PM full suite on 3b5b2f1: 3779 passed, 1 failed. The failure was
test_spatial_exp_notebook_runs_on_an_id_setting, a Jupyter kernel start timeout under host load;
it passed on a rerun (1 passed).
