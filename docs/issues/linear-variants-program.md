---
type: data-science
complexity: complex
status: in progress
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Linear-teacher variants in the finite and extensive regimes (PI's todo.md, 2026-11-20)

Single hidden layer, phi = id, linear_teacher, no spatial prior. Three tasks:
- (i) orthonormal W_X, W_Y, with isotropic and centred Z;
- (ii) Gaussian W_X, W_Y ~ N(0, 1/K), with isotropic and centred Z;
- (iii) orthonormal W_X, W_Y, with anisotropic and centred Z.

Two sub-experiments:
- finite P, D;
- extensive P, D proportional to N (the `large_data` regime).

Each task gets an SGLD ensemble. The notebook shows six analyses:
1. the task is solved (loss curves and example outputs);
2. hidden-unit tuning to the latents (rates, MI, rate overlaps, MI overlaps);
3. the empirical Phi, XXᵀ and YYᵀ with their spectra and eigenvectors;
4. the spectrum of [XXᵀ, YYᵀ];
5. the general mean-field Phi against the empirical Phi;
6. the ansatz-restricted mean field against the general one.

This waits on `large-data-results`, whose verdict decides whether that regime is fit for the
extensive sub-experiment, and on `linear-meanfield-solver`.

Note: with an exactly orthonormal teacher, XXᵀ = Z W_XᵀW_X Zᵀ = ZZᵀ = YYᵀ, so the commutator in
(i) and (iii) is zero to rounding error whatever Z is. Only (ii) has a nonzero commutator; (i)
and (iii) are its controls. Anisotropy in (iii) breaks the degeneracy of the spectrum, not the
commutation.

## Work items, in order
1. **teacher-variants** (infrastructure, simple). Most of this already exists: `teacher:
   gaussian | orthonormal`, and per-latent bounds `latent_min` / `latent_max`. Centred and
   isotropic means bounds of [-a, a], the same a for every latent. Anisotropic means
   [-a_k, a_k] with distinct a_k. To add: an optional `linear_teacher.center: bool`, which
   subtracts the sample mean of Z exactly (hashed only when true), if the PI wants exact
   centring (Q2).
2. **meanfield-readout-gain** (infrastructure, complex). DONE (merged 2026-11-21). Put the readout gain of
   `net.readout = "sqrt_D_over_N"` into the action, so the linear solve accepts the extensive
   presets (today it refuses them). Test it against the saddle-point note's per-mode equations
   at large N. Depends on `linear-meanfield-solver`.
3. **ansatz-meanfield** (data-science, complex). The ansatz-restricted solve for the iid prior:
   Phi is diagonal in a fixed basis (Q4), which gives one scalar equation per mode. Report it
   and its distance from the general solve. When XXᵀ and YYᵀ commute the two must agree exactly
   (this is the test). Synthetic-first.
4. **linear-variants-presets** (infrastructure, simple). DONE (merged 2026-11-21). Two presets, `linear_variants_finite`
   and `linear_variants_extensive`, each with the 3 tasks on an axis (crossed with N where
   relevant). The SGLD settings follow `large_data`: beta, B, the sample schedule, float32 and
   the readout. Pinned hashes, and SLURM job wrappers sized from a timing.
5. **linear-variants-view and notebook** (data-science, complex). IN REVIEW (branch linear-variants-view; results in docs/results/linear_variants_2026-11.md). `fct/linear_variants_view.py`
   reuses `fct.tuning`, `fct.modularity` (MI and overlaps), `fct.large_data_view` (losses,
   samples) and `fct.meanfield`. `notebooks/build_linear_variants.py` writes
   `linear_variants.ipynb` with sections 1-6 for each (task, sub-experiment). Validated first on
   synthetic or tiny-trained ensembles with known answers: for (i), the commutator = 0 and
   ansatz = general. For centred isotropic tasks the per-mode labels of a near-degenerate span
   are seed-specific (`Prediction.min_rel_gap`: median 3.5%, first percentile 0.47% at P = 256,
   K = 3), so the view compares pooled spans, not labelled modes, across seeds; and
   `fct.linear_ring.latent_angles` (modes u_2, u_3 of a K = 3 frame) assumes a mean direction as
   mode 1, which centred data lack.
   View note: the presets use linked axes (`"net.N+train.lr"`, and a five-field task axis), so
   `setting.axes["net.N"]` does not exist. Read N, the task's teacher, scale, centring and
   widths from `setting_config(exp, setting)` (or `fct.exp.axis_items(setting.axes)` for
   per-field values; `axis_values(exp.axes, "net.N")` for the axis's values), never from the
   axis key.
6. **The SLURM commands** go to the PI after 4 merges. Training does not wait for item 5.

## Questions for the PI (proposed answers in brackets)
- Q1. Finite regime sizes? [P = 256, D_in = D_out = 16, K = 3, with N in {128, 256, 512, 1024}
  as an axis, so mean-field agreement can be watched as N grows.]
- Q2. Centred and isotropic: in distribution (symmetric, equal-width uniform latents), or exactly
  in the sample (subtract the sample mean; whiten Z)? [Centre exactly, isotropic in
  distribution.]
- Q3. Anisotropic widths? [Half-widths 1, 0.7, 0.4: the large_data widths, centred.]
- Q4. The ansatz basis when XXᵀ and YYᵀ do not commute (task ii)? [The eigenbasis of XXᵀ, which
  carries the prior. YYᵀ's is reported as an alternative.]
- Q5. Same SGLD settings as large_data in both regimes (beta 10, B 8, float32, readout
  sqrt_D_over_N, the sample schedule)? [Yes, unless large-data-results says otherwise.]

## PI decisions (2026-11-20, all as recommended)
- "Solved" means the posterior mean beats the per-output training-mean baseline. beta = 15
  (margin over the large-N threshold 10.70; large-data-results). Single samples will not beat it
  at this beta, and that is expected.
- SGLD settings as `large_data` in both regimes, except beta: B = 8, float32, readout
  sqrt_D_over_N. The sample schedule is stretched by the relaxation factor beta/10 = 1.5.
- Orthonormal teacher maps rescaled by sqrt(D/K), so (i) and (iii) have the feature variance of
  (ii). This is a new option, hashed only when on; existing orthonormal presets are unchanged.
- Q1: finite regime P = 256, D_in = D_out = 16, K = 3, N in {128, 256, 512, 1024}.
- Q2: Z centred exactly (sample mean subtracted); isotropic in distribution.
- Q3: anisotropic half-widths 1, 0.7, 0.4, centred.
- Q4: ansatz basis = eigenbasis of XX^T; YY^T's reported as an alternative.
- The N = 512 mixing flag in large_data is accepted (means match the theory); revisit if the
  variants show it. lr at N = 1024 waits on the discriminating runs in large-data-results.
