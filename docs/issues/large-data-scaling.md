---
type: infrastructure
complexity: complex
status: done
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

## Fix round 1
Review fixes (tests in `tests/test_large_data_exp.py`):
- `large_data` with `axes: null` (which stands for the modularity axes, with a `data.task` axis) is refused at load, naming `large_data`.
- The size checks use only the N values that run (the `net.N` axis, else the base N), so a base N that is never run no longer refuses an experiment (`large_data_run_Ns`).
- A non-integer `net.N` axis value is a ValidationError naming `net.N`.
- Rounding is Python `round` (nearest, ties to even); stated in the docstring and `docs/design.md`, pinned by tie tests with hard-coded values (nu = 0.5 at N = 3, 5, 7, 9 gives P = 2, 2, 4, 4).
- The end-to-end test asserts each setting `done`, hard-coded (P, D) = (16, 8), (32, 16), and finite training losses.
- `large_data_tiny` says it is training-only (P < meanfield n_points) and names the right test file; the `large_data` description no longer claims N = 1024 is the largest one-GPU size; README re-wrapped.

PI decision (2026-11-18): `large_data` uses float32.
- Preset: `dtype` float32, description updated with the reason; only the `large_data` train and solve pins changed (`exp_hash` does not include dtype by design). `large_data_tiny` stays float64 (a CPU pipeline check).
- TF32: nothing in fct sets `allow_tf32` or `set_float32_matmul_precision`, so matmul TF32 stays off; `test_float32_training_does_not_enable_tf32` holds it (CPU-readable global flags, not vacuous).
- Check (N = 64, P = 128, D = 64, B = 8, 20000 epochs, CPU, same data and initial net cast from float64, SGLD noise differs by dtype, summaries computed in float64, mean of the second half of the chain per member, |diff| / SE over the 8 members): loss 1.28, mse 1.70, test output power 0.24, phi_trace 1.48, top Phi eigenvalues 1.48 / 0.25 / 0.98, Phi projections 1.50 / 0.68 / 1.31; max 1.70, none above 2. Pathwise the chains do not stay together (the noise draws differ by dtype): training loss up to 6% apart at recorded epochs, final parameters O(1) apart; so only the distribution is comparable, and it agrees.
  That uncoupled check is underpowered for the top Phi mode: 2 SE is about 5 to 6% of phi_trace, the top eigenvalue and its projection (about 0.5% for loss and mse), and the float32 means were 3.7 to 5.6% lower in every window (z -1.5 to -1.9): not significant, not excluded either. It is not evidence of no bias.
- Decisive check (fixed rule, set before the run): (a) coupled pathwise, N = 64, B = 8, 20000 epochs, CPU, same data and initial net, the SGLD noise drawn in float64 from one seeded generator and cast to float32, so the chains differ by rounding only (tmp script; no fct code changed). Max over members and the 21 recorded epochs of the relative difference: parameters 7.3e-7, loss 1.0e-7, phi_trace 5.1e-7, phi_top_eigs[0] 5.4e-7. The gap saturates at about 7e-7 by epoch 1000 and does not grow (the chain contracts, not chaotic). The rule (Phi gap below 0.1%) is met by more than three orders of magnitude, so the float32 difference seen above was sampling noise. (b) Also, B = 32 per dtype, uncoupled, local GPU, second-half means: top Phi eigenvalue -0.40% (2 SE 3.7%, |d|/SE 0.22), phi_trace -0.54% (2 SE 3.4%), loss -0.25% (2 SE 0.35%, 1.41), mse -0.03%, test power -0.19%; the largest |d|/SE is 1.68 (the second Phi eigenvalue, -2.7%, 2 SE 3.2%). Verdict: float32 kept.
- Time per epoch on CPU (N = 64): float64 0.0037 to 0.0056 s (machine load varied), float32 0.0017 s.
- GPU (local RTX 4500 Ada, 24 GB, no job submitted), N = 1024, P = 2048, D = 1024, B = 8, no monitor: float32 0.018 s/epoch (about 6 min for 20000 epochs, 0.7 GB), float64 0.32 s/epoch (about 108 min).
- `jobs/large_data.sh` (PI-approved, default gpu partition, any GPU except the excluded sm_61 (P5000) nodes): monitor cost at N = 1024 in float32 on the local GPU is 0.27 s for the first call (8 members) then about 0.015 s, 20 calls; checkpoints a few seconds; total about 6 min (356 s of epochs plus about 10 s). Time limit 1 h (3x, rounded up to a whole hour), 4 CPUs, 8 GB; the header comment gives these timings and points at the TF32 test. Nothing submitted.

## Review record
- Review 1 (fresh reviewer, 81393f9): 1 high (axes null accepted, failed at run time), 6 low/medium; SLURM sizing raised for the PI.
- Fix round 1 + PI float32 decision (d008689, 71ff0d5): all findings fixed; regression tests confirmed red on 81393f9.
- Confirmation review (fresh reviewer, d008689): all first-round findings fixed; flagged the uncoupled dtype check as underpowered for the top Phi mode, which led to the coupled check above; doc staleness fixed in 71ff0d5 (checked by the PM).
- Full suite at 71ff0d5: 2914 passed.
