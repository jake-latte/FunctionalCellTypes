---
type: infrastructure
complexity: simple
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# The 'toy' task: latents with symmetry sectors, x = z, y = M z

Item T3 of docs/issues/toy-program.md (PI decisions: uniform-in-ball law per sector, always a
seeded random rotation S).

## Interface

`data.task = "toy"`, with DataConfig fields
- `toy_sector_dims: list[PosInt]` (d_a, default [2, 2]) and `toy_sector_radii: list[PosFloat]`
  (a_a, same length, default [1.0, 1.0]);
- `toy_D_out: PosInt | None` (None -> K; otherwise >= K, else refused);
- `D_in` must equal K = sum(d_a) (refused otherwise, as the object_action / what_where tasks do),
  so W_X = I.

Hashes: the three fields are in `HASH_OMITTED_AT_DEFAULT`, so every existing hash is unchanged and
a toy config hashes its own values. (An unrelated task's config that sets them off-default would
still hash them, as the other tasks' fields do.)

Law: z_a uniform in the d_a-ball of radius a_a, independent across sectors; per-coordinate variance
lambda_a = a_a^2 / (d_a + 2). Sampling: Gaussian direction times radius * u^(1/d).
Stream (CPU generator seeded with data.seed): K^2 normals -> S (sign-fixed QR, Haar); D_out * K
normals -> M (same, orthonormal columns); then per sector in order n*d normals, n uniforms.
S and M come first so `resample` re-expresses fresh samples with the reference's S and M.
Data: z = z_blocks S^T (z = S z_blocks), x = z, y = z M^T.

- factors: the K sector-basis latents `z{a}_{j}` (S^T z); groups: `sector{a}` -> its factors.
- extras: S, M, sector_dims, sector_radii, lambdas (per sector), sector_projectors
  (n_sectors, K, K) with P_a = S_a S_a^T.
- resample: supported (keeps S, M). latent_lattice_dataset: refused (linear_teacher only; a lattice
  of a ball has no meaning).
- Not touched: fct/exp.py (EXP_TASKS and the preset task field) -- T5 adds the toy to presets.

## Acceptance (tests/test_toy_task.py, 13 tests)

1. Sample covariance (P = 2e5) in the sector basis = diag(lambda_a repeated), entrywise within 5 SE,
   SE_ij <= sqrt(3 lambda_i lambda_j / P) (E z^4 / lambda^2 = 3(d+2)/(d+4) < 3); off-sector blocks
   included; also Sigma_x = S Lambda S^T.
2. ||z_a|| <= a_a for every sample; KS of u = (r/a)^d against U(0,1) below 1.95/sqrt(P); direction
   isotropy.
3. S orthogonal, M orthonormal columns, x = z and y = z M^T exact, D_in = K enforced, D_out < K
   refused, length mismatch and non-positive radii refused.
4. Deterministic per seed, differs across seeds (S, M, samples).
5. Existing hashes unchanged: the guard is tests/test_exp_hashes.py::test_a_preset_keeps_its_hashes
   (the preset pins). Tests that rebuild an expected hash from the config dump now drop the
   toy fields (while at their defaults) through tests/hash_helpers.py, and
   test_schema.py's expected table lists the three toy fields.
6. task toy, phi id, L = 1, 5 epochs through train_from_config: finite loss.
7. data.center = true and an empty sector list are refused; resample refuses a reference whose
   sectors / M do not match the config.
8. ruff check and format clean. Results: see the commit report (toy tests, the five hash-related
   test files); the full suite is run at merge.

## Merge (2026-12-04)
Two review rounds plus a confirmation review: the ball sampler (KS-checked), S, M, the factors and seeding are verified.
Fixed: the hash-test helpers, the center refusal, a float32-tolerant reference check, and the isotropy test. PM full suite at ba2a2e1:
3983 passed. Fast-forwarded to main.
