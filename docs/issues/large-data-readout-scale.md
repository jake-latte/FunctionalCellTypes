---
type: infrastructure
complexity: complex
status: in review
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Readout scale sqrt(D_out)/N for the large_data preset (`net.readout`)

On 2026-11-19 the PI chose option (b) for the large-data regime. Under the current loss, (N/2)·mse
plus a prior independent of beta, the local run of the preset samples the prior:
- held-out R^2 is about 0.01–0.07;
- the posterior samples have MSE ≈ 0.15, while the training mean has ≈ 0.05.

The saddle-point note (`latex/notes/large_data_saddle_point.tex`, branch
`large-data-saddle-point`, §6) shows why. With a 1/N readout, no rescaling of the likelihood
alone gives both an O(1) fit and Φ = O(1), for φ = id. Changing the readout from
Z = Vᵀφ(h)/N to Z = sqrt(D_out)·Vᵀφ(h)/N does give both, and leaves the loss and beta unchanged.
Every term of the action is then O(N), and the saddle point does not depend on N (the note's
eq. 6.15).

## Design
- `NetConfig.readout` takes the values "N" (the default, today's 1/N) and "sqrt_D_over_N".
  - It enters the hash only when it is not the default, as `B` and `init` do. Every existing
    cache keeps its hash; test against a known hash.
  - It applies in `MLP.forward`, in `EnsembleMLP.forward`, and in every other place that
    rebuilds the readout: sample_net, extend_trained staging, the large-data view, and the
    mean-field / theory code if any of it reads V. Grep for the 1/N readout factor and list
    every place it occurs.
- Check that `fct.large_data` observables and Φ summaries mean the same thing under the new
  readout: Φ is built from the hidden layer, so it should not change. Record the check.
- `fct/presets/large_data.json` and `large_data_tiny` set `readout: "sqrt_D_over_N"`.
- **SGLD step stability.** The readout's data curvature per weight grows by a factor D_out.
  Check that lr = 1e-4 (step N·lr) is still stable and mixes at every preset width
  (N = 64..1024). If it is not, report the largest stable lr and the new relaxation time to
  the PM; do not change lr quietly. Update `relaxation_epochs` in the view if its formula
  assumes the old scale.

## Acceptance criteria
- Forward pass: with readout "sqrt_D_over_N", Z equals sqrt(D_out) times the default Z, for
  MLP and EnsembleMLP, on the same weights.
- Existing hashes are unchanged; the new readout hashes differently.
- `large_data_tiny` runs end to end through `fct exp run`, and the notebook test still passes.
- **Local check against the theory**, which the PM reviews before the PI submits SLURM. Run
  the full preset at N = 64, 128 and 256, locally and at reduced epochs if needed, and execute
  the notebook. Report:
  - held-out MSE against the training-mean and zero baselines;
  - the fitted shrinkage of each teacher latent direction, against the note's prediction
    (≈ 0.57, 0.14, 0.05 at beta = 10, under idealised Ω; use the realised data matrices via the
    note's script);
  - whether Φ/P stays O(1) across N.
  A large disagreement with the theory is reported, not tuned away.
- The full suite is green.

## Decision (2026-11-19)
The PI chose to keep lr = 1e-4 under the new readout, knowing the Euler bias on the stiffest mode
is about 5 to 6% at N = 1024 and about 2.5% at N = 512 over teacher draws, and under 1% at
N <= 256. The preset description records it.
