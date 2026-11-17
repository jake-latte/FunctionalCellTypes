---
type: data-science
complexity: complex
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Library functions for the large-data analysis: data spectra, mixing diagnostics, Phi

PI brief (todo.md, 2026-11-16), items 3a, 3c, 3d and 3e, as tested library functions
(`fct/large_data.py`) that the notebook calls.

## Observables
Raw weights are not identifiable, because hidden-unit permutations and sign flips leave the
posterior unchanged. Mixing is therefore judged on invariant observables of each sample:
- the train loss and MSE;
- the outputs f(x) on a fixed set of held-out inputs;
- the order parameter Phi^{mu nu} = (1/N) sum_i phi_i^mu phi_i^nu, summarised by:
  - tr(Phi)/P;
  - its top-k eigenvalues;
  - its projections u_k^T Phi u_k onto the top singular directions u_k of X (data space,
    fixed across samples).

## Mixing measures (PI confirmed all five, 2026-11-17; each documented with its equations in the notebook)
Here there are B chains of S samples each, and theta is a scalar observable.
1. **Within-chain autocorrelation and effective sample size.** The integrated
   autocorrelation time is tau_int = 1 + 2 sum_t rho_t, estimated with Geyer's initial
   positive sequence, giving ESS = S / tau_int per chain. This is computed from the dense
   monitor records, which shows that `sample_int` >> tau_int, so successive samples of one
   chain are effectively independent.
2. **Rank-normalised split-R-hat** (Vehtari et al. 2021) across the B chains:
   R-hat = sqrt(((S-1)/S W + B_var/S) / W), where W is the within-chain variance and B_var
   the between-chain variance, on split, rank-normalised chains. The criterion is
   R-hat < 1.01 for every observable.
3. **Between-chain distribution test.** Each chain's samples are compared with the pool of
   the others by a permutation test on the energy distance for the vector of observables.
   The p-values should be uniform: a KS test of the B p-values, plus a QQ plot.
4. **Cross-chain decorrelation.** The correlation of the observables between pairs of
   chains at equal times should be about 0 within its standard error, as in the
   ensemble-training check.
5. **Initialisation forgetting.** The correlation of each chain's samples with its own
   initial state should decay to 0 (this rules out chains that simply never moved).

## Data and order-parameter functions
- SVD of X and Y, and the eigenvalues of the commutator [XX^T, YY^T] (antisymmetric, so
  its eigenvalues are purely imaginary), with its norm relative to ||XX^T|| ||YY^T||.
- `order_parameter(net, X)` gives Phi. A summary across settings gives the entries of
  Phi against N at fixed nu and alpha: the mean and spread of the diagonal and off-diagonal
  entries, tr(Phi)/P and ||Phi||_F / P.

## Acceptance criteria (synthetic first)
- ESS and tau_int recover the known tau = (1 + rho)/(1 - rho) of AR(1) chains, for several
  rho, within the estimator's standard error.
- R-hat is about 1 for iid chains and > 1.1 for chains with shifted means. The energy test is
  calibrated (uniform p-values under the null) and detects a shifted chain.
- Phi of a network with known weights equals the explicit sum. Phi is O(1) for random
  networks at growing N in a synthetic check.
- The commutator is 0 for an orthonormal teacher with mutually diagonalisable X and Y, and
  nonzero for a generic Gaussian teacher.

## Outcome
`fct/mixing.py` (the generic MCMC diagnostics, numpy and scipy only, tested in
`tests/test_mixing.py`) and `fct/large_data.py` (observables, Phi, Phi against N, data
spectra, tested in `tests/test_large_data.py`).
Decisions the PI should know:
- tau and the ESS follow Stan / arviz exactly (initial positive and initial monotone
  sequences, floor tau >= 1/log10(n)), checked against a transcription of arviz's `_ess`.
  Fewer than 5 draws per chain (10 when split) raise: up to 4 draws Geyer's pair scan never
  runs and the floor alone sets tau (Stan and arviz return a number from 4 draws on, but it
  is not estimated from the data). R-hat needs S >= 4. The per-chain tau uses Stan's
  single-chain autocorrelation (gamma_t/gamma_0 - 1/(S-1)).
- For short chains the floor decides most estimates (about 99.6% of white-noise chains at
  S = 5, 86% at 8, 54% at 16, 22% at 32).
- The estimator's bias depends on S / tau: about +2.5% to +3.6% in tau at S = 2000 with
  S / tau >= 100 (the recovery tests allow +5% and compare with the SE of the mean), but
  strongly negative once S / tau is about 10 or less (-24% at S = 200, rho = 0.9), so the
  ESS is then overestimated. The ESS functions emit a `ShortChainWarning` when S / tau < 20
  or when the floor decided an estimate.
- The commutator vanishes for any orthonormal teacher, because then XX^T = ZZ^T = YY^T; the
  relative rotation W_Y = W_X R plays no part, and with a Gaussian W_X it does not make the
  commutator vanish. A second test uses X = U S_x V_x^T, Y = U S_y V_y^T (shared left singular
  vectors, different spectra), where the Gram matrices differ but commute.
- The energy test shares one set of random splits between the B chains (the pool is the same
  for each), so the B p-values are correlated and their KS test is a summary, not exact; for
  B = 2 the KS outputs are NaN. It assumes independent samples within a chain and refuses more
  than 10 000 pooled points (an 800 MB distance matrix).
- Phi against N: log-log slopes only for the positive statistics; offdiag_mean is reported on
  a linear scale with its SE over samples. A weighted slope fit is available.
- scipy (already installed through scikit-learn) is now a declared dependency.

## Review
- A fresh correctness and style review checked R-hat and the multi-chain ESS against
  independent hand-written references.
- First pass: 3 silent failures (negative or infinite tau, ESS = -B S for one chain,
  log-log slopes of signed statistics), recovery tests about 14x too loose, an estimator
  that was not quite Stan's, and 6 lower-priority items; all fixed.
- Confirmation pass: the Stan-style estimator verified to 1e-15; it found the 4-draw
  degeneracy and the wrong sign in the bias wording, both fixed; the coupling of
  `fct/mixing.py` to torch was removed.
