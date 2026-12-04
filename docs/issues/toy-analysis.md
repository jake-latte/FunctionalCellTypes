---
type: data-science
complexity: complex
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Toy analysis: the quantities toy.tex predicts, measured on a trained net

Item T4 of docs/issues/toy-program.md. Module `fct/toy_analysis.py`, tests
`tests/test_toy_analysis.py`. No pipeline, preset, CLI or notebook wiring: that is T5.

## Conventions

- Encoder W = U / sqrt(D_in) (N, K), the effective first layer, so h = W z + b is exactly the
  net's pre-activation (`toy_encoders`; a test checks it against the forward pass).
- Sector basis: the toy data are z = S z~, so h = W S z~ + b and the sector-basis loadings are
  U~ = W S. u~_{a,i} (length d_a) is neuron i's row of U~'s column block a, and
  Q~ = U~^T U~ = S^T Q S.
- toy.tex writes U = S^T U~ and U~_a = P_a U ("Introducing Symmetry"). Neither type-checks
  for an (N, K) U; U~ = U S is what its h = U z requires. The measures use U~ = W S.

## Measures (all per network)

1. **Off-block mass** ||Q~_off||_F / ||Q~||_F, with Q~_off being Q~ with its d_a x d_a
   diagonal blocks zeroed. Predicted 0.
2. **Cross-sector mixing**, per neuron, with n_{a,i} = ||u~_{a,i}||:
   m_i = sum_{a != b} n_a n_b / ((M - 1) sum_a n_a^2) = ((sum n)^2 - sum n^2) / ((M - 1) sum n^2).
   By Cauchy-Schwarz this is 0 iff the neuron loads a single sector and 1 iff it loads all M
   equally. A silent neuron (sum n^2 below 1e-6 of the largest) gets NaN. The summary is the
   energy-weighted mean sum_i num_i / sum_i den_i, which silent neurons do not move. With one
   sector it is 0. toy.tex's energy weights each pair by a_a a_b; this measure leaves the
   weights out, so it reads the geometry alone. Predicted 0.
3. **Sector weights** q^_a = tr(Q~_aa) / d_a = ||U~_a||_F^2 / d_a, against toy.tex's optimum
   (the equation after "Importing that result gives"):

       Q* = (sum_b d_b sqrt(lambda_b + a_b^2) / v) sum_a q_a P_a,   q_a = 1 / sqrt(lambda_a + a_a^2).

   So Q~*_aa = const * q_a I_{d_a}. The brief's formula agrees with toy.tex.
   - lambda_a is empirical: lambda_a = mean_p ||z~_a||^2 / d_a (no mean subtracted, since the
     latents are zero-mean by construction).
   - a_a is by default the **effective support** (`effective_support`):
     a_a^eff = sqrt(mean_e s_a(e)^2), where s_a(e) = max_p e . z~_a is the data's directional
     support.
     - Why: toy.tex's a_a enters through each neuron's s(-u). On P samples this is below the
       radius max_p ||z~_a||, more so as d grows. For P = 1000 in the unit ball, the analytic
       values are 0.987, 0.968 and 0.889 at d = 2, 3 and 6.
     - Why the mean square: the energy charges a neuron of direction e with s_a(e)^2 n^2, so
       the average over directions is a mean square, and a_a^eff is its root. It agrees with
       the mean to 1e-3.
     - Which directions: a fixed set of 1024 random directions, not the neurons' own. The
       prediction is then a property of the data alone, the same for every network compared
       with it.
     - The directions come from numpy's PCG64, not torch. The toy task draws the ball's
       Gaussian directions from torch with data.seed, so a torch generator with a matching
       seed would replay sample directions. Each replayed direction finds a sample at the
       full radius: 0.92 instead of 0.89 at d = 6. A test covers this.
   - The max-radius prediction is kept as a reported alternative (`predicted_weights_max`,
     `weight_ratios_max`).
   - Also reported, but not used by the prediction: the support the network's own directions
     see, `radii_eff_net` (`network_support`):
     a_net = sqrt(sum_i n_{a,i}^2 s_a(-e_{a,i})^2 / sum_i n_{a,i}^2). On one sample s_a varies
     with the direction, so a network can lower its energy by pointing neurons where
     s_a(-e) is small. If a_net sits clearly below a_eff, the sample is pinning the
     arrangement.
   - `toy_measures(shift=None)`, which is what a run with rate_lambda = 0 has as its
     `ToyRun.shift`, raises a ValueError that names rate_lambda.
   - Optional isotropic shift (`prior_shift`, `toy_measures(shift=...)`):
     C -> C + shift I, with shift = weight_lambda D_in / (rate_lambda P).
     - Derivation: compute_loss has the prior (weight_lambda/2beta) ||U||^2 and the rate
       (rate_lambda/2beta) sum_p ||phi(h_p)||^2. With U = sqrt(D_in) W and phi = id, the rate
       is P (tr(W Sigma W^T) + ||b||^2). So prior + rate = (rate_lambda P/2beta)
       (energy + shift tr Q), and beta cancels.
     - Checked against compute_loss in a test.
     - Exact for phi = id only. The prior on V is the readout constraint and is not part of
       it.
     - `shift_fraction` = shift / min_a (lambda_a + a_a^eff^2) reports its size.
     - `load_toy_run` returns the run's shift (None when rate_lambda = 0).
   - The constant (it holds v = ||V||_F^2) is fitted by least squares,
     scale = q^ . q / q . q. The reported ratios are q^_a / (scale q_a), each predicted 1.
   - Also reported is the block anisotropy ||Q~_aa - q^_a I||_F / ||Q~_aa||_F, predicted 0
     (Q* is isotropic in each sector). Its maximum is sqrt(1 - 1/d_a), reached by a rank-one
     block. It is NaN for an unloaded sector, whose q^_a = 0 already flags it.
4. **Non-negative rates**: the fraction of samples with phi(h_i) >= 0, h = x W^T + b.
   - It is given per neuron. The overall value is taken over the active neurons only:
     silent neurons (||w_i||^2 below 1e-6 of the largest) are left out, since a silent
     neuron's rate is its constant bias, whose sign is arbitrary. Their count is reported
     (`n_silent`).
   - The size of the negativity is reported too (`negativity`): the lowest rate, the mean
     negative part mean max(-phi, 0), and that mean over mean |phi|.
   - The trained b is compared with two biases, as per-neuron ratios (NaN for silent
     neurons, None without a bias):
     - toy.tex's b_i* = s_S(-u_i) = sum_a a_a ||u~_{a,i}|| with the radius
       (`predicted_bias`);
     - the bias the data require, b_i^emp = max_p (-x W^T)_{p,i} (`required_bias`).
     Both make every rate non-negative (tested).
5. **Across seeds** (`seed_comparison`, members of one dataset, so one S). These are pairwise
   (B, B, M) matrices.
   - Frame angle: the largest principal angle between the top-r eigenvector subspaces of
     Q~_aa of two members, computed as atan2(||(I - A A^T) B||_2, sigma_min(A^T B)), in
     [0, pi/2]. For d_a = 2, r = 1 it is the rotation angle mod pi. Each member's frame gap
     (mu_r - mu_{r+1}) / mu_1 is reported alongside. **Caveat:** Q~_aa is predicted
     isotropic, so at the optimum its frame is undefined, and the angle is then noise. Read it
     only where the gap is clearly above 0. NaN when either member does not load the sector.
   - Loading similarity, which needs no anisotropy. It uses unit directions e_i, weights
     w_i = n_{a,i}^2 and the kernel k = exp(kappa (e . e' - 1)), with kappa = 10 (about 25
     degrees):

         sim = K_AB / sqrt(K_AA K_BB),   K_AB = sum_ij w_i w_j k(e_i, e_j).

     It is 1 for the same weighted directions in any neuron order, and lower when the
     arrangements differ. I first used a best-match cosine. It saturated (0.997) on a trained
     net with N = 32, whose neurons cover the circle densely in different arrangements, so I
     replaced it. A test now covers this case (two dense cluster arrangements 45 degrees
     apart: similarity < 0.2).

Ensembles: `toy_encoders` and `load_toy_run` always return a member axis, W (B, N, K) and
b (B, N), with B = 1 for a single net. `summarise_members` gives the mean and SE
(`fct.spectrum.member_mean_sem`, std ddof 1 / sqrt B, B >= 2) of the off-block mass, the
mixing summary, the weight scale and both sets of ratios, the block anisotropy, the overall
non-negative fraction, the mean negative part and the silent count.

Refusals:
- a non-toy dataset (`toy_sectors`) and a non-toy run (`load_toy_run`, before reading any
  weights);
- L != 1 (`toy_encoders`, `load_toy_run`);
- inconsistent shapes of W, b and x;
- a non-orthogonal S, or sector dims that do not sum to K;
- a zero encoder, for the off-block mass and the mixing summary;
- a spatial-prior run (`load_toy_run`): the analysis and its shift assume the plain weight
  L2 norm;
- prior_shift with rate_lambda = 0;
- a seed comparison of fewer than 2 members.

## Synthetic ground truth (tests/test_toy_analysis.py, 54 tests)

Every encoder is built in the sector basis and rotated by a random S, so the measures must
undo S.
- (a) Disentangled, dims (2, 1, 3), with 2 d_a neurons on +-sqrt(q_a/2) e_j plus one silent
  neuron. Checked: Q~ = blockdiag(q_a I) exactly, off-block mass 0, mixing 0 (and NaN for the
  silent neuron), q^ = q, anisotropy 0. With q = 3 q_pred: scale 3, ratios 1. A sector off
  the prediction gives the ratios (1/2, 3/2).
- (b) Mixed.
  - One neuron (cos t, sin t) across two 1-d sectors: off-block mass |sin 2t| / sqrt 2 and
    mixing |sin 2t|, for t in {0, 0.3, pi/4, 1.2}.
  - The pair (c, s), (c, -s): off-block mass 0 but mixing |sin 2t|, so the two measures
    differ as they should.
  - Three sectors: norms (1,1,1) give 1, norms (1,1,0) give 1/2, and the energy-weighted
    summary is 8/12.
  - A single sector gives 0.
  - A known block anisotropy: 1.5 sqrt(2/17).
- (c) Rotation. Seeds differ by R(theta) within a 2-d sector, with neurons of norm 2 and 1
  so the frame is defined.
  - The frame angle recovers theta = 0.3, and folds theta = 2.0 to pi - 2.0.
  - The similarity is 1 for a neuron-shuffled copy, and equals the closed form at
    kappa = 1 and 10.
  - Pairwise matrices: symmetric, zero diagonal, angle(0.3, 0.5) = 0.2, gap 0.75.
- Biases. Latents on a symmetric grid, b = (0.5, 1, -2): non-negative fractions
  (0.75, 1, 0), the same for tanh, all 1 for relu, and 0.5 without bias.
  `predicted_bias` makes every rate non-negative for a random mixed W. The empirical
  (lambda, a) and b* = sum_a a_a n_a are checked by hand.
- The predicted solution itself (q = 5 q_pred, b = b*) gives every predicted value.
  `summarise_members` gives the mean and SE.
- Finite-sample support. For a uniform ball with P = 1000 at d = 2, 3 and 6, a_eff matches
  the analytic sqrt E[(max_p e.z)^2] (0.9873, 0.9676, 0.8885; the projection density is
  proportional to (1 - t^2)^((d-1)/2)) within 0.01, where the seed spread is 0.002. It is
  below the radius, deterministic, and right for a 1-d sector. It is unaffected by a data
  seed equal to its own.
- `required_bias` is checked by hand and gives non-negative rates. On the asymmetric grid
  [-0.5, 1] it gives (0.5, 1, 1) for z, -z and 2z, which pins its sign.
- shift_fraction with shift 0.5 on two sectors of different lambda + a^2 is 0.5 over the
  smaller of the two.
- The effective support on a star of points (10, 0), (-1, 0), (0, +-1) is the root mean
  square of s(theta), 5.04, within 5%. The mean, 3.65, would fail.
- network_support by hand: neurons (1, 0) and (-2, 0) on the star give
  sqrt((1 + 4 * 100) / 5). It is NaN for an unloaded sector.
- The prior shift: q = 1/sqrt(lambda + a^2 + shift) by hand; prior_shift's formula; and
  prior + rate from `compute_loss` = rate/2 P w^2 (lambda + shift) for one neuron.
- Silent neurons at b = +-1e-9: left out of the overall fraction (1.75/2) and counted (2).
  `negativity` is checked by hand.
- frame_angles and loading_similarity give NaN for an unloaded sector. A rank-one block
  reaches the anisotropy maximum sqrt(1 - 1/3).
- Readers. A 3-epoch toy run (phi id, bias, B = 2):
  - `toy_encoders` reproduces the forward pass's H for each member;
  - `load_toy_run` reads it back;
  - an L = 2 run, a linear_teacher run and a spatial-prior run are refused;
  - the run's shift equals prior_shift(cfg).

## Results

- Confirmation review: tests/test_toy_analysis.py, test_toy_task.py and test_net_bias.py
  give 106 passed. `ruff check` and `ruff format --check` on fct and tests: clean. The full suite
  is left to the merge.
- Round 0 full suite, serial, at 421bb5e (tmp/full.log): 4085 passed, 16 warnings in 1656.51s.

Exploratory runs, not committed and not a results note:
- Setup: dims (2, 2), radii (1, 0.5), N = 32, B = 3, P = 1000, phi id, bias, neg_lambda 1,
  Adam lr 1e-2, 8000 epochs.
- rate_lambda 1e-3, weight_lambda 1e-6 (weak penalties):
  - ratios (1.039 +- 0.008, 0.990 +- 0.002): the smaller-support sector gets about 1.9 times
    the weight, against 2.0 predicted;
  - off-block mass 0.029 +- 0.008, anisotropy 0.06 and 0.05, non-negative fraction 0.979;
  - mixing summary 0.16 +- 0.02: neurons still mix sectors, though Q is nearly
    block-diagonal;
  - similarities between seeds (kappa 10): 0.58-0.77 in sector 0 and 0.57-0.84 in sector 1,
    well below 1, so the arrangements differ (there is no null value yet; see Open).
  - with the effective support (round 1): a_eff = (0.987, 0.493) against the radii
    (0.9997, 0.4999). The ratios move by under 0.001, to (1.040, 0.990), because d = 2 at
    P = 1000 is where the effect is smallest (about 1%; about 11% at d = 6). The shift is
    4e-6 (fraction 1.3e-5), negligible. No neuron is silent, so the non-negative fraction
    stays 0.979. The negativity is small: the lowest rate is about -0.01, and the mean
    negative part is 0.1% of the mean |rate|. The trained biases are about 0.84 b* and
    0.89 b^emp (medians): the soft penalty settles below the bias that full positivity
    needs.
  - network support: a_net = (0.985, 0.495), (0.985, 0.493) and (0.988, 0.491) for the three
    members, against a_eff = (0.987, 0.493). They agree within 0.5%, so at d = 2 and
    P = 1000 there is no sign that the sample pins the arrangement.
- rate_lambda 1e-2, weight_lambda 2e-4, 4000 epochs: the net drops the smaller sector
  (q^_1 ~ 1e-3, mse 0.09). toy.tex assumes exact decoding, so T5 must pick a regime where
  the fit binds.

## Open

- Mixing stays at about 0.16 in the exploratory run, while the off-block mass is about 0.03.
  Mixed neurons whose cross terms cancel in Q (case (b)) are allowed by the soft constraints,
  and may need longer training or a stronger neg_lambda. T5 should report both measures.
- **For T5: the seed similarity needs a null before any claim is made.** 1 means identical
  arrangements, but how far below 1 "different" seeds sit depends on N and kappa. Use a
  split-half null (the similarity between two random halves of one member's neurons) or a
  bootstrap over neurons, and compare the between-seed similarity with it. Until then the
  numbers describe; they do not test symmetry breaking.
- **For T5: separate sample pinning from spontaneous symmetry breaking.** On one finite
  sample the directional support s_a(e) varies with e, so the sample itself can favour some
  arrangements. Train a control on fresh samples with the same S (`fct.tasks.resample` keeps
  S and M), and compare the seed similarity within one sample with the similarity across
  samples. Also read radii_eff_net against radii_eff.
- The shift and the effective support are exact for phi = id. For tanh and relu the rate
  term is not ||h||^2, so the prediction is approximate there.

## Merge (2026-12-04)
Review: fix first (finite-sample support, silent neurons, LOWs), a confirmation review (merge after test tightenings), round 2.
main (e7d99fb) was merged in. PM full suite at e8ba6f7: 4139 passed. Fast-forwarded to main. The T5 notes above
(the seed-similarity null, the fresh-sample same-S control, radii_eff_net) carry over to T5.
