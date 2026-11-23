"""The exact linear mean-field solve with spatial kernels (`fct.linear_meanfield`, a
`LinearProblem` with `spatial`): any symmetric PSD hidden kernels K_l, general input and output
kernels K_in, K_out, all L, and the readout determinant term γ.

The references never come from the spectral code itself:
- the isotropic solve (`spatial=None`), which λ ≡ 1 and a scalar K_out must reproduce;
- `linear_theory.ansatz_free_kernel`, the master equation on a ring (L = 1, γ = 0);
- per-(data-mode, spatial-mode) scalar equations, solved here by scipy root-finding, when K_out's
  rotated targets and Φ0 share a basis;
- a dense NP × NP oracle: each layer is one Gaussian over its N × P pre-activations with prior
  K_l ⊗ Σ_l and tilt K_l ⊗ Ĉ_l + λ_r I, and the readout one Gaussian over D_out × P outputs with
  covariance K_out ⊗ C_L + α I; its kernels are contractions of the dense covariance, its tilts
  autograd derivatives of the dense log-determinants, and it is iterated to its own fixed point
  without any mode reduction;
- autograd stationarity of the spatial action, written with one slogdet per spatial mode.
"""

import dataclasses
import math
import warnings

import numpy as np
import pytest
import scipy.optimize
import torch

import fct.linear_meanfield as lin
import fct.linear_theory as lt
from tests.test_linear_theory import latent_dataset, orthonormal_columns, ring_config

F64 = {"device": "cpu", "dtype": torch.float64}
TIGHT = lin.IterationSettings(tol=1e-14, eta=1.0, eta_min=1e-6, max_sweeps=10_000)
PICARD = dataclasses.replace(TIGHT, tol=1e-12, accel="none")
CONSTANTS = {"prior_scale": 1.5, "g": 1.1, "alpha": 0.4, "rate_tilt": 0.2,
             "learning_prefactor": 0.5}  # fmt: skip


def seeded(seed: int) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(seed)


def gaussian(rows: int, cols: int, seed: int) -> torch.Tensor:
    return torch.randn(rows, cols, generator=seeded(seed), **F64)


def orthogonal(n: int, seed: int) -> torch.Tensor:
    return torch.linalg.qr(gaussian(n, n, seed))[0]


def random_kernel(N: int, seed: int, zeros: int = 0) -> torch.Tensor:
    """A symmetric PSD N × N kernel with no translation invariance: random eigenvectors and
    distinct eigenvalues in [0.2, 2.2], the first `zeros` of them set to zero (singular)."""
    lam = 0.2 + 2.0 * torch.rand(N, generator=seeded(seed), **F64)
    lam[:zeros] = 0.0
    U = orthogonal(N, seed + 1)
    return (U * lam) @ U.T


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).norm() / b.norm()).item()


def rel_per_layer(a: torch.Tensor, b: torch.Tensor) -> float:
    return (torch.linalg.matrix_norm(a - b) / torch.linalg.matrix_norm(b)).max().item()


def solve(prob: lin.LinearProblem, settings: lin.IterationSettings = TIGHT) -> lin.Point:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lin.PriorToWorkingPrecisionWarning)
        return lin.solve_linear(prob, settings)


def spatial_problem(X, Y, L, Ks, K_out, gamma, K_in=None, **constants) -> lin.LinearProblem:
    """The problem of a network with hidden kernels Ks (one N × N per layer), K_out and K_in."""
    spatial = lin.SpatialKernels(
        hidden=tuple(lin.Spectrum.of(torch.linalg.eigvalsh(K)) for K in Ks),
        output=lin.OutputKernel.of(K_out),
    )
    return lin.LinearProblem(
        Phi0=lin.input_kernel(X, K_in), Y=Y, L=L, gamma=gamma, spatial=spatial,
        **{**CONSTANTS, **constants},
    )  # fmt: skip


# ----------------------------------------------------------------------------- the interface
def test_a_spectrum_groups_equal_eigenvalues_and_weighs_them_by_multiplicity_over_n():
    spec = lin.Spectrum.of(torch.tensor([0.5, 2.0, 0.5, 1.0, 2.0, 0.5], **F64))
    assert spec.values.tolist() == [0.5, 1.0, 2.0]
    np.testing.assert_allclose(spec.weights.numpy(), [3 / 6, 1 / 6, 2 / 6])


def test_a_spectrum_drops_zero_and_round_off_eigenvalues_but_keeps_their_share_of_n():
    """A zero mode adds nothing to any of the equations, but it still counts in 1/N. Round-off
    of a zero (|λ| ≤ SPECTRUM_RTOL λ_max) is dropped on both sides of zero."""
    spec = lin.Spectrum.of(torch.tensor([1.0, 0.0, -1e-17, 3e-13, 3.0, 4e-12], **F64))
    assert spec.values.tolist() == [4e-12, 1.0, 3.0]
    np.testing.assert_allclose(spec.weights.numpy(), [1 / 6, 1 / 6, 1 / 6])


def test_the_round_off_zeros_of_a_smooth_kernel_are_not_kept_as_modes():
    """A smooth PSD kernel, whose spectrum falls below eps λ_max after a dozen modes: eigh
    returns the rest as round-off of both signs, and every one of them is dropped (kept as
    positive modes they would only enlarge the batch)."""
    N = 256
    lam_true = torch.exp(-0.5 * torch.arange(N, **F64))  # 1 down to 1e-55
    U = orthogonal(N, 150)
    lam = torch.linalg.eigvalsh((U * lam_true) @ U.T)
    assert (lam < 0).any() and (lam[lam.abs() < 1e-15] > 0).any()  # round-off on both sides
    spec = lin.Spectrum.of(lam)
    kept = lam > lin.SPECTRUM_RTOL * lam.max()
    assert spec.values.numel() == int(kept.sum()) < 60
    np.testing.assert_allclose(spec.weights.numpy(), 1 / N)


@pytest.mark.parametrize(
    ("values", "message"),
    [([1.0, -0.1], "negative"), ([0.0, 0.0], "no positive"), ([1.0, float("nan")], "finite")],
)
def test_a_spectrum_refuses_what_is_not_a_psd_kernel(values, message):
    with pytest.raises(ValueError, match=message):
        lin.Spectrum.of(torch.tensor(values, **F64))


@pytest.mark.parametrize(
    ("values", "weights", "message"),
    [([1.0, 0.0], [0.5, 0.5], "positive"), ([1.0], [1.5], "sum"), ([1.0, 2.0], [1.0], "1-D"),
     ([float("inf")], [1.0], "finite")],
)  # fmt: skip
def test_a_spectrum_built_directly_is_validated_too(values, weights, message):
    with pytest.raises(ValueError, match=message):
        lin.Spectrum(torch.tensor(values, **F64), torch.tensor(weights, **F64))


def test_an_output_kernel_built_directly_is_validated_too():
    with pytest.raises(ValueError, match="non-negative"):
        lin.OutputKernel(torch.tensor([1.0, -1.0], **F64), torch.eye(2, **F64))
    with pytest.raises(ValueError, match="orthonormal"):
        lin.OutputKernel(torch.ones(2, **F64), torch.ones(2, 2, **F64))
    with pytest.raises(ValueError, match="expected"):
        lin.OutputKernel(torch.ones(2, **F64), torch.eye(3, **F64))


def test_the_output_kernel_refuses_an_asymmetric_or_indefinite_matrix():
    with pytest.raises(ValueError, match="symmetric"):
        lin.OutputKernel.of(torch.tensor([[1.0, 0.2], [0.0, 1.0]], **F64))
    with pytest.raises(ValueError, match="negative"):
        lin.OutputKernel.of(torch.tensor([[1.0, 0.0], [0.0, -0.5]], **F64))


def test_the_problem_refuses_spectra_that_do_not_match_its_layers_or_outputs():
    X, Y = gaussian(5, 4, 1), gaussian(5, 2, 2)
    K = random_kernel(6, 3)
    with pytest.raises(ValueError, match="one spectrum per hidden layer"):
        spatial_problem(X, Y, 2, [K], torch.eye(2, **F64), 0.1)
    with pytest.raises(ValueError, match="D_out"):
        spatial_problem(X, Y, 1, [K], torch.eye(3, **F64), 0.1)


def test_the_input_kernel_is_x_k_in_x_t_over_d_in():
    X, K_in = gaussian(5, 4, 1), random_kernel(4, 7)
    torch.testing.assert_close(lin.input_kernel(X, K_in), X @ K_in @ X.T / 4, rtol=0, atol=1e-15)
    torch.testing.assert_close(lin.input_kernel(X), X @ X.T / 4, rtol=0, atol=0)


def test_the_input_kernel_refuses_an_asymmetric_or_indefinite_k_in():
    X = gaussian(5, 2, 1)
    with pytest.raises(ValueError, match="input kernel: not symmetric"):
        lin.input_kernel(X, torch.tensor([[1.0, 0.3], [0.0, 1.0]], **F64))
    with pytest.raises(ValueError, match="input kernel: negative"):
        lin.input_kernel(X, torch.tensor([[1.0, 0.0], [0.0, -0.2]], **F64))


def test_the_problem_refuses_spectra_of_another_dtype():
    X, Y = gaussian(5, 4, 1), gaussian(5, 2, 2)
    spec = lin.Spectrum(torch.ones(1, dtype=torch.float32), torch.ones(1, dtype=torch.float32))
    spatial = lin.SpatialKernels((spec,), lin.OutputKernel.of(torch.eye(2, **F64)))
    with pytest.raises(ValueError, match="layer 0 is torch.float32"):
        lin.LinearProblem(Phi0=lin.input_kernel(X), Y=Y, L=1, gamma=0.1, spatial=spatial,
                          **CONSTANTS)  # fmt: skip


# ----------------------------------------------------------------------------- λ ≡ 1
@pytest.mark.parametrize("L", [1, 2, 3])
def test_unit_hidden_spectra_and_a_unit_output_kernel_are_the_isotropic_solve(L):
    """K_l = I and K_out = I (in a rotated output basis): the same saddle point as `spatial=None`,
    kernels and full tilts (null blocks included: D_in < P)."""
    X, Y = gaussian(7, 4, 10 + L), 0.6 * gaussian(7, 3, 20 + L)
    iso = lin.LinearProblem(Phi0=lin.input_kernel(X), Y=Y, L=L, gamma=0.3, **CONSTANTS)
    U_out = orthogonal(3, 30)
    spat = spatial_problem(X, Y, L, [torch.eye(9, **F64)] * L, U_out @ U_out.T, 0.3)
    a, b = solve(iso), solve(spat)
    assert rel_per_layer(b.Phi, a.Phi) < 1e-12
    assert rel_per_layer(b.Phi_hat_new, a.Phi_hat_new) < 1e-12


@pytest.mark.parametrize("L", [1, 3])
def test_a_scalar_output_kernel_k_is_the_isotropic_solve_at_alpha_over_k_and_c_over_k(L):
    """K_out = k I scales the readout covariance: (c_K) is (c) with α → α/k, c → c/k."""
    k = 2.5
    X, Y = gaussian(6, 6, 40 + L), 0.6 * gaussian(6, 2, 50 + L)
    iso = lin.LinearProblem(
        Phi0=lin.input_kernel(X), Y=Y, L=L, gamma=0.3,
        **{**CONSTANTS, "alpha": CONSTANTS["alpha"] / k,
           "learning_prefactor": CONSTANTS["learning_prefactor"] / k},
    )  # fmt: skip
    spat = spatial_problem(X, Y, L, [torch.eye(5, **F64)] * L, k * torch.eye(2, **F64), 0.3)
    assert rel_per_layer(solve(spat).Phi, solve(iso).Phi) < 1e-12


# ----------------------------------------------------------------------------- the ring
def test_l1_without_the_determinant_term_on_a_ring_is_the_ansatz_free_master_equation():
    """eq:master of linear_without_ansatz.tex (`ansatz_free_kernel`, σ = 0) with a skewed teacher,
    so XXᵀ and YYᵀ do not commute. The dictionary: A = (k0/m)XXᵀ is s0 Φ0 with s0 = 1 and
    K_in = k0 I; the rate r is λ_r; K_out = k1 I with c = 1/2 makes B = -Ĉ = Ct⁻¹YYᵀCt⁻¹/k1 with
    Ct = C + (α/k1) I, so α = δ k1; and C~ = C + δ I."""
    N, P, m, K_lat = 16, 8, 6, 3
    cfg = ring_config(N, 2.0, P, m, K_lat, beta=4.0, r=0.3, k0=0.8, k1=1.4)
    rng = np.random.default_rng(5)
    W_Y = orthonormal_columns(rng, m, K_lat) @ np.diag([1.0, 0.6, 0.3])
    ds = latent_dataset(rng.uniform(0, 1, (P, K_lat)), orthonormal_columns(rng, m, K_lat), W_Y)
    net = lt.network_parameters(cfg, ds)
    X, Y = torch.as_tensor(ds.x, **F64), torch.as_tensor(ds.y, **F64)
    spatial = lin.SpatialKernels(
        hidden=(lin.Spectrum.of(torch.as_tensor(net.lam, **F64)),),
        output=lin.OutputKernel.of(net.k1 * torch.eye(net.n, **F64)),
    )
    prob = lin.LinearProblem(
        Phi0=lin.input_kernel(X, net.k0 * torch.eye(m, **F64)), Y=Y, L=1, prior_scale=1.0,
        g=1.0, alpha=net.delta * net.k1, rate_tilt=net.r, learning_prefactor=0.5, gamma=0.0,
        spatial=spatial,
    )  # fmt: skip
    C = solve(prob).Phi[0]
    C_tilde = torch.as_tensor(lt.ansatz_free_kernel(cfg, ds), **F64)
    assert rel(C + net.delta * torch.eye(P, **F64), C_tilde) < 1e-10


# ----------------------------------------------------------------------------- the scalar oracle
def mode_equations(v, x, y_o, mu, specs, L, s0, s, alpha, c, lam_r, gamma):
    """(a_K), (b_K), (c_K) for one data mode, unknowns v = (c_1..c_L, ĉ_1..ĉ_L), with x the
    mode's eigenvalue of Φ0, y_o its target amplitude in each output eigendirection, μ_o the
    output eigenvalues and specs[l] = (λ_q of layer l, all N of them)."""
    cs, chs = v[:L], v[L:]
    out = []
    for l in range(L):
        sigma = s0 * x if l == 0 else s * cs[l - 1]
        lq = specs[l]
        t = lq * chs[l] + lam_r
        out.append(cs[l] - np.mean(lq**2 * sigma / (1 + lq * sigma * t)))
    for l in range(L - 1):
        lq = specs[l + 1]
        t = lq * chs[l + 1] + lam_r
        out.append(chs[l] - np.mean(s * lq * t / (1 + t * lq * s * cs[l])))
    a = 1.0 / (alpha + mu * cs[L - 1])
    out.append(chs[L - 1] - np.sum(mu * (-2 * c * a**2 * y_o**2 + gamma / mu.size * a)))
    return np.array(out)


def mode_oracle(x, y_o, mu, specs, L, s0, s, alpha, c, lam_r, gamma, steps=20):
    """The saddle point of one data mode, by continuation from the prior (y = 0, γ = 0, λ_r = 0,
    where ĉ = 0 and c_l is explicit) to the problem, each step a scipy root from the last."""
    v = np.zeros(2 * L)
    for l in range(L):
        sigma = s0 * x if l == 0 else s * v[l - 1]
        v[l] = np.mean(specs[l] ** 2 * sigma)
    for t in np.linspace(0, 1, steps + 1)[1:]:
        args = (x, math.sqrt(t) * y_o, mu, specs, L, s0, s, alpha, c, t * lam_r, t * gamma)
        v = scipy.optimize.root(mode_equations, v, args=args, method="hybr", tol=1e-15).x
    args = (x, y_o, mu, specs, L, s0, s, alpha, c, lam_r, gamma)
    assert np.abs(mode_equations(v, *args)).max() < 1e-13
    return v[:L], v[L:]


@pytest.mark.parametrize("L", [1, 2, 3])
def test_shared_bases_decouple_into_the_per_data_and_spatial_mode_scalar_equations(L):
    """Φ0 = U diag(x) Uᵀ (one zero x, so a null block) and targets whose rotation Y U_out puts
    output o on data mode o alone: every data mode solves its own 2L scalar equations, sums over
    the spatial modes of each layer (repeated eigenvalues included) and over the outputs."""
    P, D_out, N, gamma = 6, 3, 8, 0.4
    U = orthogonal(P, 60)
    x = np.array([2.0, 1.2, 0.7, 0.0, 0.4, 1.6])
    y = np.array([0.9, -0.5, 0.6])
    mu = np.array([0.5, 1.3, 2.0])
    U_out = orthogonal(D_out, 61)
    Y = (U[:, :D_out] * torch.tensor(y, **F64)) @ U_out.T  # Y U_out = U[:, :3] diag(y)
    specs = [np.r_[np.full(3, 0.6), 0.3 + 1.7 * np.random.default_rng(62 + l).random(N - 3)]
             for l in range(L)]  # fmt: skip
    spatial = lin.SpatialKernels(
        hidden=tuple(lin.Spectrum.of(torch.tensor(q, **F64)) for q in specs),
        output=lin.OutputKernel.of((U_out * torch.tensor(mu, **F64)) @ U_out.T),
    )
    prob = lin.LinearProblem(
        Phi0=(U * torch.tensor(x, **F64)) @ U.T,
        Y=Y,
        L=L,
        gamma=gamma,
        spatial=spatial,
        **CONSTANTS,
    )
    point = solve(prob)
    s = prob.s
    expected_C, expected_G = np.zeros((L, P)), np.zeros((L, P))
    for p in range(P):
        y_o = np.array([y[p] if o == p else 0.0 for o in range(D_out)])
        if x[p] > 0:
            cs, chs = mode_oracle(x[p], y_o, mu, specs, L, prob.prior_scale, s, prob.alpha,
                                  prob.learning_prefactor, prob.rate_tilt, gamma)  # fmt: skip
        else:  # no prior variance: c = 0, and the tilts are (b_K), (c_K) at c = 0
            cs, chs = np.zeros(L), np.zeros(L)
            chs[-1] = np.sum(mu * (-2 * prob.learning_prefactor * y_o**2 / prob.alpha**2
                                   + gamma / D_out / prob.alpha))  # fmt: skip
            for l in reversed(range(L - 1)):
                chs[l] = np.mean(s * specs[l + 1] * (specs[l + 1] * chs[l + 1] + prob.rate_tilt))
        expected_C[:, p], expected_G[:, p] = cs, chs
    C = torch.stack([U.T @ point.Phi[l] @ U for l in range(L)])
    G = torch.stack([U.T @ point.Phi_hat_new[l] @ U for l in range(L)])
    assert rel_per_layer(C, torch.diag_embed(torch.tensor(expected_C, **F64))) < 1e-12
    assert rel_per_layer(G, torch.diag_embed(torch.tensor(expected_G, **F64))) < 1e-12


# ----------------------------------------------------------------------------- the dense oracle
def psd_sqrt(M: torch.Tensor) -> torch.Tensor:
    w, V = torch.linalg.eigh(0.5 * (M + M.T))
    return (V * w.clamp(min=0).sqrt()) @ V.T


def dense_covariance(K, Sigma, Chat, rate):
    """The covariance (NP × NP, site-major) of a layer with prior K ⊗ Σ and tilt K ⊗ Ĉ + λ_r I."""
    S = psd_sqrt(torch.kron(K, Sigma))
    M = (
        torch.eye(S.shape[0], **F64)
        + S @ (torch.kron(K, Chat) + rate * torch.eye(S.shape[0], **F64)) @ S
    )
    assert torch.linalg.eigvalsh(M).min() > 0, "the dense layer is not normalisable"
    return S @ torch.linalg.solve(M, S)


def dense_forward(prob, Ks, Chat):
    """C_l = (1/N) Σ_ij K_ij ⟨h_i h_jᵀ⟩, Φ_l = (1/N) Σ_i ⟨h_i h_iᵀ⟩ and the covariance of each layer."""
    C, Phi, Cov = [], [], []
    P = prob.Phi0.shape[0]
    for l, K in enumerate(Ks):
        N = K.shape[0]
        Sigma = prob.prior_scale * prob.Phi0 if l == 0 else prob.s * C[l - 1]
        cov = dense_covariance(K, Sigma, Chat[l], prob.rate_tilt).reshape(N, P, N, P)
        C.append(torch.einsum("ij,iajb->ab", K, cov) / N)
        Phi.append(torch.einsum("iaib->ab", cov) / N)
        Cov.append(cov)
    return torch.stack(C), torch.stack(Phi), Cov


def dense_tilts(prob, Ks, K_out, C):
    """Ĉ = 2 ∂/∂C of the dense terms: the readout c vec(Y)ᵀ(K_out ⊗ C_L + αI)⁻¹vec(Y)
    + (γ/2D_out) ln det(K_out ⊗ C_L + αI), and for l < L the next layer's
    (1/2N) ln det(I + (K ⊗ Ĉ_{l+1} + λ_r I)(K ⊗ s C_l))."""
    L, P, D_out = len(Ks), prob.Phi0.shape[0], K_out.shape[0]
    vecY = prob.Y.T.reshape(-1)

    def readout(C_L):
        M = torch.kron(K_out, C_L) + prob.alpha * torch.eye(D_out * P, **F64)
        data = prob.learning_prefactor * vecY @ torch.linalg.solve(M, vecY)
        return data + prob.gamma / (2 * D_out) * torch.linalg.slogdet(M)[1]

    def next_layer(C_l, K, Chat_next):
        NP = K.shape[0] * P
        T = torch.kron(K, Chat_next) + prob.rate_tilt * torch.eye(NP, **F64)
        sign, logdet = torch.linalg.slogdet(torch.eye(NP, **F64) + T @ torch.kron(K, prob.s * C_l))
        assert sign > 0
        return logdet / (2 * K.shape[0])

    def tilt(f, C_l, *args):
        C_l = C_l.detach().clone().requires_grad_(True)
        (grad,) = torch.autograd.grad(f(C_l, *args), C_l)
        return grad + grad.T  # 2 sym(∂f/∂C)

    out = [tilt(readout, C[-1])]
    for l in reversed(range(L - 1)):
        out.insert(0, tilt(next_layer, C[l], Ks[l + 1], out[0]))
    return torch.stack(out)


def dense_saddle(prob, Ks, K_out, eta=0.5, tol=1e-14, max_sweeps=5000):
    """The dense equations' fixed point by damped Picard iteration from Ĉ = 0."""
    L, P = len(Ks), prob.Phi0.shape[0]
    Chat = torch.zeros(L, P, P, **F64)
    for _ in range(max_sweeps):
        C, _, _ = dense_forward(prob, Ks, Chat)
        G = dense_tilts(prob, Ks, K_out, C)
        if (G - Chat).norm() <= tol * G.norm():
            return C, G
        Chat = (1 - eta) * Chat + eta * G
    raise AssertionError(f"the dense oracle did not converge: {(G - Chat).norm() / G.norm():.3g}")


@pytest.mark.parametrize("L", [1, 2])
def test_a_random_embedding_with_general_input_and_output_kernels_is_the_dense_gaussian(L):
    """N = 5, P = 4 with D_in = 3 < P (null blocks), non-circulant K_l different in every layer,
    a general K_in and K_out: the solve's kernels C, plain kernels Φ, per-mode blocks and full
    tilts (null blocks too) against the dense NP × NP Gaussian iterated to its own fixed point.
    K_1 has two zero eigenvalues: those modes carry nothing and are not in its spectrum."""
    N, P, D_in, D_out = 5, 4, 3, 2
    Ks = [random_kernel(N, 70 + 3 * l, zeros=2 if l == 0 else 0) for l in range(L)]
    K_out = random_kernel(D_out, 80)
    X, Y = gaussian(P, D_in, 81), 0.5 * gaussian(P, D_out, 82)
    prob = spatial_problem(X, Y, L, Ks, K_out, gamma=0.4, K_in=random_kernel(D_in, 83))
    point = solve(prob)
    sol = lin.spatial_solution(prob, point)
    C, G = dense_saddle(prob, Ks, K_out)
    _, Phi, Cov = dense_forward(prob, Ks, G)
    assert rel_per_layer(point.Phi, C) < 1e-10
    assert rel_per_layer(sol.C, C) < 1e-10
    assert rel_per_layer(sol.C, point.Phi) < 1e-13  # the moments path and the hot path agree
    assert rel_per_layer(sol.Phi, Phi) < 1e-10
    assert rel_per_layer(point.Phi_hat_new, G) < 1e-10
    for l in range(L):
        lam, U = torch.linalg.eigh(Ks[l])  # distinct, ascending, as the spectrum's values
        nonzero = lam > 1e-12 * lam.max()
        modes = sol.modes[l]
        assert modes.values.numel() == (N - 2 if l == 0 else N)
        torch.testing.assert_close(modes.values, lam[nonzero], rtol=1e-13, atol=0)
        dense_modes = torch.einsum("iq,iajb,jq->qab", U[:, nonzero], Cov[l], U[:, nonzero])
        lifted = sol.V_r @ modes.blocks @ sol.V_r.T
        assert rel(lifted, dense_modes) < 1e-10


# ----------------------------------------------------------------------------- the action
def spatial_action(C, Chat, Phi0, Y, prob, lams, mu, U_out):
    """S = -½ Σ_l Tr C_l Ĉ_l + c Σ_o ỹ_oᵀ(αI + μ_o C_L)⁻¹ỹ_o + (γ/2D_out) Σ_o ln det(αI + μ_o C_L)
    + (1/2N) Σ_l Σ_q ln det(I + (λ_q Ĉ_l + λ_r I) λ_q Σ_l), ỹ = Y U_out, one slogdet per mode."""
    P = Phi0.shape[0]
    eye = torch.eye(P, **F64)
    Yt = Y @ U_out
    S = 0.0
    for o in range(mu.numel()):
        M = prob.alpha * eye + mu[o] * C[-1]
        S = S + prob.learning_prefactor * Yt[:, o] @ torch.linalg.solve(M, Yt[:, o])
        S = S + prob.gamma / (2 * mu.numel()) * torch.linalg.slogdet(M)[1]
    for l in range(len(C)):
        Sigma = prob.prior_scale * Phi0 if l == 0 else prob.s * C[l - 1]
        S = S - 0.5 * torch.trace(C[l] @ Chat[l])
        for lam in lams[l]:
            sign, logdet = torch.linalg.slogdet(
                eye + (lam * Chat[l] + prob.rate_tilt * eye) @ (lam * Sigma)
            )
            assert sign > 0
            S = S + logdet / (2 * len(lams[l]))
    return S


@pytest.mark.parametrize(("L", "D_in"), [(1, 6), (2, 6), (3, 6), (2, 3)])
def test_the_spatial_action_is_stationary_at_the_returned_point(L, D_in):
    """In the eigenbasis of Φ0, whose null blocks of C are round-off and zeroed (D_in < P), as in
    tests/test_linear_meanfield.py: the gradients in C and Ĉ vanish, null blocks included."""
    P, N, D_out = 6, 7, 3
    Ks = [random_kernel(N, 90 + 3 * l) for l in range(L)]
    K_out = random_kernel(D_out, 99)
    X, Y = gaussian(P, D_in, 100 + L), 0.5 * gaussian(P, D_out, 110 + L)
    prob = spatial_problem(X, Y, L, Ks, K_out, gamma=0.5)
    point = solve(prob)
    w, V = torch.linalg.eigh(prob.Phi0)
    keep = (w > 1e-12 * w.max()).to(torch.float64)
    mask = keep[:, None] * keep[None, :]
    C = [((V.T @ point.Phi[l] @ V) * mask).requires_grad_(True) for l in range(L)]
    Chat = [(V.T @ point.Phi_hat_new[l] @ V).requires_grad_(True) for l in range(L)]
    mu, U_out = torch.linalg.eigh(K_out)
    lams = [torch.linalg.eigvalsh(K) for K in Ks]
    S = spatial_action(C, Chat, torch.diag(w * keep), V.T @ Y, prob, lams, mu, U_out)
    grads = torch.autograd.grad(S, [*C, *Chat])
    for l in range(L):
        assert grads[L + l].norm() / point.Phi[l].norm() < 1e-10, l
        assert grads[l].norm() / point.Phi_hat_new[l].norm() < 1e-10, l
    assert point.Phi_hat_new[-1].norm() * point.Phi[-1].diagonal().mean() > 0.1  # not trivial


# ----------------------------------------------------------------------------- normalisability
def test_a_tilt_that_is_normalisable_on_average_but_not_in_the_top_mode_is_refused():
    """Per mode: 1 + λ σ(λ ĉ + λ_r) for ĉ < 0 fails first at the largest λ."""
    prob = spatial_problem(
        gaussian(3, 3, 1), gaussian(3, 1, 2), 1, [torch.diag(torch.tensor([0.5, 1.0, 4.0], **F64))],
        torch.eye(1, **F64), 0.0, rate_tilt=0.0,
    )  # fmt: skip
    sigma_max = (prob.prior_scale * torch.linalg.eigvalsh(prob.Phi0)).max().item()
    chat = -1.5 / (16.0 * sigma_max)  # 1 + 16 σ ĉ = -0.5 at λ = 4, positive at λ ≤ 1
    with pytest.raises(lin.NotNormalisable) as err:
        lin.kernels(prob, chat * torch.eye(3, **F64)[None])
    assert err.value.layer == 0 and err.value.margin == pytest.approx(-0.5, rel=1e-10)
    lin.kernels(prob, chat / 4 * torch.eye(3, **F64)[None])  # every mode normalisable


# ----------------------------------------------------------------------------- the iteration
def deep_problem(Y_scale=0.6, **constants):
    P, N = 7, 6
    Ks = [random_kernel(N, 120 + 3 * l) for l in range(3)]
    X, Y = gaussian(P, 4, 130), Y_scale * gaussian(P, 2, 131)
    return spatial_problem(X, Y, 3, Ks, random_kernel(2, 132), 0.5, **constants)


def test_anderson_and_the_damped_iteration_reach_the_same_spatial_saddle_point():
    prob = deep_problem()
    fast, slow = solve(prob, dataclasses.replace(PICARD, accel="anderson")), solve(prob, PICARD)
    assert rel_per_layer(fast.Phi, slow.Phi) < 1e-9
    assert rel_per_layer(fast.Phi_hat_new, slow.Phi_hat_new) < 1e-9


@pytest.mark.parametrize("accel", ["anderson", "none"])
def test_the_reference_solve_and_the_learned_part_work_on_a_spatial_problem(accel):
    settings = dataclasses.replace(PICARD, accel=accel)
    prob = deep_problem()
    reference = lin.reference_saddle(prob, settings)
    assert reference.Phi is not None and np.isfinite(reference.error)
    zero = solve(dataclasses.replace(prob, Y=torch.zeros_like(prob.Y)), settings)
    assert rel_per_layer(reference.Phi, zero.Phi) < 1e-9
    seen = []
    point = lin.solve_linear(prob, settings, lambda _k, sweep: seen.append(sweep), reference)
    last = seen[-1]
    assert last.prior_converged and last.learned_resolved.all()
    learned = torch.linalg.matrix_norm(point.Phi - reference.Phi) / torch.linalg.matrix_norm(
        point.Phi
    )
    np.testing.assert_allclose(last.learned, learned.numpy(), rtol=1e-12)
    assert np.isfinite(last.error_estimate) and lin.solver_error(last) < 1e-9
    assert last.s_det > 0  # γ > 0 and C_L ≻ 0 on its range


def test_without_targets_a_spatial_solve_warns_that_nothing_was_learned():
    prob = deep_problem(Y_scale=0.0)
    with pytest.warns(lin.PriorToWorkingPrecisionWarning):
        lin.solve_linear(prob, PICARD)


def test_the_determinant_term_sums_over_the_output_modes():
    """s_det = (γ/2D_out) Σ_o ln det(I + μ_o C_L/α), the history's readout term."""
    prob = deep_problem()
    seen = []
    point = lin.solve_linear(prob, PICARD, lambda _k, sweep: seen.append(sweep))
    mu = prob.spatial.output.eigvals
    expected = (
        sum(
            torch.linalg.slogdet(torch.eye(7, **F64) + m * point.Phi[-1] / prob.alpha)[1]
            for m in mu
        )
        * prob.gamma
        / (2 * mu.numel())
    )
    assert seen[-1].s_det == pytest.approx(expected.item(), rel=1e-12)


def test_the_spatial_solution_of_an_isotropic_problem_has_equal_weighted_and_plain_kernels():
    X, Y = gaussian(5, 3, 140), 0.5 * gaussian(5, 2, 141)
    prob = lin.LinearProblem(Phi0=lin.input_kernel(X), Y=Y, L=2, gamma=0.2, **CONSTANTS)
    point = solve(prob)
    sol = lin.spatial_solution(prob, point)
    assert rel_per_layer(sol.C, point.Phi) < 1e-13 and rel_per_layer(sol.Phi, point.Phi) < 1e-13
    assert sol.modes[0].values.tolist() == [1.0] and sol.modes[0].blocks.shape == (1, 3, 3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_an_isotropic_spatial_solution_on_cuda_stays_there_and_cpu_spectra_are_refused():
    """The unit spectrum `spatial_solution` builds for an isotropic problem is on the problem's
    device, and spectra on another device are refused at the boundary."""
    cuda = {"device": "cuda", "dtype": torch.float64}
    X, Y = gaussian(5, 3, 140).to(**cuda), 0.5 * gaussian(5, 2, 141).to(**cuda)
    prob = lin.LinearProblem(Phi0=lin.input_kernel(X), Y=Y, L=2, gamma=0.2, **CONSTANTS)
    sol = lin.spatial_solution(prob, solve(prob))
    assert sol.C.device.type == "cuda" and sol.modes[0].blocks.device.type == "cuda"
    cpu_spec = lin.Spectrum(torch.ones(1, **F64), torch.ones(1, **F64))
    spatial = lin.SpatialKernels((cpu_spec,) * 2, lin.OutputKernel.of(torch.eye(2, **F64)))
    with pytest.raises(ValueError, match="on cpu, but Phi0"):
        dataclasses.replace(prob, spatial=spatial)


# ----------------------------------------------------------------------------- wide spectra
def wide_problem():
    """L = 1 with the shared bases of the scalar-oracle test and a spectrum log-spaced over six
    decades, [1e-6, 1] (ten more modes at the bottom), as a penalty-floored prior has."""
    P, D_out, N = 6, 3, 40
    U = orthogonal(P, 60)
    x = np.array([2.0, 1.2, 0.7, 0.0, 0.4, 1.6])
    y = np.array([0.9, -0.5, 0.6])
    mu = np.array([0.5, 1.3, 2.0])
    U_out = orthogonal(D_out, 61)
    Y = (U[:, :D_out] * torch.tensor(y, **F64)) @ U_out.T
    spec = np.r_[np.full(10, 1e-6), np.logspace(-6, 0, N - 10)]
    spatial = lin.SpatialKernels(
        hidden=(lin.Spectrum.of(torch.tensor(spec, **F64)),),
        output=lin.OutputKernel.of((U_out * torch.tensor(mu, **F64)) @ U_out.T),
    )
    prob = lin.LinearProblem(
        Phi0=(U * torch.tensor(x, **F64)) @ U.T,
        Y=Y,
        L=1,
        gamma=0.4,
        spatial=spatial,
        **CONSTANTS,
    )
    return prob, U, x, y, mu, spec


@pytest.mark.parametrize("accel", ["anderson", "none"])
def test_a_six_decade_spectrum_defeats_the_default_damping_loudly_and_a_small_one_converges(accel):
    """Pins a known limitation, not a wanted behaviour (docs/issues/spatial-mf-solver.md, Open):
    the saddle point exists and is normalisable (the oracle's smallest 1 + λσ(λĉ + λ_r) is about
    0.16), but from η = 1 the iteration keeps reaching tilts its top modes cannot carry and
    raises; η = 0.05 converges to the scalar oracle."""
    prob, U, x, y, mu, spec = wide_problem()
    settings = dataclasses.replace(TIGHT, tol=1e-12, accel=accel)
    with pytest.raises(lin.LinearIterationError, match="not normalisable"):
        solve(prob, settings)
    point = solve(prob, dataclasses.replace(settings, eta=0.05))
    constants = (prob.prior_scale, prob.s, prob.alpha, prob.learning_prefactor, prob.rate_tilt,
                 prob.gamma)  # fmt: skip
    expected = np.zeros(len(x))
    for p in np.flatnonzero(x > 0):
        y_o = np.array([y[p] if o == p else 0.0 for o in range(len(y))])
        expected[p] = mode_oracle(x[p], y_o, mu, [spec], 1, *constants)[0][0]
    C = U.T @ point.Phi[0] @ U
    assert rel(C, torch.diag(torch.tensor(expected, **F64))) < 1e-10
