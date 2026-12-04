"""The 'toy' task: z uniform in a ball per symmetry sector, rotated by a seeded orthogonal S,
x = z and y = z M^T with M of orthonormal columns. Ground truth: Sigma = S Lambda S^T with
lambda_a = a_a^2 / (d_a + 2) per coordinate of sector a."""

import itertools
import math

import pytest
import torch
from pydantic import ValidationError

from fct.config import Config, DataConfig
from fct.data import make_dataset, task_dims
from fct.tasks import latent_lattice_dataset, resample

CPU, F64 = torch.device("cpu"), torch.float64
DIMS, RADII = [1, 2, 3], [0.5, 1.0, 2.0]
K = sum(DIMS)
LAMBDAS = [a**2 / (d + 2) for d, a in zip(DIMS, RADII)]


def _cfg(**kw) -> DataConfig:
    fields = {
        "task": "toy",
        "P": 200_000,
        "D_in": K,
        "toy_sector_dims": DIMS,
        "toy_sector_radii": RADII,
        "seed": 0,
    }
    return DataConfig(**{**fields, **kw})


def _sector_slices(dims):
    edges = [0, *torch.tensor(dims).cumsum(0).tolist()]
    return [slice(a, b) for a, b in itertools.pairwise(edges)]


def _blocks(ds):
    """The (P, K) sector-basis latents, from the factors."""
    return torch.stack(list(ds.factors.values()), dim=1)


def test_sample_covariance_matches_sector_spectrum_within_mc_error():
    cfg = _cfg()
    ds = make_dataset(cfg, CPU, F64)
    zb = _blocks(ds)
    lam = torch.tensor(
        [lam for lam, d in zip(LAMBDAS, DIMS, strict=True) for _ in range(d)], dtype=F64
    )
    cov = zb.T @ zb / cfg.P  # the mean is 0, so E[zz^T] is the second moment
    # SE of entry (i, j) <= sqrt(3 lam_i lam_j / P): E z^4 / lam^2 = 3 (d+2)/(d+4) < 3 and
    # E z_i^2 z_j^2 <= lam_i lam_j. Five SE per entry, over K^2 entries.
    tol = 5 * torch.sqrt(3 * lam[:, None] * lam[None] / cfg.P)
    assert ((cov - torch.diag(lam)).abs() <= tol).all()
    assert torch.allclose(ds.extras["lambdas"], torch.tensor(LAMBDAS, dtype=F64))
    # Sigma = S Lambda S^T in the data basis
    S = ds.extras["S"]
    cov_x = ds.x.T @ ds.x / cfg.P
    tol_x = 5 * lam.max() * math.sqrt(3 / cfg.P) * K  # the rotation mixes K entries
    assert (cov_x - S @ torch.diag(lam) @ S.T).abs().max() <= tol_x


def test_samples_lie_in_the_support_and_radius_follows_the_uniform_ball_law():
    cfg = _cfg()
    zb = _blocks(make_dataset(cfg, CPU, F64))
    for sl, d, a in zip(_sector_slices(DIMS), DIMS, RADII, strict=True):
        r = zb[:, sl].norm(dim=1)
        assert (r <= a).all()
        # P(|z| <= r) = (r/a)^d, so u = (r/a)^d is uniform on [0, 1]; KS at about the 0.1% level.
        u = ((r / a) ** d).sort().values
        ecdf_hi = torch.arange(1, cfg.P + 1, dtype=F64) / cfg.P
        ecdf_lo = torch.arange(0, cfg.P, dtype=F64) / cfg.P
        ks = max((ecdf_hi - u).max(), (u - ecdf_lo).max())
        assert ks < 1.95 / math.sqrt(cfg.P)


def test_directions_are_isotropic_within_a_sector():
    zb = _blocks(make_dataset(_cfg(), CPU, F64))
    sl = _sector_slices(DIMS)[2]
    unit = zb[:, sl] / zb[:, sl].norm(dim=1, keepdim=True)
    d = DIMS[2]
    second = unit.T @ unit / unit.shape[0]  # E[u u^T] = I / d for isotropic directions
    # SE of an entry <= sqrt(E u_i^2 u_j^2 / P) <= sqrt(1 / (d P)); five SE
    tol = 5 * math.sqrt(1 / (d * unit.shape[0]))
    assert (second - torch.eye(d, dtype=F64) / d).abs().max() < tol


def test_S_orthogonal_M_orthonormal_and_x_y_exact():
    cfg = _cfg(P=500, toy_D_out=K + 3)
    ds = make_dataset(cfg, CPU, F64)
    S, M = ds.extras["S"], ds.extras["M"]
    eye = torch.eye(K, dtype=F64)
    assert S.shape == (K, K) and M.shape == (K + 3, K)
    assert torch.allclose(S.T @ S, eye, atol=1e-12) and torch.allclose(M.T @ M, eye, atol=1e-12)
    z = _blocks(ds) @ S.T
    assert torch.equal(ds.x, z)
    assert torch.allclose(ds.y, z @ M.T, atol=1e-14)
    assert task_dims(cfg) == (K, K + 3)


def test_sectors_are_not_coordinate_blocks():
    S = make_dataset(_cfg(P=10), CPU, F64).extras["S"]
    assert (S - torch.eye(K, dtype=F64)).abs().max() > 0.1


def test_extras_rebuild_the_sector_projectors():
    ds = make_dataset(_cfg(P=10), CPU, F64)
    S, P_a = ds.extras["S"], ds.extras["sector_projectors"]
    assert P_a.shape == (len(DIMS), K, K)
    for P, sl, d in zip(P_a, _sector_slices(DIMS), DIMS, strict=True):
        assert torch.allclose(P, S[:, sl] @ S[:, sl].T)
        assert torch.allclose(P @ P, P) and abs(torch.trace(P).item() - d) < 1e-9
    assert torch.allclose(P_a.sum(0), torch.eye(K, dtype=F64), atol=1e-12)
    assert ds.extras["sector_dims"].tolist() == DIMS
    assert ds.extras["sector_radii"].tolist() == RADII


def test_factors_are_sector_basis_latents_one_group_per_sector():
    ds = make_dataset(_cfg(P=10), CPU, F64)
    assert len(ds.factors) == K
    assert [len(g) for g in ds.groups.values()] == DIMS
    assert [n for g in ds.groups.values() for n in g] == list(ds.factors)


def test_draws_are_deterministic_per_seed_and_differ_across_seeds():
    a, b, c = (make_dataset(_cfg(P=50, seed=s), CPU, F64) for s in (1, 1, 2))
    assert torch.equal(a.x, b.x) and torch.equal(a.y, b.y)
    assert not torch.equal(a.x, c.x) and not torch.equal(a.extras["S"], c.extras["S"])
    assert not torch.equal(a.extras["M"], c.extras["M"])


def test_input_dim_is_fixed_and_output_below_K_is_refused():
    with pytest.raises(ValidationError, match="input dimension"):
        _cfg(D_in=K + 1)
    with pytest.raises(ValidationError, match="toy_D_out"):
        _cfg(toy_D_out=K - 1)
    with pytest.raises(ValidationError, match="same length"):
        _cfg(toy_sector_radii=[1.0])
    with pytest.raises(ValidationError):
        _cfg(toy_sector_radii=[1.0, 0.0, 1.0])
    assert task_dims(_cfg()) == (K, K)


def test_resample_keeps_S_and_M_and_stays_in_the_support():
    cfg = _cfg(P=300)
    ref = make_dataset(cfg, CPU, F64)
    new = resample(cfg, ref, 9, CPU, F64)
    assert new.extras is ref.extras
    assert torch.allclose(new.x, _blocks(new) @ ref.extras["S"].T)
    assert torch.allclose(new.y, new.x @ ref.extras["M"].T)
    assert not torch.equal(new.x, ref.x)
    for sl, a in zip(_sector_slices(DIMS), RADII, strict=True):
        assert (_blocks(new)[:, sl].norm(dim=1) <= a).all()


def test_latent_lattice_is_refused():
    cfg = _cfg(P=10)
    with pytest.raises(ValueError, match="linear_teacher"):
        latent_lattice_dataset(cfg, make_dataset(cfg, CPU, F64))


def test_toy_fields_enter_the_hash_off_default_only():
    # That default-valued toy fields leave every existing hash unchanged is guarded by the
    # preset pins (test_exp_hashes.py::test_a_preset_keeps_its_hashes).
    toy = Config(data=_cfg(P=10))
    other = Config(data=_cfg(P=10, toy_sector_radii=[0.5, 1.0, 3.0]))
    assert toy.section_hash("data") != other.section_hash("data")


def test_toy_refuses_center_and_empty_sectors():
    with pytest.raises(ValidationError, match="center"):
        _cfg(center=True)
    with pytest.raises(ValidationError, match="at least 1 item"):
        _cfg(toy_sector_dims=[], toy_sector_radii=[], D_in=1)


def test_resample_refuses_a_reference_of_another_toy_task():
    ref = make_dataset(_cfg(P=20), CPU, F64)
    other = _cfg(P=20, toy_sector_radii=[0.5, 1.0, 3.0])
    with pytest.raises(ValueError, match="does not match"):
        resample(other, ref, 9, CPU, F64)


def test_toy_trains_end_to_end_with_phi_id(tmp_path):
    from fct.train import train_from_config

    cfg = Config(
        data=_cfg(P=64, toy_sector_dims=[2, 2], toy_sector_radii=[1.0, 0.5], D_in=4),
        net={"N": 8, "L": 1, "phi": "id"},
        train={"n_epochs": 5, "log_int": 1, "save_int": 5, "monitor_int": 0},
        dtype="float64",
        device="cpu",
    )
    ds = make_dataset(cfg.data, CPU, F64)
    _, history = train_from_config(cfg, ds, tmp_path, log=lambda _: None)
    assert all(math.isfinite(v) for v in history["loss"])


def test_resample_accepts_a_float32_reference_with_inexact_radii():
    # 0.3 is not representable in float32: the stored radii differ from the config's by rounding.
    cfg = _cfg(P=20, toy_sector_radii=[0.3, 1.0, 2.0])
    ref = make_dataset(cfg, CPU, torch.float32)
    new = resample(cfg, ref, 9, CPU, torch.float32)
    assert new.x.shape == ref.x.shape
