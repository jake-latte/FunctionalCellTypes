"""Realised-teacher numbers quoted in latex/notes/large_data_saddle_point.tex (Section 6.2).

The note's tables use the limit Omega_X = Omega_Y = I / K, Sigma_z = E z z^T. This script
draws the teacher the `large_data` preset trains on (`fct.tasks.linear_teacher`, float32,
P = 2 N, D = N, K = 3 latents uniform on [0, a_k], a = (1, 0.7, 0.4)) and prints

1. at data seed 0 and each preset width: the train mse of the zero predictor and of the
   per-output training mean (measured on Y), the expected mse of a posterior sample
   (eq:saddle-Q and eq:mse with the realised Sigma_z, Omega_X, Omega_Y, beta = 10, lam = 1),
   and the realised threshold b_c of eq:bc;
2. the scatter of the realised b_c over 40 data seeds at each width, which must fall like
   D^{-1/2} (asserted loosely).

It needs torch and fct, unlike check_large_data_saddle_point.py, whose functions it reuses.
Run from the git root:
    <venv>/bin/python latex/notes/scripts/large_data_realised_teacher.py
with <venv> the repo's environment (.venv of the main checkout).
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # the git root, for fct
sys.path.insert(0, str(Path(__file__).resolve().parent))

import check_large_data_saddle_point as chk

from fct.config import DataConfig
from fct.tasks import linear_teacher

WIDTHS = chk.PRESET_WIDTHS
N_SEEDS = 40


def realised_teacher(N: int, seed: int):
    """Z (P, K) and Y (P, D) of the preset's dataset at width N, with the moments of eq:moments."""
    P = round(chk.PRESET_NU * N)
    cfg = DataConfig(
        task="linear_teacher",
        P=P,
        D_in=round(P / chk.PRESET_ALPHA),
        n_latents=len(WIDTHS),
        latent_min=[0.0] * len(WIDTHS),
        latent_max=list(WIDTHS),
        seed=seed,
    )
    data = linear_teacher(cfg, torch.device("cpu"), torch.float32)
    Z = np.stack([data.factors[f"z{k}"].double().numpy() for k in range(len(WIDTHS))], axis=1)
    W_X, W_Y = (data.extras[name].double().numpy() for name in ("W_X", "W_Y"))
    return data.y.double().numpy(), chk.latent_moments(Z, W_X, W_Y)


def threshold(lam, Sigma_z, Omega_X, Omega_Y):
    """b_c of eq:bc."""
    root = chk.sym_fun(Omega_X, np.sqrt)
    return lam / np.sqrt(np.linalg.eigvalsh(root @ Sigma_z @ Omega_Y @ Sigma_z @ root)[-1])


def seed_zero_row(N: int) -> dict:
    lam, beta = chk.PRESET_LAM, chk.PRESET_BETA
    Y, (Sigma_z, Omega_X, Omega_Y) = realised_teacher(N, seed=0)
    D = Y.shape[1]
    Q = chk.solve_saddle(N, D, beta, lam, Sigma_z, Omega_X, Omega_Y, Omega_X / lam)
    return {
        "N": N,
        "zero": np.mean(Y**2),
        "mean": np.mean((Y - Y.mean(axis=0)) ** 2),
        "sample": chk.mse_formula(Q, lam * D / beta, lam, N, Sigma_z, Omega_Y)[1],
        "b_c": threshold(lam, Sigma_z, Omega_X, Omega_Y),
    }


def threshold_scatter(N: int) -> np.ndarray:
    return np.array(
        [threshold(chk.PRESET_LAM, *realised_teacher(N, seed)[1]) for seed in range(N_SEEDS)]
    )


def main():
    limit = chk.preset().b_k[0]
    print(
        "data seed 0, float32: train mse of a posterior sample (eq:mse at the saddle point), "
        "of the zero predictor, of the per-output training mean; b_c"
    )
    for N in chk.PRESET_NS:
        r = seed_zero_row(N)
        print(
            f"  N={N:>5}: sample {r['sample']:.3f}   zero {r['zero']:.3f}   mean {r['mean']:.3f}"
            f"   b_c {r['b_c']:.2f}"
        )
        assert r["mean"] < r["sample"] < r["zero"] * 1.05
    print(
        f"realised b_c over data seeds 0..{N_SEEDS - 1} (limit {limit:.2f}): sd / limit, min, max"
    )
    sds = []
    for N in chk.PRESET_NS:
        b = threshold_scatter(N)
        sds.append(b.std(ddof=1) / limit)
        print(f"  N={N:>5}: {100 * sds[-1]:5.1f}%   {b.min():.2f}   {b.max():.2f}")
    ratio = sds[0] / sds[-1]  # D^{-1/2} gives sqrt(1024 / 64) = 4
    print(f"sd(N=64) / sd(N=1024) = {ratio:.2f} (4 for a D^(-1/2) law)")
    assert 2.5 < ratio < 6.5


if __name__ == "__main__":
    main()
