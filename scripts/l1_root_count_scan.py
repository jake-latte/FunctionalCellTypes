"""How many saddle points does one data mode have at L = 1 in the shared basis? A brute-force
root count over a parameter grid; evidence (not a proof) that there is no fold at L = 1 there.

    uv run python scripts/l1_root_count_scan.py

At L = 1, when Φ0 and the rotated targets Y U_out share a basis, a data mode with prior variance
σ solves one scalar equation in its tilt ĉ on the normalisable interval (ĉ*, ∞), ĉ* where the
top spatial mode's 1 + λσ(λĉ + λ_r) vanishes: c(ĉ) from (a_K), then h(ĉ) = ĉ_readout(c(ĉ)) - ĉ
from (c_K) (docs/issues/spatial-mf-continuation.md). The script counts the sign changes of h on
a log grid of GRID_POINTS values of ĉ - ĉ* spanning 22 decades, for every combination of the
grid below, and prints the combinations without exactly one root, then the number scanned.

Its limits: the shared basis; one data mode with its target on one output (all μ_o = 1); a
spectrum of N - 1 random eigenvalues in [0, gap) (seed 0) under one isolated top mode λ = 1;
γ = D_out / N throughout; a finite grid, so roots closer than its spacing are not resolved.
Nothing is written to disk.
"""

import itertools

import numpy as np

GRID_POINTS = 40_000
LEARNING_PREFACTOR = 0.5  # c of the action at weight_lambda = 1
GRID = {
    "N": [16, 64, 256],
    "D_out": [4, 16, 64, 128],
    "y": [0.0, 0.1, 0.3, 1.0, 3.0, 10.0],
    "rate_tilt": [0.0, 0.3, 3.0],
    "beta": [0.1, 1.0, 10.0, 100.0, 1e4],
    "gap": [0.1, 0.5, 0.9],
    "sigma": [0.1, 1.0, 10.0, 100.0, 1000.0],
}


def spectrum(N: int, gap: float, seed: int = 0) -> np.ndarray:
    """N - 1 random eigenvalues in [0, gap) and one top eigenvalue 1."""
    lam = np.sort(np.random.default_rng(seed).random(N)) * gap
    lam[-1] = 1.0
    return lam


def count_roots(
    N: int, D_out: int, y: float, rate_tilt: float, beta: float, gap: float, sigma: float
) -> int:
    """The sign changes of h(ĉ) = ĉ_readout(c(ĉ)) - ĉ on the grid of ĉ in (ĉ*, ∞), with
    α = D_out / β (one data point, weight_lambda 1) and γ = D_out / N."""
    lam = spectrum(N, gap)[:, None]
    gamma, alpha = D_out / N, D_out / beta
    targets = np.zeros(D_out)[:, None]
    targets[0] = y
    c_star = -(1 + lam[-1, 0] * sigma * rate_tilt) / (lam[-1, 0] ** 2 * sigma)
    chat = c_star + abs(c_star) * np.logspace(-14, 8, GRID_POINTS)
    c = np.mean(lam**2 * sigma / (1 + lam * sigma * (lam * chat + rate_tilt)), axis=0)
    a = 1 / (alpha + c)  # every μ_o = 1
    readout = np.sum(-2 * LEARNING_PREFACTOR * a**2 * targets**2 + gamma / D_out * a, axis=0)
    h = readout - chat
    return int(np.count_nonzero(np.sign(h[1:]) != np.sign(h[:-1])))


def scan() -> tuple[int, list[tuple]]:
    """The number of combinations scanned (D_out ≤ N) and those without exactly one root."""
    combos = [
        combo
        for combo in itertools.product(*GRID.values())
        if combo[1] <= combo[0]  # D_out ≤ N
    ]
    odd = [(*combo, k) for combo in combos if (k := count_roots(*combo)) != 1]
    return len(combos), odd


def main() -> None:
    n, odd = scan()
    for row in odd:
        print("not one root:", dict(zip([*GRID, "roots"], row, strict=True)))
    print(f"{n} combinations scanned, {len(odd)} without exactly one root")


if __name__ == "__main__":
    main()
