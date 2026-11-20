"""Compare the `large_data` run with the exact finite-N theory (scripts/large_data_theory.py).

For every done setting of ROOT this reads the run's realised data (Z, W_X, W_Y, the held-out
latents), samples the exact posterior of the overlap Q for those data, and sets each observable
of the notebook against its theory value: the run's value is the mean over the B chains of each
chain's mean over its S samples, with the standard error over the B chains (the samples of a
chain are autocorrelated, the chains independent); z = (run - theory) / SE. It also

- averages each chain's predictions on the held-out set into the posterior-mean predictor
  and scores it against the baselines (`posterior_mean_mse`, debiased for the chains' noise);
- summarises the mixing measures of `fct.large_data_view.setting_mixing` (the notebook's
  arguments, so the same numbers) per width;
- draws the figures of docs/results/large_data_2026-11.md and the limit (N -> infinity) curves
  of the held-out error against beta for the preset's teacher.

Run from the git root (the observables and Phi caches in ROOT are written by the notebook, and
by this script on a miss, in SETTING/analysis/; the chain-mean predictions are cached in OUT):

    PYTHONPATH=. <venv>/bin/python scripts/large_data_compare.py ROOT --device cuda:0 \
        --out tmp/large_data_compare --fig-dir docs/results/figures
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import large_data_theory as th
from large_data_theory import chk

from fct import large_data_view as lv
from fct.config import sgld_step
from fct.model import readout_gain
from fct.train import load_samples, sample_net, train_hash

N_TEST = lv.ObservableSpec().n_test
N_EIGS = lv.ObservableSpec().n_eigs
N_DIRS = lv.ObservableSpec().n_dirs
PHI_STATS = (
    "diag_mean",
    "diag_std",
    "offdiag_mean",
    "offdiag_std",
    "fro_over_P",
    "lambda_max_over_P",
)
# The notebook's mixing arguments, so the summary reproduces its tables.
MIX_SEED, MIX_PERMUTATIONS = 0, 999


# --------------------------------------------------------------------------- I/O


def _latents(ds) -> np.ndarray:
    K = len([k for k in ds.factors if k.startswith("z")])
    return np.stack([ds.factors[f"z{k}"].cpu().numpy() for k in range(K)], axis=1)


def realised_problem(root: Path, setting: lv.LargeDataSetting) -> dict:
    """The setting's data as the theory needs them, in float64 (generated in the run's dtype,
    as training saw them). Raises if X != Z W_X^T or Y != Z W_Y^T: the theory would not apply."""
    data = lv.setting_data(root, setting.index, N_TEST)
    Z, Z_test = _latents(data.train), _latents(data.test)
    W_X, W_Y = (data.train.extras[k].cpu().numpy() for k in ("W_X", "W_Y"))
    x, y = data.train.x.cpu().numpy(), data.train.y.cpu().numpy()
    for name, a, b in (("X", x, Z @ W_X.T), ("Y", y, Z @ W_Y.T)):
        err = np.abs(a - b).max() / np.abs(a).max()
        if err > 1e-5:  # float32 generation: about 1e-7
            raise ValueError(f"setting {setting.index}: {name} is not Z W^T (rel. error {err:.1e})")
    tc = setting.cfg.train
    u = np.linalg.svd(x, full_matrices=False)[0][:, :N_DIRS]  # as fct.large_data.observable_inputs
    return {
        "Z": Z,
        "Z_test": Z_test,
        "W_X": W_X,
        "W_Y": W_Y,
        "u": u,
        "N": setting.N,
        "D": setting.D,
        "P": setting.P,
        "beta": tc.beta,
        "lam": tc.weight_lambda,
        "c2": readout_gain(setting.cfg.net.readout, y.shape[1]) ** 2,
        "y_test": data.test.y.cpu().numpy(),
        "y_mean": y.mean(axis=0),
    }


def chain_mean_predictions(
    root: Path, setting: lv.LargeDataSetting, out: Path, device: str
) -> np.ndarray:
    """(B, P_test, D) each chain's mean prediction on the held-out set over its S samples,
    read one sample file at a time and cached in OUT (keyed on the train hash and n_test)."""
    key = f"{train_hash(setting.cfg)}_{N_TEST}"
    path = out / f"chain_means_s{setting.index:04d}_{key}.npy"
    if path.exists():
        return np.load(path)
    x_test = lv.setting_data(root, setting.index, N_TEST, device).test.x
    total, count = None, 0
    with torch.no_grad():
        for sample in load_samples(setting.directory, setting.cfg):
            net = sample_net(
                setting.cfg, sample, device=torch.device(device), dtype=lv.ANALYSIS_DTYPE
            )
            f = net(x_test)[1].cpu().numpy()  # (B, P_test, D)
            total = f if total is None else total + f
            count += 1
    means = total / count
    np.save(path, means)
    return means


def run_observables(root: Path, index: int, device: str) -> dict:
    """The run's per-sample observables (B, S, ...) and Phi summaries (B, S), from the caches
    the notebook writes in ROOT (computed on a miss)."""
    obs = lv.sample_observables(root, index, device=device).observables
    phi = lv.setting_phi_summaries(root, index, device=device)
    return {**obs, **{k: phi[k] for k in PHI_STATS}}


# --------------------------------------------------------------------------- analysis


def chain_statistic(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(mean, SE) over chains of each chain's sample mean; values (B, S, ...)."""
    chain_means = values.mean(axis=1)
    B = chain_means.shape[0]
    return chain_means.mean(axis=0), chain_means.std(axis=0, ddof=1) / np.sqrt(B)


def theory_values(prob: dict, post: th.PosteriorQ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """(expectation, IS standard error) over p(Q) of each observable of one posterior sample,
    plus the posterior-mean predictor's held-out mse and the shrinkage eigenvalues."""
    m = th.moments(prob["Z"], prob["W_X"], prob["W_Y"])
    Zt = prob["Z_test"]
    Sigma_test = Zt.T @ Zt / len(Zt)
    args = (prob["N"], prob["D"], prob["beta"], prob["lam"], prob["c2"])
    per_draw = {}
    b, v = th.mse_terms(post.Q, m, m.Sigma_z, *args)
    per_draw["mse"] = b + v
    per_draw["mse_variance_term"] = v
    b, v = th.mse_terms(post.Q, m, Sigma_test, *args)
    per_draw["test_mse"] = b + v
    per_draw["test_mse_variance_term"] = v
    stats = th.phi_statistics(prob["Z"], post.Q, prob["u"], N_EIGS)
    per_draw.update({k: stats[k] for k in ("phi_trace", "phi_top_eigs", "phi_proj", *PHI_STATS)})
    tau_eff = th.effective_ridge(prob["D"], prob["beta"], prob["lam"], prob["c2"])
    A = th.shrinkage(post.Q, m.Sigma_z, tau_eff)
    per_draw["shrinkage_eigs"] = np.sort(np.linalg.eigvals(A).real, axis=-1)[:, ::-1]
    out = {k: (th.weighted_mean(v, post.w), th.weighted_se(v, post.w)) for k, v in per_draw.items()}
    # The posterior-mean predictor is W_Y E[A]^T z; its error is the bias term at E[A].
    A_mean = th.weighted_mean(A, post.w)
    resid = np.eye(A.shape[-1]) - A_mean
    out["posterior_mean_test_mse"] = (np.trace(m.Omega_Y @ resid.T @ Sigma_test @ resid), np.nan)
    return out


def prior_values(prob: dict, n_draws: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """The mean of each Phi observable under the weight prior (Q Wishart), for contrast with
    the posterior."""
    m = th.moments(prob["Z"], prob["W_X"], prob["W_Y"])
    Q = th.prior_q(m, prob["N"], prob["lam"], n_draws, rng)
    stats = th.phi_statistics(prob["Z"], Q, prob["u"], N_EIGS)
    return {k: stats[k].mean(axis=0) for k in ("phi_trace", "phi_top_eigs", "phi_proj", *PHI_STATS)}


def scalar_rows(names_values: dict) -> dict[str, float]:
    """Flatten vector observables into name[j] entries."""
    rows = {}
    for name, value in names_values.items():
        value = np.asarray(value, dtype=float)
        if value.ndim == 0:
            rows[name] = float(value)
        else:
            rows.update({f"{name}[{j}]": float(x) for j, x in enumerate(value)})
    return rows


COMPARED = ("mse", "test_mse", "phi_trace", "phi_top_eigs", "phi_proj", *PHI_STATS)


def comparison(run: dict, theory: dict, prior: dict) -> list[dict]:
    """One row per scalar observable: run mean and SE, theory and its IS SE, z, relative
    difference, and the prior value where defined."""
    rows = []
    for name in COMPARED:
        r_mean, r_se = chain_statistic(np.asarray(run[name], dtype=float))
        t_mean, t_se = theory[name]
        pr = prior.get(name)
        r_mean, r_se, t_mean, t_se = (np.atleast_1d(a) for a in (r_mean, r_se, t_mean, t_se))
        for j in range(len(r_mean)):
            label = name if np.ndim(theory[name][0]) == 0 else f"{name}[{j}]"
            rows.append(
                {
                    "observable": label,
                    "run": float(r_mean[j]),
                    "run_se": float(r_se[j]),
                    "theory": float(t_mean[j]),
                    "theory_se": float(t_se[j]),
                    "z": float((r_mean[j] - t_mean[j]) / np.hypot(r_se[j], t_se[j])),
                    "rel": float(r_mean[j] / t_mean[j] - 1),
                    "prior": None if pr is None else float(np.atleast_1d(pr)[j]),
                }
            )
    return rows


def baselines(prob: dict, chain_means: np.ndarray, run: dict, theory: dict) -> dict:
    y_test = prob["y_test"]
    pm, pm_se = th.posterior_mean_mse(chain_means, y_test)
    sample, sample_se = chain_statistic(np.asarray(run["test_mse"], dtype=float))
    return {
        "zero_test": float(np.mean(y_test**2)),
        "mean_test": float(np.mean((y_test - prob["y_mean"]) ** 2)),
        "sample_test": float(sample),
        "sample_test_se": float(sample_se),
        "sample_test_theory": float(theory["test_mse"][0]),
        "posterior_mean_test": pm,
        "posterior_mean_test_se": pm_se,
        "posterior_mean_test_theory": float(theory["posterior_mean_test_mse"][0]),
        "variance_term_theory": float(theory["test_mse_variance_term"][0]),
    }


def mixing_digest(mix: lv.SettingMixing, setting: lv.LargeDataSetting) -> dict:
    """The mixing measures of one setting in a few numbers."""
    rows = mix.rows
    rhats = {r.name: r.rhat.rhat for r in rows if r.rhat is not None}
    tau = {r.name: float(r.tau_int.mean()) for r in rows if r.tau_int is not None}
    mc_ess = [r.multichain_ess for r in rows if r.multichain_ess is not None]
    cross = [abs(r.cross_chain.mean) / r.cross_chain.se for r in rows if r.cross_chain is not None]
    init = [float(np.abs(r.initial.r).mean()) for r in rows if r.initial is not None]
    e = mix.energy
    return {
        "n_observables": len(rows),
        "rhat_max": max(rhats.values()),
        "rhat_argmax": max(rhats, key=rhats.get),
        "n_rhat_ge_1.01": sum(v >= 1.01 for v in rhats.values()),
        "n_short_chain_warned": sum(bool(r.warnings) for r in rows),
        "n_undefined_measures": sum(len(r.undefined) for r in rows),
        "tau_int_samples": tau,
        "tau_prior_samples": lv.relaxation_epochs(setting.cfg) / setting.cfg.train.sample_int,
        "multichain_ess_min": min(mc_ess) if mc_ess else None,
        "cross_chain_max_abs_z": max(cross) if cross else None,
        "initial_mean_abs_r": float(np.mean(init)) if init else None,
        "initial_band": 2 / np.sqrt(mix.obs.B - 1),
        "energy_undefined": e.undefined,
        "energy_thin": e.thin,
        "energy_points": e.n_points,
        "energy_n_pairs": None if e.pvalues is None else len(e.pvalues),
        "energy_n_p_below_0.05": None if e.pvalues is None else int((e.pvalues < 0.05).sum()),
        "energy_min_p": None if e.pvalues is None else float(e.pvalues.min()),
        # how often each chain appears in a pair with p < 0.05: one deviant chain shows as a
        # count of B - 1 for it and about 1 for the rest
        "energy_low_p_pairs_per_chain": None
        if e.pvalues is None
        else np.bincount(e.pairs[e.pvalues < 0.05].ravel(), minlength=mix.obs.B).tolist(),
    }


def limit_curves(betas: np.ndarray, D: int = 4096) -> dict[str, np.ndarray]:
    """The held-out error of one sample and of the posterior mean against beta in the limit
    P, D, N -> infinity (gamma = 1, Omega = I/K, Sigma_z = E z z^T) with the readout gain
    c^2 = D, where nothing depends on N, and the training-mean baseline Tr[Omega_Y Cov z]."""
    p = chk.preset()
    m = th.Moments(p.Sigma_z, p.Omega_X, p.Omega_Y)
    sample, mean, top_A = [], [], []
    for beta in betas:
        Q = th.saddle_point(m, D, D, float(beta), p.lam, float(D))
        b, v = th.mse_terms(Q, m, m.Sigma_z, D, D, float(beta), p.lam, float(D))
        sample.append(b + v)
        mean.append(b)
        A = th.shrinkage(Q, m.Sigma_z, th.effective_ridge(D, float(beta), p.lam, float(D)))
        top_A.append(np.sort(np.linalg.eigvals(A).real)[::-1])
    return {
        "beta": betas,
        "sample": np.array(sample),
        "posterior_mean": np.array(mean),
        "shrinkage": np.array(top_A),
        "mean_baseline": float(np.trace(p.Omega_Y @ p.C_z)),
        "zero_baseline": float(np.trace(p.Omega_Y @ p.Sigma_z)),
    }


def crossing(x: np.ndarray, y: np.ndarray, level: float) -> float | None:
    """The first x (log-interpolated) where y falls below level; None if it never does."""
    below = np.nonzero(y < level)[0]
    if len(below) == 0 or below[0] == 0:
        return None
    i = below[0]
    t = (y[i - 1] - level) / (y[i - 1] - y[i])
    return float(np.exp(np.log(x[i - 1]) + t * (np.log(x[i]) - np.log(x[i - 1]))))


# --------------------------------------------------------------------------- plotting


def plot_theory_vs_n(results: list[dict], names: list[str], ax_grid=None):
    """One panel per observable: the run (mean over chains, 2 SE bars) against the exact
    theory and the prior, against N."""
    if ax_grid is None:
        ncol = 3
        _fig, ax_grid = plt.subplots(
            -(-len(names) // ncol),
            ncol,
            figsize=(3.6 * ncol, 2.8 * -(-len(names) // ncol)),
            constrained_layout=True,
        )
    axes = np.ravel(ax_grid)
    Ns = np.array([r["N"] for r in results])
    for ax, name in zip(axes, names, strict=False):
        rows = [next(x for x in r["comparison"] if x["observable"] == name) for r in results]
        ax.errorbar(
            Ns,
            [x["run"] for x in rows],
            yerr=[2 * x["run_se"] for x in rows],
            fmt="o",
            color="C0",
            label="SGLD run (±2 SE, chains)",
        )
        ax.plot(Ns, [x["theory"] for x in rows], "-", color="k", label="exact theory")
        if rows[0]["prior"] is not None:
            ax.plot(Ns, [x["prior"] for x in rows], ":", color="C3", label="prior")
        ax.set_xscale("log", base=2)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("N")
    for ax in axes[len(names) :]:
        ax.set_visible(False)
    axes[0].legend(fontsize=7)
    return axes[0].figure


def plot_z_scores(results: list[dict], ax=None):
    """z = (run - theory) / SE of every compared observable at each N."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 3.2), constrained_layout=True)
    for k, r in enumerate(results):
        z = [x["z"] for x in r["comparison"]]
        ax.plot(np.full(len(z), k) + np.linspace(-0.25, 0.25, len(z)), z, "o", ms=3, color="C0")
    ax.axhspan(-2, 2, color="0.9", zorder=0)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(results)), [str(r["N"]) for r in results])
    ax.set_xlabel("N")
    ax.set_ylabel("(run - theory) / SE")
    ax.set_title("every compared observable; grey band ±2", fontsize=10)
    return ax.figure


def plot_test_error(results: list[dict], ax=None):
    """Held-out mse of one sample and of the posterior mean, run and theory, with the two
    input-free baselines, against N."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5.2, 3.6), constrained_layout=True)
    Ns = np.array([r["N"] for r in results])
    b = [r["baselines"] for r in results]
    ax.errorbar(
        Ns,
        [x["sample_test"] for x in b],
        yerr=[2 * x["sample_test_se"] for x in b],
        fmt="o",
        color="C0",
        label="one sample: run",
    )
    ax.plot(Ns, [x["sample_test_theory"] for x in b], "-", color="C0", label="one sample: theory")
    ax.errorbar(
        Ns,
        [x["posterior_mean_test"] for x in b],
        yerr=[2 * x["posterior_mean_test_se"] for x in b],
        fmt="s",
        color="C2",
        label="posterior mean: run",
    )
    ax.plot(
        Ns,
        [x["posterior_mean_test_theory"] for x in b],
        "-",
        color="C2",
        label="posterior mean: theory",
    )
    ax.plot(Ns, [x["mean_test"] for x in b], ":", color="k", label="training-mean baseline")
    ax.plot(Ns, [x["zero_test"] for x in b], "--", color="0.5", label="zero baseline")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("N")
    ax.set_ylabel("held-out mse")
    ax.set_ylim(0, None)
    ax.legend(fontsize=7, loc="center right")
    return ax.figure


def plot_limit_curves(curves: dict, beta_run: float, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(5.2, 3.6), constrained_layout=True)
    ax.plot(curves["beta"], curves["sample"], color="C0", label="one sample")
    ax.plot(curves["beta"], curves["posterior_mean"], color="C2", label="posterior mean")
    ax.axhline(curves["mean_baseline"], ls=":", color="k", label="training-mean baseline")
    ax.axhline(curves["zero_baseline"], ls="--", color="0.5", label="zero baseline")
    ax.axvline(beta_run, color="C3", lw=0.8, label=f"run: beta = {beta_run:g}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("beta")
    ax.set_ylabel("mse (N -> infinity limit)")
    ax.legend(fontsize=7)
    return ax.figure


# --------------------------------------------------------------------------- report


def fmt_table(results: list[dict]) -> str:
    lines = []
    for r in results:
        lines.append(
            f"\n### N = {r['N']} (P = {r['P']}, D = {r['D']}; IS ESS "
            f"{r['is_ess']:.0f} of {r['n_draws']})\n"
        )
        lines.append("| observable | run ± SE | theory | prior | (run - theory)/SE | rel. diff |")
        lines.append("|---|---|---|---|---|---|")
        for x in r["comparison"]:
            prior = "" if x["prior"] is None else f"{x['prior']:.4g}"
            lines.append(
                f"| {x['observable']} | {x['run']:.4g} ± {x['run_se']:.2g} | "
                f"{x['theory']:.4g} | {prior} | {x['z']:+.1f} | {100 * x['rel']:+.1f}% |"
            )
    return "\n".join(lines)


def summary_tables(results: list[dict]) -> str:
    """Three per-N tables: fit to theory, held-out error against the baselines, mixing."""

    def obs(r, name):
        return next(x for x in r["comparison"] if x["observable"] == name)

    fit = [
        (
            "| N | SGLD step | tr Phi / P: run ± SE | theory | prior | lambda_max/P: run | theory "
            "| max abs z, 15 Phi obs. | train mse: run - theory | z | readout-only Euler excess |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    test = [
        (
            "| N | one sample: run ± SE | theory | posterior mean: run ± SE | theory | z "
            "| training-mean baseline | (post. mean - baseline) / SE | zero baseline |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    mix = [
        (
            "| N | R-hat max (observable) | R-hat >= 1.01 | short-chain warned | min multi-chain ESS "
            "| tau_int phi_trace (samples) | prior 1/r (samples) | energy p < 0.05 (thin, points) "
            "| low-p pairs per chain | max abs cross-chain z | mean abs initial r (band) |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        tr, lm, ms = obs(r, "phi_trace"), obs(r, "lambda_max_over_P"), obs(r, "mse")
        zmax = max(abs(x["z"]) for x in r["comparison"] if "mse" not in x["observable"])
        fit.append(
            f"| {r['N']} | {r['sgld_step']:.4g} | {tr['run']:.4f} ± {tr['run_se']:.4f} | "
            f"{tr['theory']:.4f} | {tr['prior']:.4f} | {lm['run']:.4f} | {lm['theory']:.4f} "
            f"| {zmax:.1f} | {ms['run'] - ms['theory']:+.5f} | {ms['z']:+.1f} | "
            f"{r['mse_readout_euler_excess']:+.5f} |"
        )
        b = r["baselines"]
        test.append(
            f"| {r['N']} | {b['sample_test']:.4f} ± {b['sample_test_se']:.4f} | "
            f"{b['sample_test_theory']:.4f} | {b['posterior_mean_test']:.4f} ± "
            f"{b['posterior_mean_test_se']:.4f} | {b['posterior_mean_test_theory']:.4f} | "
            f"{(b['posterior_mean_test'] - b['posterior_mean_test_theory']) / b['posterior_mean_test_se']:+.1f} "
            f"| {b['mean_test']:.4f} | "
            f"{(b['posterior_mean_test'] - b['mean_test']) / b['posterior_mean_test_se']:+.1f} | "
            f"{b['zero_test']:.4f} |"
        )
        m = r["mixing"]
        energy = (
            m["energy_undefined"]
            if m["energy_undefined"]
            else f"{m['energy_n_p_below_0.05']} of {m['energy_n_pairs']} ({m['energy_thin']}, "
            f"{m['energy_points']})"
        )
        mix.append(
            f"| {r['N']} | {m['rhat_max']:.3f} ({m['rhat_argmax']}) | {m['n_rhat_ge_1.01']} of "
            f"{m['n_observables']} | {m['n_short_chain_warned']} | {m['multichain_ess_min']:.0f} | "
            f"{m['tau_int_samples']['phi_trace']:.2f} | {m['tau_prior_samples']:.2f} | {energy} | "
            f"{m['energy_low_p_pairs_per_chain']} | {m['cross_chain_max_abs_z']:.2f} | "
            f"{m['initial_mean_abs_r']:.2f} (±{m['initial_band']:.2f}) |"
        )
    return "\n".join(
        ["## Fit to the exact theory", *fit, "", "## Held-out error", *test, "", "## Mixing", *mix]
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-draws", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("tmp/large_data_compare"))
    parser.add_argument("--fig-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.device.startswith("cuda"):
        print(f"device {args.device}: {torch.cuda.get_device_name(torch.device(args.device))}")
    rng = np.random.default_rng(args.seed)

    results = []
    for setting in lv.done_settings(args.root):
        prob = realised_problem(args.root, setting)
        m = th.moments(prob["Z"], prob["W_X"], prob["W_Y"])
        post = th.posterior_q(
            m, prob["N"], prob["D"], prob["beta"], prob["lam"], prob["c2"], args.n_draws, rng
        )
        theory = theory_values(prob, post)
        prior = prior_values(prob, args.n_draws, rng)
        run = run_observables(args.root, setting.index, args.device)
        chain_means = chain_mean_predictions(args.root, setting, args.out, args.device)
        mix = lv.setting_mixing(
            args.root, setting.index, MIX_SEED, MIX_PERMUTATIONS, None, args.device
        )
        finite = all(np.isfinite(np.asarray(v)).all() for v in run.values())
        results.append(
            {
                "index": setting.index,
                "N": setting.N,
                "P": setting.P,
                "D": setting.D,
                "c2": prob["c2"],
                "n_draws": args.n_draws,
                "is_ess": post.ess,
                "Q_star": post.Q_star.tolist(),
                "shrinkage_eigs": theory["shrinkage_eigs"][0].tolist(),
                "sgld_step": sgld_step(setting.cfg.train, setting.N),
                "mse_readout_euler_excess": th.readout_euler_excess(
                    theory["shrinkage_eigs"][0],
                    float(theory["mse_variance_term"][0]),
                    sgld_step(setting.cfg.train, setting.N),
                    prob["beta"],
                    prob["lam"],
                ),
                "comparison": comparison(run, theory, prior),
                "baselines": baselines(prob, chain_means, run, theory),
                "mixing": mixing_digest(mix, setting),
                "all_observables_finite": finite,
            }
        )
        print(f"N = {setting.N}: done", flush=True)

    betas = np.geomspace(1, 1e4, 41)
    curves = limit_curves(betas)
    beta_run = float(lv.done_settings(args.root)[0].cfg.train.beta)
    limit = {
        "beta_run": beta_run,
        "beta_sample_beats_mean_baseline": crossing(
            betas, curves["sample"], curves["mean_baseline"]
        ),
        "beta_posterior_mean_beats_mean_baseline": crossing(
            betas, curves["posterior_mean"], curves["mean_baseline"]
        ),
        "mean_baseline": curves["mean_baseline"],
        "zero_baseline": curves["zero_baseline"],
        "at_run_beta": {
            k: float(np.interp(np.log(beta_run), np.log(betas), curves[k]))
            for k in ("sample", "posterior_mean")
        },
    }
    (args.out / "results.json").write_text(
        json.dumps({"settings": results, "limit": limit}, indent=1, default=float)
    )
    (args.out / "tables.md").write_text(summary_tables(results) + "\n" + fmt_table(results))
    print(summary_tables(results))
    print(fmt_table(results))
    print(
        json.dumps(
            {
                "limit": limit,
                "baselines": {r["N"]: r["baselines"] for r in results},
                "mixing": {r["N"]: r["mixing"] for r in results},
                "shrinkage": {r["N"]: r["shrinkage_eigs"] for r in results},
                "mse_readout_euler_excess": {
                    r["N"]: (r["sgld_step"], r["mse_readout_euler_excess"]) for r in results
                },
                "finite": {r["N"]: r["all_observables_finite"] for r in results},
            },
            indent=1,
            default=float,
        )
    )

    fig_dir = args.fig_dir or args.out
    fig_dir.mkdir(parents=True, exist_ok=True)
    # the O(1) statistics; phi_top_eigs and phi_proj are eigenvalues of Phi itself, O(P)
    names = [
        "phi_trace",
        "lambda_max_over_P",
        "diag_std",
        "offdiag_mean",
        "offdiag_std",
        "fro_over_P",
        "mse",
        "test_mse",
    ]
    figures = {
        "large_data_theory_vs_N.png": plot_theory_vs_n(results, names),
        "large_data_z_scores.png": plot_z_scores(results),
        "large_data_test_error.png": plot_test_error(results),
        "large_data_limit_beta.png": plot_limit_curves(curves, beta_run),
    }
    for name, fig in figures.items():
        fig.savefig(fig_dir / name, dpi=90)
        print(f"wrote {fig_dir / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
