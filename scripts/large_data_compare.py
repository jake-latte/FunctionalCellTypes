"""Compare the `large_data` run with the exact finite-N theory (scripts/large_data_theory.py).

For every done setting of ROOT this reads the run's realised data (Z, W_X, W_Y, the held-out
latents), samples the exact posterior of the overlap Q for those data, and sets each observable
of the notebook against its theory value: the run's value is the mean over the B chains of each
chain's mean over its S samples, with the standard error over the B chains (the samples of a
chain are autocorrelated, the chains independent); z = (run - theory) / SE. It also

- averages each chain's predictions on the held-out set into the posterior-mean predictor
  and scores it against the baselines (`posterior_mean_mse`, debiased for the chains' noise);
- measures the shrinkage A of the posterior-mean predictor from those chain means and sets
  its eigenvalues against those of the theory's E[A];
- summarises the mixing measures of `fct.large_data_view.setting_mixing` (the notebook's
  arguments, so the same numbers) per width;
- draws the figures of docs/results/large_data_2026-11.md and the limit (N -> infinity) curves
  of the held-out error against beta for the preset's teacher (skipped with --no-limit, as
  for the single-setting step tests).

Phi observables that duplicate another are compared once (`DUPLICATES`): diag_mean is
phi_trace, phi_top_eigs[0] is P lambda_max_over_P, and fro_over_P equals lambda_max_over_P to
within about 1% because Phi is nearly rank one. The rest are still strongly correlated, being
functions of the 3 x 3 overlap Q; `effective_count` says how many independent quantities they
amount to.

Run from the git root (the observables and Phi caches in ROOT are written by the notebook, and
by this script on a miss, in SETTING/analysis/; the chain-mean predictions are cached in OUT):

    PYTHONPATH=. <venv>/bin/python scripts/large_data_compare.py ROOT --device cuda:0 \
        --out tmp/large_data_compare --fig-dir docs/results/figures
"""

import argparse
import hashlib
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

from fct import large_data_view as lv
from fct.config import sgld_step
from fct.model import readout_gain
from fct.samples import sample_epochs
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
PHI_VECTORS = ("phi_trace", "phi_top_eigs", "phi_proj")
COMPARED = ("mse", "test_mse", *PHI_VECTORS, *PHI_STATS)
# Observables equal to one compared already (phi_trace, P lambda_max_over_P), or nearly so
# (fro_over_P: Phi is close to rank one, so its Frobenius norm is about its top eigenvalue).
DUPLICATES = ("diag_mean", "phi_top_eigs[0]", "fro_over_P")
# The notebook's mixing arguments, so the summary reproduces its tables.
MIX_SEED, MIX_PERMUTATIONS = 0, 999
# Bump when chain_mean_predictions changes what it computes: its cache key holds it.
CHAIN_MEANS_VERSION = 1
LIMIT_BETAS = (1.0, 1e4)  # the bracket of the limit crossings and the plotted range
DESIGN_BETAS = (10.0, 30.0, 100.0)  # betas at which the limit is reported for the next study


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


def chain_means_key(setting: lv.LargeDataSetting) -> dict:
    """What the chain-mean predictions depend on, as `lv.cache_key` for the observables: the
    train hash, the sample schedule, the held-out set (size and seed), the dtype of the
    computation and `CHAIN_MEANS_VERSION`."""
    return {
        "train_hash": train_hash(setting.cfg),
        "sample_epochs": [int(e) for e in sample_epochs(setting.cfg.train)],
        "n_test": N_TEST,
        "test_seed": lv.held_out_seed(setting.cfg),
        "dtype": str(lv.ANALYSIS_DTYPE),
        "version": CHAIN_MEANS_VERSION,
    }


def chain_mean_predictions(
    root: Path, setting: lv.LargeDataSetting, out: Path, device: str
) -> np.ndarray:
    """(B, P_test, D) each chain's mean prediction on the held-out set over its S samples,
    read one sample file at a time and cached in OUT under a digest of `chain_means_key`."""
    digest = hashlib.sha256(
        json.dumps(chain_means_key(setting), sort_keys=True).encode()
    ).hexdigest()[:16]
    path = out / f"chain_means_s{setting.index:04d}_{digest}.npy"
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


def flatten(name: str, value: np.ndarray, lead: int) -> dict[str, np.ndarray]:
    """{name: value} for a scalar observable, {name[j]: value[..., j]} for a vector one;
    `lead` is the number of leading (draw or chain, sample) axes."""
    value = np.asarray(value, dtype=float)
    if value.ndim == lead:
        return {name: value}
    return {f"{name}[{j}]": value[..., j] for j in range(value.shape[-1])}


def compared_columns(values: dict, lead: int) -> dict[str, np.ndarray]:
    """The `COMPARED` observables of `values`, flattened, without the `DUPLICATES`."""
    columns = {}
    for name in COMPARED:
        columns.update(flatten(name, values[name], lead))
    return {k: v for k, v in columns.items() if k not in DUPLICATES}


def effective_count(columns: dict[str, np.ndarray], w: np.ndarray) -> float:
    """The participation ratio (sum lambda)^2 / sum lambda^2 of the eigenvalues of the
    w-weighted correlation matrix of the columns (each (n_draws,)): about the number of
    independent quantities they carry (1 for perfectly correlated columns, their number for
    uncorrelated ones)."""
    X = np.stack(list(columns.values()), axis=1)
    centred = X - th.weighted_mean(X, w)
    cov = np.einsum("s,si,sj->ij", w, centred, centred)
    sd = np.sqrt(np.diag(cov))
    eig = np.linalg.eigvalsh(cov / np.outer(sd, sd))
    return float(eig.sum() ** 2 / np.square(eig).sum())


def sorted_eigs(A: np.ndarray) -> np.ndarray:
    """The eigenvalues of A (similar to a symmetric positive matrix: real), descending."""
    return np.sort(np.linalg.eigvals(A).real, axis=-1)[..., ::-1]


def theory_values(prob: dict, post: th.PosteriorQ) -> dict:
    """Each observable of one posterior sample as (expectation, IS SE) over p(Q), plus the
    posterior-mean predictor's held-out mse and the eigenvalues of E[A] (delta-method SEs),
    and the effective number of independent Phi observables."""
    m = th.moments(prob["Z"], prob["W_X"], prob["W_Y"])
    Zt = prob["Z_test"]
    Sigma_test = Zt.T @ Zt / len(Zt)
    args = (prob["N"], prob["D"], prob["beta"], prob["lam"], prob["c2"])
    per_draw = {}
    b, v = th.mse_terms(post.Q, m, m.Sigma_z, *args)
    per_draw["mse"], per_draw["mse_variance_term"] = b + v, v
    b, v = th.mse_terms(post.Q, m, Sigma_test, *args)
    per_draw["test_mse"], per_draw["test_mse_variance_term"] = b + v, v
    stats = th.phi_statistics(prob["Z"], post.Q, prob["u"], N_EIGS)
    per_draw.update({k: stats[k] for k in (*PHI_VECTORS, *PHI_STATS)})
    out = {k: (th.weighted_mean(v, post.w), th.weighted_se(v, post.w)) for k, v in per_draw.items()}
    A = th.shrinkage(
        post.Q, m.Sigma_z, th.effective_ridge(prob["D"], prob["beta"], prob["lam"], prob["c2"])
    )
    A_mean = th.weighted_mean(A, post.w)

    def pm_mse(a):
        return th.posterior_mean_bias(a, m, Sigma_test)

    out["posterior_mean_test_mse"] = (pm_mse(A_mean), th.delta_method_se(pm_mse, A, post.w))
    out["shrinkage_of_mean"] = (sorted_eigs(A_mean), th.delta_method_se(sorted_eigs, A, post.w))
    phi_columns = {k: v for k, v in compared_columns(per_draw, 1).items() if "mse" not in k}
    out["n_phi_compared"] = len(phi_columns)
    out["effective_phi_count"] = effective_count(phi_columns, post.w)
    return out


def prior_values(prob: dict, n_draws: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """The mean of each Phi observable under the weight prior (Q Wishart), for contrast with
    the posterior."""
    m = th.moments(prob["Z"], prob["W_X"], prob["W_Y"])
    Q = th.prior_q(m, prob["N"], prob["lam"], n_draws, rng)
    stats = th.phi_statistics(prob["Z"], Q, prob["u"], N_EIGS)
    return {k: stats[k].mean(axis=0) for k in (*PHI_VECTORS, *PHI_STATS)}


def comparison(run: dict, theory: dict, prior: dict) -> list[dict]:
    """One row per compared scalar observable (`compared_columns`): the run's mean over chains
    and its SE, the theory and its IS SE, z, the relative difference, and the prior value
    where there is one. run holds (B, S, ...) arrays, theory (mean, SE) pairs, prior means."""
    run_cols = compared_columns(run, 2)
    theory_mean = compared_columns({k: theory[k][0] for k in COMPARED}, 0)
    theory_se = compared_columns({k: theory[k][1] for k in COMPARED}, 0)
    prior_cols = compared_columns({k: prior.get(k, np.nan * theory[k][0]) for k in COMPARED}, 0)
    rows = []
    for name, values in run_cols.items():
        r_mean, r_se = chain_statistic(values)
        t_mean, t_se = float(theory_mean[name]), float(theory_se[name])
        pr = float(prior_cols[name])
        rows.append(
            {
                "observable": name,
                "run": float(r_mean),
                "run_se": float(r_se),
                "theory": t_mean,
                "theory_se": t_se,
                "z": float((r_mean - t_mean) / np.hypot(r_se, t_se)),
                "rel": float(r_mean / t_mean - 1),
                "prior": None if np.isnan(pr) else pr,
            }
        )
    return rows


def measured_shrinkage(chain_means: np.ndarray, Z_test: np.ndarray, W_Y: np.ndarray):
    """(eigenvalues, jackknife SE) of the shrinkage A of the posterior-mean predictor, read off
    the chain means (B, P_test, D): each prediction is linear in the latents, f = M z, and
    the theory's posterior mean is M = W_Y A^T, so A = M^T W_Y (W_Y^T W_Y)^{-1} with M^T the
    least-squares fit of the mean prediction on Z_test. The SE is over chains (leave one out)."""
    proj = W_Y @ np.linalg.inv(W_Y.T @ W_Y)

    def eigs(means):
        Mt = np.linalg.lstsq(Z_test, means.mean(axis=0), rcond=None)[0]  # (K, D)
        return sorted_eigs(Mt @ proj)

    B = chain_means.shape[0]
    loo = np.stack([eigs(np.delete(chain_means, b, axis=0)) for b in range(B)])
    se = np.sqrt((B - 1) / B * np.sum((loo - loo.mean(axis=0)) ** 2, axis=0))
    return eigs(chain_means), se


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
        "posterior_mean_test_theory_se": float(theory["posterior_mean_test_mse"][1]),
        "train_variance_term_theory": float(theory["mse_variance_term"][0]),
        "test_variance_term_theory": float(theory["test_mse_variance_term"][0]),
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


def analyse_setting(root: Path, setting, args, rng: np.random.Generator) -> dict:
    """Everything this script reports about one done setting."""
    prob = realised_problem(root, setting)
    m = th.moments(prob["Z"], prob["W_X"], prob["W_Y"])
    post = th.posterior_q(
        m, prob["N"], prob["D"], prob["beta"], prob["lam"], prob["c2"], args.n_draws, rng
    )
    theory = theory_values(prob, post)
    prior = prior_values(prob, args.n_draws, rng)
    run = run_observables(root, setting.index, args.device)
    chain_means = chain_mean_predictions(root, setting, args.out, args.device)
    mix = lv.setting_mixing(root, setting.index, MIX_SEED, MIX_PERMUTATIONS, None, args.device)
    step = sgld_step(setting.cfg.train, setting.N)
    A_run, A_run_se = measured_shrinkage(chain_means, prob["Z_test"], prob["W_Y"])
    return {
        "index": setting.index,
        "N": setting.N,
        "P": setting.P,
        "D": setting.D,
        "beta": prob["beta"],
        "lr": setting.cfg.train.lr,
        "c2": prob["c2"],
        "n_draws": args.n_draws,
        "is_ess": post.ess,
        "Q_star": post.Q_star.tolist(),
        "shrinkage_theory": theory["shrinkage_of_mean"][0].tolist(),
        "shrinkage_theory_se": theory["shrinkage_of_mean"][1].tolist(),
        "shrinkage_run": A_run.tolist(),
        "shrinkage_run_se": A_run_se.tolist(),
        "n_phi_compared": theory["n_phi_compared"],
        "effective_phi_count": theory["effective_phi_count"],
        "sgld_step": step,
        "mse_readout_euler_excess": th.readout_euler_excess(
            theory["shrinkage_of_mean"][0],
            float(theory["mse_variance_term"][0]),
            step,
            prob["beta"],
            prob["lam"],
        ),
        "comparison": comparison(run, theory, prior),
        "baselines": baselines(prob, chain_means, run, theory),
        "mixing": mixing_digest(mix, setting),
        "all_observables_finite": all(np.isfinite(np.asarray(v)).all() for v in run.values()),
    }


def limit_point(t: th.LimitTeacher, beta: float, D: int = 4096) -> dict:
    """The limit's one-sample and posterior-mean mse and the shrinkage eigenvalues at beta."""
    sample, mean = th.limit_mse(t, beta, D)
    Q = th.saddle_point(t.moments, D, D, beta, t.lam, float(D))
    A = th.shrinkage(Q, t.moments.Sigma_z, th.effective_ridge(D, beta, t.lam, float(D)))
    return {"sample": sample, "posterior_mean": mean, "shrinkage": sorted_eigs(A).tolist()}


def limit_summary(beta_run: float, n_grid: int = 41) -> tuple[dict, dict]:
    """(summary, curves) of the N -> infinity theory: the betas at which one sample and the
    posterior mean fall to the training-mean baseline (root-found), their mse at the run's
    beta, and the curves against beta on a log grid for the figure."""
    t = th.limit_teacher()
    mean_baseline = float(np.trace(t.moments.Omega_Y @ t.C_z))
    zero_baseline = float(np.trace(t.moments.Omega_Y @ t.moments.Sigma_z))
    lo, hi = LIMIT_BETAS
    sample_at_run, mean_at_run = th.limit_mse(t, beta_run)
    summary = {
        "beta_run": beta_run,
        "beta_sample_beats_mean_baseline": th.beta_crossing(
            lambda b: th.limit_mse(t, b)[0], mean_baseline, lo, hi
        ),
        "beta_posterior_mean_beats_mean_baseline": th.beta_crossing(
            lambda b: th.limit_mse(t, b)[1], mean_baseline, lo, hi
        ),
        "mean_baseline": mean_baseline,
        "zero_baseline": zero_baseline,
        "at_run_beta": {"sample": sample_at_run, "posterior_mean": mean_at_run},
        "at_beta": {str(beta): limit_point(t, beta) for beta in DESIGN_BETAS},
    }
    betas = np.geomspace(lo, hi, n_grid)
    values = np.array([th.limit_mse(t, float(b)) for b in betas])
    curves = {
        "beta": betas,
        "sample": values[:, 0],
        "posterior_mean": values[:, 1],
        "mean_baseline": mean_baseline,
        "zero_baseline": zero_baseline,
    }
    return summary, curves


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
    ax.set_title("every compared observable (duplicates dropped); grey band ±2", fontsize=10)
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
    ax.set_ylabel("held-out mse (the 128 held-out points)")
    ax.set_ylim(0, None)
    ax.legend(fontsize=7, loc="center right")
    return ax.figure


def plot_limit_curves(curves: dict, summary: dict, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(5.2, 3.6), constrained_layout=True)
    ax.plot(curves["beta"], curves["sample"], color="C0", label="one sample")
    ax.plot(curves["beta"], curves["posterior_mean"], color="C2", label="posterior mean")
    ax.axhline(curves["mean_baseline"], ls=":", color="k", label="training-mean baseline")
    ax.axhline(curves["zero_baseline"], ls="--", color="0.5", label="zero baseline")
    ax.axvline(
        summary["beta_run"], color="C3", lw=0.8, label=f"run: beta = {summary['beta_run']:g}"
    )
    for key, color in (
        ("beta_sample_beats_mean_baseline", "C0"),
        ("beta_posterior_mean_beats_mean_baseline", "C2"),
    ):
        ax.axvline(summary[key], color=color, ls="--", lw=0.6)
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
            f"{r['is_ess']:.0f} of {r['n_draws']}; {r['n_phi_compared']} Phi observables, "
            f"effectively {r['effective_phi_count']:.1f} independent)\n"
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


def _obs(r, name):
    return next(x for x in r["comparison"] if x["observable"] == name)


def fit_rows(r: dict) -> str:
    tr, lm, ms, ts = (_obs(r, k) for k in ("phi_trace", "lambda_max_over_P", "mse", "test_mse"))
    zmax = max(abs(x["z"]) for x in r["comparison"] if "mse" not in x["observable"])
    return (
        f"| {r['N']} | {r['sgld_step']:.4g} | {tr['run']:.4f} ± {tr['run_se']:.4f} | "
        f"{tr['theory']:.4f} | {tr['prior']:.4f} | {lm['run']:.4f} | {lm['theory']:.4f} "
        f"| {zmax:.1f} of {r['n_phi_compared']} ({r['effective_phi_count']:.1f}) | "
        f"{ms['run'] - ms['theory']:+.5f} ± {ms['run_se']:.5f} ({ms['z']:+.1f}) | "
        f"{ts['run'] - ts['theory']:+.5f} ± {ts['run_se']:.5f} ({ts['z']:+.1f}) | "
        f"{r['mse_readout_euler_excess']:+.5f} |"
    )


def test_rows(r: dict) -> str:
    b = r["baselines"]
    pm, se = b["posterior_mean_test"], b["posterior_mean_test_se"]
    z = (pm - b["posterior_mean_test_theory"]) / np.hypot(se, b["posterior_mean_test_theory_se"])
    return (
        f"| {r['N']} | {b['sample_test']:.4f} ± {b['sample_test_se']:.4f} | "
        f"{b['sample_test_theory']:.4f} | {b['test_variance_term_theory']:.4f} | "
        f"{pm:.4f} ± {se:.4f} | {b['posterior_mean_test_theory']:.4f} ± "
        f"{b['posterior_mean_test_theory_se']:.1e} | {z:+.1f} | {b['mean_test']:.4f} | "
        f"{(pm - b['mean_test']) / se:+.1f} | {b['zero_test']:.4f} |"
    )


def shrinkage_rows(r: dict) -> str:
    def cells(v, s):
        return ", ".join(f"{a:.4f} ± {e:.1e}" for a, e in zip(v, s, strict=True))

    z = (np.array(r["shrinkage_run"]) - r["shrinkage_theory"]) / np.hypot(
        r["shrinkage_run_se"], r["shrinkage_theory_se"]
    )
    return (
        f"| {r['N']} | {cells(r['shrinkage_run'], r['shrinkage_run_se'])} | "
        f"{cells(r['shrinkage_theory'], r['shrinkage_theory_se'])} | "
        f"{', '.join(f'{x:+.1f}' for x in z)} |"
    )


def mixing_rows(r: dict) -> str:
    m = r["mixing"]
    energy = (
        m["energy_undefined"]
        if m["energy_undefined"]
        else f"{m['energy_n_p_below_0.05']} of {m['energy_n_pairs']} ({m['energy_thin']}, "
        f"{m['energy_points']})"
    )
    return (
        f"| {r['N']} | {m['rhat_max']:.3f} ({m['rhat_argmax']}) | {m['n_rhat_ge_1.01']} of "
        f"{m['n_observables']} | {m['n_short_chain_warned']} | {m['multichain_ess_min']:.0f} | "
        f"{m['tau_int_samples']['phi_trace']:.2f} | {m['tau_prior_samples']:.2f} | {energy} | "
        f"{m['energy_low_p_pairs_per_chain']} | {m['cross_chain_max_abs_z']:.2f} | "
        f"{m['initial_mean_abs_r']:.2f} (±{m['initial_band']:.2f}) |"
    )


def summary_tables(results: list[dict]) -> str:
    """Per-N tables: fit to theory, held-out error, shrinkage, mixing."""
    fit = [
        (
            "| N | SGLD step | tr Phi / P: run ± SE | theory | prior | lambda_max/P: run | theory "
            "| max abs z of the Phi obs. (effective number) | train mse: run - theory ± SE (z) "
            "| held-out mse: run - theory ± SE (z) | readout-only Euler excess |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    test = [
        (
            "| N | one sample: run ± SE | theory | of which the variance term (held-out latents) "
            "| posterior mean: run ± SE | theory ± IS SE | z | training-mean baseline "
            "| (post. mean - baseline) / SE | zero baseline |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    shrink = [
        (
            "| N | eigenvalues of A, measured from the chain means (± jackknife SE) "
            "| eigenvalues of E[A], theory (± IS SE) | z |"
        ),
        "|---|---|---|---|",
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
        fit.append(fit_rows(r))
        test.append(test_rows(r))
        shrink.append(shrinkage_rows(r))
        mix.append(mixing_rows(r))
    return "\n".join(
        [
            "## Fit to the exact theory", *fit, "",
            "## Held-out error", *test, "",
            "## Shrinkage of the posterior-mean predictor", *shrink, "",
            "## Mixing", *mix,
        ]
    )  # fmt: skip


def write_outputs(results: list[dict], limit: dict | None, out: Path) -> None:
    (out / "results.json").write_text(
        json.dumps({"settings": results, "limit": limit}, indent=1, default=float)
    )
    tables = summary_tables(results)
    (out / "tables.md").write_text(tables + "\n" + fmt_table(results))
    print(tables)
    print(fmt_table(results))
    print(json.dumps({"limit": limit}, indent=1, default=float))


def draw_figures(results: list[dict], limit, curves, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    # the O(1) statistics; phi_top_eigs and phi_proj are eigenvalues of Phi itself, O(P)
    names = [
        "phi_trace",
        "lambda_max_over_P",
        "diag_std",
        "offdiag_mean",
        "offdiag_std",
        "mse",
        "test_mse",
    ]
    figures = {
        "large_data_theory_vs_N.png": plot_theory_vs_n(results, names),
        "large_data_z_scores.png": plot_z_scores(results),
        "large_data_test_error.png": plot_test_error(results),
    }
    if curves is not None:
        figures["large_data_limit_beta.png"] = plot_limit_curves(curves, limit)
    for name, fig in figures.items():
        fig.savefig(fig_dir / name, dpi=90)
        print(f"wrote {fig_dir / name}")


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-draws", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("tmp/large_data_compare"))
    parser.add_argument("--fig-dir", type=Path, default=None)
    parser.add_argument("--no-limit", action="store_true", help="skip the N -> infinity curves")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.device.startswith("cuda"):
        print(f"device {args.device}: {torch.cuda.get_device_name(torch.device(args.device))}")
    rng = np.random.default_rng(args.seed)
    settings = lv.done_settings(args.root)
    results = []
    for setting in settings:
        results.append(analyse_setting(args.root, setting, args, rng))
        print(f"N = {setting.N}: done", flush=True)
    limit, curves = (None, None)
    if not args.no_limit:
        limit, curves = limit_summary(float(settings[0].cfg.train.beta))
    write_outputs(results, limit, args.out)
    draw_figures(results, limit, curves, args.fig_dir or args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
