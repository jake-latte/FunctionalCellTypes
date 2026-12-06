"""Tune the toy preset's SGLD step, temperature and penalties on local runs (docs/issues/toy-preset.md).

A *stage* is a list of *runs*; a run is an experiment of the `toy` preset's design, fully pinned
here (`TUNE_BASE`, then the run's overrides and axes), trained under ROOT/<stage>/<run>/ by
`fct.exp.run_setting`, the preset's own pipeline. Every setting is then measured on its evaluation
set (`fct.toy_analysis`), at the end of the run and along the chain (its posterior samples). The
rows are cached in ROOT/<stage>/<run>/measures.json, keyed by the setting's train hash and by
`MEASURE_VERSION` (a hash of the measuring code): deleting the file costs only the measuring, and
a changed run or changed measures are measured again. Seeds: data, net and train 0, and the
member streams derived from them, so a run is reproducible.

    PYTHONPATH=. <venv>/bin/python scripts/toy_tune.py run STAGE [--root tmp/toy_tune]
    PYTHONPATH=. <venv>/bin/python scripts/toy_tune.py table STAGE [--root tmp/toy_tune]
    PYTHONPATH=. <venv>/bin/python scripts/toy_tune.py trajectory STAGE [--root tmp/toy_tune]
    PYTHONPATH=. <venv>/bin/python scripts/toy_tune.py null STAGE RUN INDEX [--root tmp/toy_tune]
"""

import argparse
import hashlib
import inspect
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

import fct.toy_analysis
import fct.train
from fct.activations import get_phi
from fct.config import Config, resolve_device, resolve_dtype
from fct.data import Dataset
from fct.exp import (
    ExpConfig,
    expand,
    init_root,
    run_setting,
    setting_config,
    setting_dir,
    setting_status,
)
from fct.model import Net
from fct.toy_analysis import (
    ToyMeasures,
    active_neurons,
    gauge_reference,
    hidden_rates,
    load_toy_run,
    loading_norms,
    mixing_summary,
    nonneg_fraction,
    off_block_mass,
    rotation_null_similarity,
    run_measures,
    sector_weights,
    toy_encoders,
    toy_sectors,
)
from fct.train import (
    compute_loss,
    load_samples,
    load_trained,
    loss_coefficients,
    make_weight_penalty,
    sample_net,
    train_hash,
)

DEFAULT_ROOT = Path("tmp/toy_tune")
MEASURES_FILE = "measures.json"
WALL_FILE = "tune_wall.json"
SPECTRA = "data.toy_sector_dims+data.toy_sector_radii"
ACTIVATION = "net.phi+train.neg_lambda"
TWO_LAMBDA = [[2, 2], [1.0, 0.5]]
SPECTRA_BY_NAME = {"iso": [[4], [1.0]], "two-lambda": TWO_LAMBDA, "two-d": [[2, 4], [1.0, 1.0]]}
ACTIVATIONS = [["id", 1.0], ["relu", 0.0], ["tanh", 1.0]]
# A sector whose weight q^_a is below this fraction of the largest is reported as dropped.
DROPPED_FRACTION = 0.05


@dataclass(frozen=True)
class Run:
    """The `toy` preset with `sets` written over its shared fields and `axes` over its axes."""

    name: str
    sets: dict[str, Any] = field(default_factory=dict)
    axes: dict[str, list] | None = None


N_TUNE = 64  # the preset's N; the SGLD step is h = N lr
TWO_LAMBDA_AXES = {SPECTRA: [TWO_LAMBDA], ACTIVATION: ACTIVATIONS}
FINAL_STEPS = 1_000_000  # the final-values confirmation run: twenty samples, 50000 steps apart
# Every experiment field a tuning run depends on, pinned here rather than read from the `toy`
# preset, so that the runs (and their cached measures) stay what they were when the preset
# changes. The schedule, the penalties, beta, lr and B are each run's own (`_short`, `_long`).
TUNE_BASE: dict[str, Any] = {
    "N": N_TUNE,
    "P": 4096,
    "batch_size": 256,
    "task": "toy",
    "L": 1,
    "g": 1.0,
    "phi": "id",
    "bias": True,
    "bias_var": 1.0,
    "optimizer": "sgld",
    "sgld_step_version": 2,
    "member_noise": True,
    "dtype": "float32",
    "device": "auto",
    # unused by the toy task, but required fields of every experiment
    "linear_teacher": {"n_features": 8, "n_latents": 3, "latent_min": -1.0, "latent_max": 1.0},
    "object_action": {"grid_size": 3, "max_objects": 2},
    "what_where": {"n_motifs": 4},
    "log_int": 500,
    "save_int": 5000,
    "monitor_int": 5000,
    "monitor_bins": 10,
    "monitor_shuffles": 2,
    "seeds": {"data": 0, "net": 0, "train": 0},
}


def _short(**sets) -> dict[str, Any]:
    """A tuning run: B = 4 members, 20000 steps, ten samples along the chain."""
    schedule = {"B": 4, "n_epochs": 20000, "sample_start": 2000, "sample_int": 2000}
    return {**TUNE_BASE, **schedule, **sets}


def _long(**sets) -> dict[str, Any]:
    """A run three times as long: 60000 steps, ten samples."""
    schedule = {"B": 4, "n_epochs": 60000, "sample_start": 6000, "sample_int": 6000}
    return {**TUNE_BASE, **schedule, **sets}


def _with_strong_neg(neg: float) -> list[list]:
    """The PI's three activation settings, then id and tanh at neg_lambda `neg` (unless that is
    the PI's own 1)."""
    extra = [] if neg == 1.0 else [["id", neg], ["tanh", neg]]
    return [*ACTIVATIONS, *extra]


STAGES: dict[str, list[Run]] = {
    # The first look: weight_lambda 1e-4, rate_lambda 10 at two steps.
    "probe": [
        Run(
            f"beta1000_lr{lr:g}",
            _short(beta=1e3, lr=lr, weight_lambda=1e-4, rate_lambda=10.0),
            TWO_LAMBDA_AXES,
        )
        for lr in (1e-4, 1e-3)
    ],
    # weight_lambda 1e-4 at the rate stage's beta 1e4, h 0.5 and 60000 steps, to compare with
    # its rate_lambda 10 run (weight_lambda 1) at the same beta.
    "probe_beta1e4": [
        Run(
            "wl1e-4_rate10",
            _long(beta=1e4, lr=0.5 / N_TUNE, weight_lambda=1e-4, rate_lambda=10.0),
            TWO_LAMBDA_AXES,
        )
    ],
    # The step at the stiffest candidate (rate_lambda 1e3, weight_lambda 1), at two temperatures:
    # the rate term's curvature on b is rate_lambda / beta in the loss, so h rate_lambda / beta < 2.
    "lr": [
        Run(
            f"beta{beta:g}_h{h:g}",
            _short(beta=beta, lr=h / N_TUNE, weight_lambda=1.0, rate_lambda=1e3),
            TWO_LAMBDA_AXES,
        )
        for beta, steps in ((1e3, (0.05, 0.2, 0.8)), (1e4, (0.5, 2.0)))
        for h in steps
    ],
    # The rate_lambda scan at weight_lambda 1 and beta 1e4, 60000 steps. Beside the PI's three
    # activation settings, id and tanh with neg_lambda = 10 rate_lambda, where the negativity
    # penalty outweighs the rate penalty. The step keeps h max(rate, neg) / beta <= 0.2.
    "rate": [
        Run(
            f"rate{r:g}",
            _long(
                beta=1e4,
                lr=min(0.5, 0.2 * 1e4 / (10 * r)) / N_TUNE,
                weight_lambda=1.0,
                rate_lambda=r,
            ),
            {SPECTRA: [TWO_LAMBDA], ACTIVATION: _with_strong_neg(10 * r)},
        )
        for r in (0.1, 1.0, 10.0, 100.0, 1000.0)
    ],
    # Harder positivity at rate_lambda 1e3: neg_lambda 1e4 and 1e5 at beta 1e5 (h neg / beta =
    # 0.2), against the rate stage's neg_lambda 1e4 at beta 1e4.
    "neg": [
        Run(
            f"beta1e5_neg{neg:g}",
            _long(beta=1e5, lr=0.2 * 1e5 / neg / N_TUNE, weight_lambda=1.0, rate_lambda=1e3),
            {SPECTRA: [TWO_LAMBDA], ACTIVATION: [["id", neg], ["tanh", neg]]},
        )
        for neg in (1e4, 1e5)
    ],
    # Every spectrum at B = 8 (the seed-similarity null needs members): the preset's values
    # (beta 1e4, the PI's neg_lambda 1) and the strong-positivity alternative (beta 1e5,
    # neg_lambda 1e5 = 100 rate_lambda), both at rate_lambda 1e3, weight_lambda 1 and h = 0.2.
    "spectra": [
        Run(
            f"{name}_{variant}",
            # no monitor: the MIR needs two sectors, and iso has one
            _long(
                B=8, beta=beta, lr=0.2 / N_TUNE, weight_lambda=1.0, rate_lambda=1e3, monitor_int=0
            ),
            {SPECTRA: [spectrum], ACTIVATION: activations},
        )
        for name, spectrum in SPECTRA_BY_NAME.items()
        for variant, beta, activations in (
            ("preset", 1e4, ACTIVATIONS),
            ("neg1e5", 1e5, [["id", 1e5], ["relu", 0.0], ["tanh", 1e5]]),
        )
    ],
    # The PI's final values (beta 1e5, neg_lambda 1e5 for id and tanh, rate_lambda 1e3,
    # weight_lambda 1, h = 0.2) on the two-lambda spectrum at B = 8, run far past the spectra
    # stage's 60000 steps to find where the measures plateau. One run per activation setting,
    # so the three can train in parallel (`--only`).
    "final": [
        Run(
            f"two-lambda_{phi}",
            {
                **TUNE_BASE,
                "B": 8,
                "n_epochs": FINAL_STEPS,
                "sample_start": FINAL_STEPS // 20,
                "sample_int": FINAL_STEPS // 20,
                "log_int": 1000,
                "save_int": FINAL_STEPS // 20,
                "monitor_int": 0,
                "beta": 1e5,
                "lr": 0.2 / N_TUNE,
                "weight_lambda": 1.0,
                "rate_lambda": 1e3,
            },
            {SPECTRA: [TWO_LAMBDA], ACTIVATION: [[phi, neg]]},
        )
        for phi, neg in (("id", 1e5), ("relu", 0.0), ("tanh", 1e5))
    ],
}


# ------------------------------------------------------------------------------------- I/O
def run_root(root: Path, stage: str, run: Run) -> Path:
    return root / stage / run.name


def run_experiment(run: Run) -> ExpConfig:
    """The run's experiment: `TUNE_BASE` with the run's overrides and axes, validated."""
    tree = {**TUNE_BASE, **run.sets, "description": f"toy_tune run {run.name}", "axes": run.axes}
    return ExpConfig.model_validate(tree)


def train_run(root: Path, stage: str, run: Run, log: Callable[[str], None]) -> ExpConfig:
    """Train every setting of the run that is not done; record each one's wall time."""
    exp = run_experiment(run)
    directory = run_root(root, stage, run)
    init_root(exp, directory)
    for setting in expand(exp):
        if setting_status(directory, exp, setting) == "done":
            continue
        start = time.perf_counter()
        run_setting(exp, setting.index, directory, log=log)
        wall = time.perf_counter() - start
        (setting_dir(directory, setting) / WALL_FILE).write_text(json.dumps({"seconds": wall}))
        log(f"{run.name} setting {setting.index}: {wall:.0f} s")
    return exp


def _read_cache(path: Path) -> dict[str, dict]:
    return json.loads(path.read_text()) if path.exists() else {}


def measure_run(root: Path, stage: str, run: Run) -> list[dict]:
    """The rows of every setting of a trained run, from the cache where its hash matches."""
    exp = run_experiment(run)
    directory = run_root(root, stage, run)
    cache_file = directory / MEASURES_FILE
    cache = _read_cache(cache_file)
    rows = []
    for setting in expand(exp):
        cfg = setting_config(exp, setting)
        key = f"{train_hash(cfg)}:{MEASURE_VERSION}"
        if key not in cache:
            cache[key] = measure_setting(setting_dir(directory, setting))
            cache_file.write_text(json.dumps(cache, indent=1))
        rows.append({"run": run.name, "index": setting.index, **cache[key]})
    return rows


def measure_setting(directory: Path) -> dict:
    """Read one trained setting and measure it (`setting_row`)."""
    run = load_toy_run(directory)
    net, history = load_trained(
        directory, run.cfg, resolve_device(run.cfg), resolve_dtype(run.cfg.dtype)
    )
    samples = [(s.epoch, sample_net(run.cfg, s)) for s in load_samples(directory, run.cfg)]
    wall_file = directory / WALL_FILE
    wall = json.loads(wall_file.read_text())["seconds"] if wall_file.exists() else math.nan
    return setting_row(run.cfg, run.dataset, net, run_measures(run), samples, history) | {
        "wall_seconds": wall
    }


# ---------------------------------------------------------------------------------- analysis
def _mean_se(values: list[float]) -> tuple[float, float, int]:
    """(mean, SE, number of non-finite values left out) over the finite values."""
    t = torch.tensor(values, dtype=torch.float64)
    finite = t[torch.isfinite(t)]
    dropped = len(t) - len(finite)
    if len(finite) < 2:
        return (finite.mean().item() if len(finite) else math.nan), math.nan, dropped
    return finite.mean().item(), (finite.std() / math.sqrt(len(finite))).item(), dropped


def temperature_ratio(history: dict, step: float, beta: float) -> list[float]:
    """Per member: beta * mean(param_msd) / (2 h) over the last half of the logged steps.
    `SGLD.last_msd / (2 h)` is a step's effective temperature, which approaches 1 / beta for a
    small step on a flat loss: the ratio is 1 at the nominal temperature and grows with the
    drift term and the minibatch gradient noise."""
    msd = torch.tensor(history["param_msd"], dtype=torch.float64)  # (logs, B)
    late = msd[msd.shape[0] // 2 :]
    return (beta * late.mean(dim=0) / (2 * step)).reshape(-1).tolist()


def temperature_windows(history: dict, step: float, beta: float, edges: list[int]) -> list[float]:
    """beta * mean(param_msd) / (2 h), over members and the logged steps in each window
    (edges[k-1], edges[k]] (the first window starts at step 0): `temperature_ratio` along the
    run, so a chain that relaxes slowly shows it as a drift."""
    epochs = torch.tensor(history["epoch"], dtype=torch.float64)
    msd = torch.tensor(history["param_msd"], dtype=torch.float64).reshape(len(epochs), -1)
    out = []
    for lo, hi in zip([0, *edges[:-1]], edges, strict=True):
        window = (epochs > lo) & (epochs <= hi)
        out.append((beta * msd[window].mean() / (2 * step)).item() if window.any() else math.nan)
    return out


def eval_parts(cfg: Config, dataset: Dataset, net: Net) -> dict[str, list[float]]:
    """The loss parts of every member on the evaluation set, per sample as the online loss
    takes them (mse, rate_l2, neg_l2, bias_l2)."""
    with torch.no_grad():
        _, parts = compute_loss(
            net, dataset.x, dataset.y, loss_coefficients(cfg.train), make_weight_penalty(cfg, net)
        )
    return {k: v.reshape(-1).tolist() for k, v in parts.items()}


def history_is_finite(history: dict) -> bool:
    """Every number logged along the run is finite."""

    def finite(value: Any) -> bool:
        if isinstance(value, list | tuple):
            return all(finite(v) for v in value)
        if isinstance(value, int | float):
            return math.isfinite(value)
        return True

    return all(finite(v) for k, v in history.items() if not k.startswith("monitor"))


def chain_trajectory(cfg: Config, dataset: Dataset, samples: list[tuple[int, Net]]) -> dict:
    """Along the chain, per sample epoch: the member means of the eval mse, the off-block mass,
    the sector-weight ratio q^_last / q^_first (1 for a single sector), and of the per-neuron
    measures the non-negative fraction over active neurons and the mixing summary
    (`fct.toy_analysis.nonneg_fraction`, `mixing_summary`), all on the evaluation set."""
    sectors = toy_sectors(dataset)
    phi = get_phi(cfg.net.phi)
    rows = []
    for epoch, net in samples:
        net = net.to(dataset.x.device)
        W, b = toy_encoders(net)
        mse = eval_parts(cfg, dataset, net)["mse"]
        q = torch.stack([sector_weights(w, sectors) for w in W])
        rates = [hidden_rates(w, None if b is None else b[i], dataset.x, phi) for i, w in
                 enumerate(W)]  # fmt: skip
        norms = [loading_norms(w, sectors) for w in W]
        rows.append(
            {
                "epoch": epoch,
                "mse": sum(mse) / len(mse),
                "off_block": sum(off_block_mass(w, sectors) for w in W) / len(W),
                "q_ratio": (q[:, -1] / q[:, 0]).mean().item(),
                "nonneg": sum(
                    nonneg_fraction(r, active_neurons(w))[1] for r, w in zip(rates, W, strict=True)
                )
                / len(W),
                "mixing": sum(mixing_summary(n) for n in norms) / len(W),
            }
        )
    return {
        "epochs": [r["epoch"] for r in rows],
        **{k: [r[k] for r in rows] for k in rows[0] if k != "epoch"},
    }


def plateau_drift(values: list[float]) -> float:
    """(mean of the last quarter - mean of the third quarter) / |mean of the last quarter| of
    a chain trajectory: near 0 once the chain has plateaued."""
    n = len(values)
    third, last = values[n // 2 : 3 * n // 4], values[3 * n // 4 :]
    if not third or not last:
        return math.nan
    a, b = sum(third) / len(third), sum(last) / len(last)
    return (b - a) / abs(b) if b != 0 else math.nan


def _bias_medians(members: list[ToyMeasures], name: str) -> list[float]:
    out = []
    for m in members:
        ratio = getattr(m, name)
        out.append(math.nan if ratio is None else ratio.nanmedian().item())
    return out


def setting_row(
    cfg: Config,
    dataset: Dataset,
    net: Net,
    members: list[ToyMeasures],
    samples: list[tuple[int, Net]],
    history: dict,
) -> dict:
    """Every number the tuning tables report for one setting: means and SEs over members of the
    final state's measures, and the chain's plateau drifts."""
    parts = eval_parts(cfg, dataset, net)
    signal = dataset.y.square().mean().item()
    q = torch.stack([m.sector_weights for m in members]).to(torch.float64)
    q_pred = members[0].predicted_weights.to(torch.float64)
    dropped = (q / q.max(dim=1, keepdim=True).values < DROPPED_FRACTION).any(dim=1)
    trajectory = chain_trajectory(cfg, dataset, samples)

    def stat(values: list[float]) -> list[float]:
        return list(_mean_se(values))

    step = cfg.net.N * cfg.train.lr
    temperatures = temperature_windows(history, step, cfg.train.beta, trajectory["epochs"])

    return {
        "dims": cfg.data.toy_sector_dims,
        "radii": cfg.data.toy_sector_radii,
        "phi": cfg.net.phi,
        "neg_lambda": cfg.train.neg_lambda,
        "rate_lambda": cfg.train.rate_lambda,
        "weight_lambda": cfg.train.weight_lambda,
        "beta": cfg.train.beta,
        "lr": cfg.train.lr,
        "step": cfg.net.N * cfg.train.lr,
        "n_epochs": cfg.train.n_epochs,
        "B": cfg.net.B,
        "finite": history_is_finite(history),
        "signal": signal,
        "mse": stat(parts["mse"]),
        "fit": stat([v / signal for v in parts["mse"]]),
        "rate_l2": stat(parts["rate_l2"]),
        "bias_l2": stat(parts["bias_l2"]),
        "temperature_ratio": stat(temperature_ratio(history, step, cfg.train.beta)),
        "q_hat": [stat(q[:, a].tolist()) for a in range(q.shape[1])],
        "q_ratio_obs": stat((q[:, -1] / q[:, 0]).tolist()),
        "q_ratio_pred": (q_pred[-1] / q_pred[0]).item(),
        "weight_ratios": [
            stat([m.weight_ratios[a].item() for m in members]) for a in range(q.shape[1])
        ],
        "n_dropped": int(dropped.sum()),
        "off_block": stat([m.off_block_mass for m in members]),
        "mixing": stat([m.mixing_summary for m in members]),
        "anisotropy": [
            stat([m.block_anisotropy[a].item() for m in members]) for a in range(q.shape[1])
        ],
        "nonneg": stat([m.nonneg_overall for m in members]),
        "relative_negative": stat([m.relative_negative for m in members]),
        "n_silent": stat([float(m.n_silent) for m in members]),
        "b_over_bstar": stat(_bias_medians(members, "bias_ratio_predicted")),
        "b_over_bemp": stat(_bias_medians(members, "bias_ratio_required")),
        "shift": members[0].shift,
        "shift_fraction": members[0].shift_fraction,
        "prior_to_rate": 1.0 / (cfg.train.rate_lambda * cfg.train.bias_var)
        if cfg.train.rate_lambda > 0
        else math.inf,
        "trajectory": trajectory | {"temperature_ratio": temperatures},
        "drift": {k: plateau_drift(v) for k, v in trajectory.items() if k != "epochs"},
    }


# ------------------------------------------------------------------------------------ tables
def _pm(stat: list[float], digits: int = 3) -> str:
    """mean ± SE, and the number of non-finite member values left out, if any."""
    mean, se, *rest = stat
    text = f"{mean:.{digits}g}" if not math.isfinite(se) else f"{mean:.{digits}g} ± {se:.1g}"
    dropped = int(rest[0]) if rest else 0
    return text + (f" ({dropped} NaN)" if dropped else "")


def table(rows: list[dict]) -> str:
    """A markdown table of the rows, one per setting."""
    header = [
        "run", "phi", "dims/radii", "fin", "fit (mse/signal)", "q̂1/q̂0 (pred)", "dropped",
        "off-block", "mixing", "nonneg", "neg/mean abs rate", "b/b*", "b/b_emp", "shift frac",
        "prior/rate", "T_eff beta", "drift mse", "drift q", "wall s",
    ]  # fmt: skip
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        cells = [
            r["run"],
            f"{r['phi']}{'+neg' + format(r['neg_lambda'], 'g') if r['neg_lambda'] else ''}",
            f"{r['dims']}/{r['radii']}",
            "y" if r["finite"] else "NO",
            _pm(r["fit"]),
            f"{_pm(r['q_ratio_obs'])} ({r['q_ratio_pred']:.3g})",
            f"{r['n_dropped']}/{r['B']}",
            _pm(r["off_block"]),
            _pm(r["mixing"]),
            _pm(r["nonneg"]),
            _pm(r["relative_negative"]),
            _pm(r["b_over_bstar"]),
            _pm(r["b_over_bemp"]),
            f"{r['shift_fraction']:.2g}",
            f"{r['prior_to_rate']:.2g}",
            _pm(r["temperature_ratio"]),
            f"{r['drift']['mse']:+.2f}",
            f"{r['drift']['q_ratio']:+.2f}",
            f"{r['wall_seconds']:.0f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def trajectory_table(row: dict) -> str:
    """A markdown table of one setting's chain, one line per posterior sample: member means of
    the fit, q^1/q^0, the off-block mass, the non-negative fraction and the mixing, and T_eff
    beta over the steps since the previous sample."""
    t = row["trajectory"]
    lines = [
        "| step | fit (mse/signal) | q̂1/q̂0 | off-block | nonneg | mixing | T_eff beta |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, epoch in enumerate(t["epochs"]):
        lines.append(
            f"| {epoch} | {t['mse'][k] / row['signal']:.3g} | {t['q_ratio'][k]:.3f} | "
            f"{t['off_block'][k]:.4f} | {t['nonneg'][k]:.4f} | {t['mixing'][k]:.3f} | "
            f"{t['temperature_ratio'][k]:.3f} |"
        )
    return "\n".join(lines)


def null_table(directory: Path, n_rotations: int = 50, seed: int = 0) -> str:
    """Seed similarity against its rotation null for one trained setting, per sector."""
    run = load_toy_run(directory)
    result = rotation_null_similarity(run.W, run.sectors, n_rotations=n_rotations, seed=seed)
    B = run.W.shape[0]
    off = ~torch.eye(B, dtype=torch.bool)
    # each member's gauge reference: its own Gram with gauge-random neurons
    refs = [gauge_reference(W, run.sectors, n_rotations=n_rotations, seed=seed + b) for b, W in
            enumerate(run.W)]  # fmt: skip
    lines = [
        (
            "| sector | d | between seeds | rotation null | between - null | self-rotation | "
            "gauge reference | self - reference | members below ref - 2 sd |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for a, d in enumerate(run.sectors.dims):
        between = _mean_se(result.between[:, :, a][off].tolist())
        null = _mean_se(result.null[:, :, a][off].tolist())
        excess = _mean_se((result.between - result.null)[:, :, a][off].tolist())
        own = torch.diagonal(result.null[:, :, a])
        ref = torch.stack([r.mean[a] for r in refs])
        ref_sd = torch.stack([r.sd[a] for r in refs])
        below = int((own < ref - 2 * ref_sd).sum())
        lines.append(
            f"| {a} | {d} | {_pm(list(between))} | {_pm(list(null))} | {_pm(list(excess))} | "
            f"{_pm(list(_mean_se(own.tolist())))} | {_pm(list(_mean_se(ref.tolist())))} | "
            f"{_pm(list(_mean_se((own - ref).tolist())))} | {below}/{B} |"
        )
    note = (
        f"\n\n{n_rotations} Haar rotations per sector (seed {seed}); B = {B}; final states. "
        f"between, null and their difference: SEs over the {int(off.sum())} ordered pairs, "
        "which are not independent, so they are optimistic. Self-rotation, reference and their "
        "difference: SEs over the members; each member's reference is the mean over 20 gauge "
        "draws Q W, Q Haar in O(N)."
    )
    return "\n".join(lines) + note


# The measuring code a cached row was computed with: fct.toy_analysis, fct.train (the loss,
# the readers and the samples the measures call) and this script's measuring functions. A
# change to any of them measures every setting again.
MEASURE_VERSION = hashlib.sha256(
    "".join(
        [inspect.getsource(fct.toy_analysis), inspect.getsource(fct.train)]
        + [
            inspect.getsource(f)
            for f in (
                measure_setting,
                setting_row,
                eval_parts,
                chain_trajectory,
                temperature_ratio,
                temperature_windows,
                plateau_drift,
                history_is_finite,
                _mean_se,
                _bias_medians,
            )
        ]
    ).encode()
).hexdigest()[:12]


# --------------------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["run", "table", "trajectory", "null"])
    parser.add_argument("stage", choices=sorted(STAGES))
    parser.add_argument("run_name", nargs="?")
    parser.add_argument("index", nargs="?", type=int)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--only", help="run: train this run of the stage alone (for parallel runs)")
    args = parser.parse_args(argv)
    runs = STAGES[args.stage]
    if args.command == "run" and args.only is not None:
        runs = [r for r in runs if r.name == args.only]
        if not runs:
            raise SystemExit(f"no run {args.only!r} in stage {args.stage!r}")
    if args.command == "run":
        for run in runs:
            train_run(args.root, args.stage, run, log=lambda s: print(s, flush=True))
        print(table([row for run in runs for row in measure_run(args.root, args.stage, run)]))
    elif args.command == "table":
        print(table([row for run in runs for row in measure_run(args.root, args.stage, run)]))
    elif args.command == "trajectory":
        for run in runs:
            for row in measure_run(args.root, args.stage, run):
                print(f"\n{run.name}, setting {row['index']} ({row['phi']}):\n")
                print(trajectory_table(row))
    else:
        names = [r.name for r in runs]
        if args.run_name not in names or args.index is None:
            raise SystemExit(
                f"null needs RUN and INDEX: RUN one of {names} of stage {args.stage!r}, got "
                f"{args.run_name!r} and {args.index!r}"
            )
        run = runs[names.index(args.run_name)]
        settings = expand(run_experiment(run))
        if not 0 <= args.index < len(settings):
            raise SystemExit(f"INDEX must be in 0..{len(settings) - 1}, got {args.index}")
        print(null_table(setting_dir(run_root(args.root, args.stage, run), settings[args.index])))


if __name__ == "__main__":
    main()
