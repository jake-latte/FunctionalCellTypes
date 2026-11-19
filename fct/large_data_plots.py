"""Figures and tables of the large-data notebook (the plotting layer: it takes what
`fct.large_data_view` returns and draws it; nothing here reads files or computes a statistic
beyond what a mark needs).

A `plot_*` function draws into the axes it is given and makes a figure only when it gets none,
so a panel drops into a larger figure unchanged. Every `plot_*` returns its figure; `*_table`
functions return markdown.

A measure that is undefined, or that rests on a chain too short for it, is shown, never left
out: an undefined panel carries the reason from `fct.mixing` as text, and a row with
`ShortChainWarning`s is marked in each figure and listed under its table.
"""

from __future__ import annotations

import math
import textwrap
from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from fct.large_data import POSITIVE_STATISTICS, SIGNED_STATISTICS, DataSpectra, PhiScaling
from fct.large_data_view import (
    Baseline,
    LargeDataSetting,
    LossCurves,
    MixingRow,
    PairwiseEnergy,
    Predictions,
    SampleObservables,
    sampling_window_relaxations,
)
from fct.samples import sample_epochs

TRAIN_COLOUR, TEST_COLOUR, WARN_COLOUR, GREY = "#1f6fb4", "#d9620c", "#b3261e", "#6b6b6b"
RHAT_CRITERION = 1.01  # Vehtari et al. 2021: pass if below
SLOPES_SHOWN = (0.0, 0.5, -0.5)  # reference slopes of the Phi plot: O(1), then two contrasts
STAT_LABELS = {
    "diag_mean": "diagonal mean  tr(Phi) / P",
    "diag_std": "diagonal std",
    "offdiag_mean": "off-diagonal mean",
    "offdiag_std": "off-diagonal std",
    "fro_over_P": "||Phi||_F / P",
    "lambda_max_over_P": "lambda_max(Phi) / P",
}
REFERENCE_STYLES = {0.0: ("-", "#2b8a3e"), 0.5: ("--", "#8e44ad"), -0.5: (":", "#c0392b")}


def _grid(axes, n_rows: int, n_cols: int, panel: tuple[float, float]) -> tuple[Figure, np.ndarray]:
    """The given axes (any iterable, flattened) with their figure, or a new n_rows x n_cols
    grid of panels of the size `panel` (inches)."""
    if axes is None:
        fig, grid = plt.subplots(
            n_rows,
            n_cols,
            figsize=(panel[0] * n_cols, panel[1] * n_rows),
            squeeze=False,
            layout="constrained",
        )
        return fig, grid.ravel()
    flat = np.atleast_1d(np.asarray(axes, dtype=object)).ravel()
    if flat.size < n_rows * n_cols:
        raise ValueError(f"need {n_rows * n_cols} axes, got {flat.size}")
    return flat[0].figure, flat


def _single(ax: Axes | None, size: tuple[float, float] = (6.0, 3.8)) -> tuple[Figure, Axes]:
    if ax is None:
        return plt.subplots(figsize=size, layout="constrained")
    return ax.figure, ax


def _note(ax: Axes, text: str, width: int = 36, colour: str = GREY) -> None:
    """`text`, wrapped, in the middle of the axes: how an undefined panel says why."""
    ax.text(
        0.5,
        0.5,
        textwrap.fill(text, width),
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=8,
        color=colour,
    )


def _hide_rest(flat: np.ndarray, used: int) -> None:
    for ax in flat[used:]:
        ax.set_visible(False)


def title_figure(fig: Figure, text: str) -> Figure:
    """`fig` with `text` as its overall title (small, above the panels); returns `fig`."""
    fig.suptitle(text, fontsize=10)
    return fig


def spread_dims(n_out: int, n: int) -> list[int]:
    """`n` output dimensions evenly spaced over 0..n_out-1 (fewer when n_out < n)."""
    if n_out < 1 or n < 1:
        raise ValueError(f"need n_out >= 1 and n >= 1, got {n_out} and {n}")
    return sorted({round(v) for v in np.linspace(0, n_out - 1, min(n, n_out))})


# --------------------------------------------------------------------------- the settings


def setting_title(setting: LargeDataSetting) -> str:
    """'N = 64  (P = 128, D = 64, P/N = 2, P/D = 2)': the width, the sizes and the realised
    ratios, to head each setting's figures."""
    return (
        f"N = {setting.N}  (P = {setting.P}, D = {setting.D}, "
        f"P/N = {setting.nu:.3g}, P/D = {setting.alpha:.3g})"
    )


def settings_table(settings: Sequence[LargeDataSetting]) -> str:
    """A markdown table of the settings: index, N, P, D, the realised ratios, chains B, samples
    per chain, the sampling window in relaxation times of the slowest prior mode, and the state
    of training. A config that draws no samples shows '-' for the last two numbers."""
    head = (
        "| index | N | P | D | P/N | P/D | B | samples per chain | window (relaxation times) "
        "| status |\n|---|---|---|---|---|---|---|---|---|---|"
    )
    lines = [head]
    for s in settings:
        tc = s.cfg.train
        n_samples = len(sample_epochs(tc))
        window = f"{sampling_window_relaxations(s.cfg):.3g}" if n_samples else "-"
        cells = [
            s.index,
            s.N,
            s.P,
            s.D,
            f"{s.nu:.3g}",
            f"{s.alpha:.3g}",
            s.cfg.net.B,
            n_samples or "-",
            window,
            s.status,
        ]
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- (a) data spectra


def _positive(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """(1-based index, value, number dropped) of the entries above 0: a log axis cannot show
    zeros, so the count of those left out goes in the label."""
    keep = values > 0
    return np.flatnonzero(keep) + 1, values[keep], int((~keep).sum())


def plot_data_spectra(spectra: DataSpectra, axes=None) -> Figure:
    """Two panels: the singular values of X and of Y, and the magnitudes omega of the
    commutator C = [XX^T, YY^T]'s eigenvalues (+-i omega) with its size relative to
    ||XX^T|| ||YY^T||. Log axes; zeros cannot show there, and their number is stated."""
    fig, flat = _grid(axes, 1, 2, (4.8, 3.4))
    left, right = flat[:2]
    for values, name, colour in (
        (spectra.sv_x, "X", TRAIN_COLOUR),
        (spectra.sv_y, "Y", TEST_COLOUR),
    ):
        index, shown, dropped = _positive(np.asarray(values))
        label = name + (f" ({dropped} zero not drawn)" if dropped else "")
        left.plot(index, shown, "o-", ms=3, lw=0.8, color=colour, label=label)
    left.set(xscale="log", yscale="log", xlabel="index", ylabel="singular value")
    left.set_title("singular values of X and Y", fontsize=9)
    left.legend(frameon=False, fontsize=8)
    index, shown, dropped = _positive(np.asarray(spectra.commutator_eigs))
    right.plot(index, shown, "o", ms=3, color=GREY)
    right.set(yscale="log", xlabel="index (descending)", ylabel="|omega|")
    right.set_title(
        f"commutator [XX^T, YY^T]: {spectra.commutator_eigs.size} magnitudes", fontsize=9
    )
    zeros = f"\n{dropped} zero not drawn" if dropped else ""
    right.text(
        0.97,
        0.6,
        f"||C||_F / (||XX^T||_F ||YY^T||_F) = {spectra.commutator_size:.3g}{zeros}",
        transform=right.transAxes,
        ha="right",
        va="top",
        fontsize=8,
    )
    return fig


# --------------------------------------------------------------------------- (b) loss curves


def plot_loss_curves(curves: LossCurves, ax: Axes | None = None) -> Figure:
    """The loss of every chain over training: the mean over chains, a band from the lowest to
    the highest chain, and the window the samples are drawn in marked (log y)."""
    fig, ax = _single(ax)
    mean = curves.loss.mean(axis=0)
    ax.fill_between(
        curves.epochs,
        curves.loss.min(axis=0),
        curves.loss.max(axis=0),
        alpha=0.25,
        color=TRAIN_COLOUR,
        lw=0,
        label=f"range over {curves.loss.shape[0]} chains",
    )
    ax.plot(curves.epochs, mean, color=TRAIN_COLOUR, lw=1.4, label="mean over chains")
    if curves.sample_epochs.size:
        first, last = curves.sample_epochs[0], curves.sample_epochs[-1]
        ax.axvspan(
            first,
            last,
            color=GREY,
            alpha=0.15,
            lw=0,
            label=f"samples: {curves.sample_epochs.size} per chain, epochs {first} to {last}",
        )
    ax.set(xlabel="epoch", ylabel="loss", yscale="log")
    ax.legend(frameon=False, fontsize=8)
    return fig


# --------------------------------------------------------------------------- (c) task evidence


def plot_sample_errors(
    obs: SampleObservables, baseline: Baseline | None = None, ax: Axes | None = None
) -> Figure:
    """The train and held-out MSE of every sample of every chain, against the teacher's
    noise-free target, over the sample epochs: a thin line per chain and the mean over chains
    thick (log y). With `baseline`, two lines per colour: dashed at the error of predicting 0
    (the prior's mean output) and dotted at that of predicting each output's training mean;
    samples that have learned the task lie well below them."""
    fig, ax = _single(ax)
    for name, key, colour, zero, centre in (
        ("train", "mse", TRAIN_COLOUR, "zero_train", "mean_train"),
        ("held-out", "test_mse", TEST_COLOUR, "zero_test", "mean_test"),
    ):
        values = obs.observables[key]
        ax.plot(obs.epochs, values.T, color=colour, lw=0.5, alpha=0.5)
        ax.plot(obs.epochs, values.mean(axis=0), color=colour, lw=2, label=f"{name} (mean)")
        if baseline is not None:
            ax.axhline(
                getattr(baseline, zero), color=colour, ls="--", lw=1, label=f"predicting 0 ({name})"
            )
            ax.axhline(
                getattr(baseline, centre),
                color=colour,
                ls=":",
                lw=1.2,
                label=f"predicting the training mean ({name})",
            )
    ax.set(xlabel="sample epoch", ylabel="MSE against the noise-free target", yscale="log")
    ax.legend(frameon=False, fontsize=7)
    return fig


def plot_predictions(pred: Predictions, dims: Sequence[int], axes=None) -> Figure:
    """Predicted against true y for the output dimensions `dims`: the training inputs on the
    top row, the held-out ones below, every chain's prediction at the sample epoch
    `pred.epoch` (one colour per chain) with the identity line."""
    fig, flat = _grid(axes, 2, len(dims), (2.9, 2.9))
    colours = plt.cm.tab10(np.arange(pred.f_test.shape[0]) % 10)
    for row, (name, true, out) in enumerate(
        (("train", pred.y_train, pred.f_train), ("held-out", pred.y_test, pred.f_test))
    ):
        for col, d in enumerate(dims):
            ax = flat[row * len(dims) + col]
            for chain, colour in enumerate(colours[: out.shape[0]]):
                ax.scatter(true[:, d], out[chain, :, d], s=3, alpha=0.5, color=colour, lw=0)
            lim = [
                min(true[:, d].min(), out[..., d].min()),
                max(true[:, d].max(), out[..., d].max()),
            ]
            ax.plot(lim, lim, color="k", lw=0.8)
            ax.set_xlabel(f"true y[{d}]", fontsize=8)
            ax.set_ylabel(f"predicted ({name})", fontsize=8)
    fig.suptitle(f"sample at epoch {pred.epoch}: every chain, noise-free target", fontsize=9)
    return fig


# --------------------------------------------------------------------------- (d) mixing


def _short(row: MixingRow) -> bool:
    return bool(row.warnings)


def plot_autocorrelation(
    rows: Sequence[MixingRow], max_lag: int | None = None, axes=None, n_cols: int = 5
) -> Figure:
    """One panel per observable: the autocorrelation function of every chain (thin) and their
    mean (thick) against the lag in samples, with the mean over chains of the per-chain tau_int
    written in. The lines are the plain autocorrelation gamma_t / gamma_0; tau_int is computed
    with Stan's estimator (which shifts rho_t by 1 / (S - 1)), as the label says. A row with a
    short-chain warning has a red title; one whose tau_int is undefined says why."""
    n_rows = math.ceil(len(rows) / n_cols)
    fig, flat = _grid(axes, n_rows, n_cols, (3.0, 2.4))
    for ax, row in zip(flat, rows):
        if row.acf is None:
            _note(ax, f"undefined: {row.undefined['tau_int']}")
        else:
            lags = np.arange(row.acf.shape[1])
            top = row.acf.shape[1] // 2 if max_lag is None else min(max_lag, row.acf.shape[1] - 1)
            ax.plot(lags[: top + 1], row.acf[:, : top + 1].T, color=TRAIN_COLOUR, lw=0.5, alpha=0.5)
            ax.plot(lags[: top + 1], row.acf[:, : top + 1].mean(axis=0), color="k", lw=1.5)
            ax.axhline(0, color=GREY, lw=0.6)
            ax.text(
                0.97,
                0.95,
                f"mean tau_int = {row.tau_int.mean():.3g}\n(Stan estimator)",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=8,
            )
            ax.set_ylim(-1, 1)
        ax.set_title(
            row.name + (" (short chain)" if _short(row) else ""),
            fontsize=8,
            color=WARN_COLOUR if _short(row) else "k",
        )
        ax.set_xlabel("lag (samples)", fontsize=8)
    _hide_rest(flat, len(rows))
    return fig


def plot_ess(rows: Sequence[MixingRow], S: int, B: int, ax: Axes | None = None) -> Figure:
    """The effective sample size per chain of every observable: each chain's S / tau_int (dots)
    and the split rank-normalised multi-chain ESS divided by the B chains (diamond; the
    multi-chain ESS is a total over the B S draws), against the S draws per chain (dashed).
    Observables with a short-chain warning are red (their ESS is probably too large). An
    observable with nothing defined is marked 'undefined', and one whose multi-chain ESS alone
    is undefined gets a grey cross at S and the label 'multi-chain undefined'. Log y."""
    fig, ax = _single(ax, (max(6.0, 0.6 * len(rows) + 2), 3.8))
    for j, row in enumerate(rows):
        colour = WARN_COLOUR if _short(row) else TRAIN_COLOUR
        if row.ess is not None:
            ax.plot(np.full(row.ess.size, j), row.ess, "o", ms=3, color=colour, alpha=0.7)
        if row.multichain_ess is not None:
            ax.plot(j, row.multichain_ess / B, "D", ms=6, mfc="none", mec="k")
        elif row.ess is not None:
            ax.plot(j, S, "x", ms=6, color=GREY)
        if row.ess is None and row.multichain_ess is None:
            ax.text(j, S, "undefined", rotation=90, ha="center", va="top", fontsize=7, color=GREY)
    ax.axhline(S, color=GREY, ls="--", lw=0.8)
    ax.set_xticks(range(len(rows)), [r.name for r in rows], rotation=60, ha="right", fontsize=8)
    for tick, row in zip(ax.get_xticklabels(), rows):
        tick.set_color(WARN_COLOUR if _short(row) else "k")
    ax.set(yscale="log", ylabel="effective sample size per chain")
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=TRAIN_COLOUR, label="per chain, S / tau_int"),
        plt.Line2D([], [], marker="o", ls="", color=WARN_COLOUR, label="short-chain warning"),
        plt.Line2D([], [], marker="D", ls="", mfc="none", mec="k", label="multi-chain (split) / B"),
        plt.Line2D([], [], marker="x", ls="", color=GREY, label="multi-chain undefined"),
        plt.Line2D([], [], ls="--", color=GREY, label=f"S = {S} draws per chain"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=7, loc="best")
    return fig


def _number(value, spec: str = ".3g") -> str:
    return "undefined" if value is None else format(value, spec)


def mixing_table(rows: Sequence[MixingRow]) -> str:
    """A markdown table, one line per observable: rank-normalised split R-hat (bulk, folded
    and their maximum, with whether it is below 1.01), the multi-chain ESS, tau_int (mean over
    chains), and the number of short-chain warnings. Undefined values read 'undefined'; below
    the table every undefined measure is given with its reason and every short-chain warning
    with its text."""
    head = (
        "| observable | R-hat bulk | R-hat folded | R-hat | R-hat < 1.01 | multi-chain ESS "
        "| tau_int (mean) | short-chain warnings |\n|---|---|---|---|---|---|---|---|"
    )
    lines, notes = [head], []
    for row in rows:
        r = row.rhat
        ok = "undefined" if r is None else ("yes" if r.rhat < RHAT_CRITERION else "**no**")
        cells = [
            row.name,
            _number(None if r is None else r.bulk, ".4f"),
            _number(None if r is None else r.folded, ".4f"),
            _number(None if r is None else r.rhat, ".4f"),
            ok,
            _number(row.multichain_ess, ".1f"),
            _number(None if row.tau_int is None else row.tau_int.mean(), ".3g"),
            str(len(row.warnings)),
        ]
        lines.append("| " + " | ".join(cells) + " |")
        notes += [f"- `{row.name}`, {m} undefined: {why}" for m, why in row.undefined.items()]
        notes += [f"- `{row.name}`, short-chain warning: {w}" for w in row.warnings]
    defined = [r.rhat.rhat for r in rows if r.rhat is not None]
    summary = (
        f"R-hat is below {RHAT_CRITERION} for {sum(v < RHAT_CRITERION for v in defined)} of "
        f"{len(defined)} observables with a defined R-hat ({len(rows) - len(defined)} undefined)."
    )
    return "\n".join([*lines, "", summary, "", *notes])


def plot_qq(energy: PairwiseEnergy, ax: Axes | None = None) -> Figure:
    """The QQ plot of the pairwise energy-test p-values against the uniform quantiles, with
    the diagonal they follow under equal distributions. When the test is undefined the panel
    says why instead."""
    fig, ax = _single(ax, (4.2, 4.2))
    ax.set_title("energy test of chain pairs: p-value QQ", fontsize=9)
    if energy.undefined is not None:
        _note(ax, f"undefined: {energy.undefined}", 40)
        ax.set(xticks=[], yticks=[])
        return fig
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.8)
    ax.plot(energy.qq_uniform, energy.qq_observed, "o", ms=3.5, color=TRAIN_COLOUR)
    ax.set(
        xlabel="uniform quantile",
        ylabel="observed p-value",
        xlim=(0, 1),
        ylim=(0, 1),
        aspect="equal",
    )
    ax.text(
        0.03,
        0.97,
        f"{energy.pvalues.size} chain pairs (not independent: they share chains)\n"
        f"every {energy.thin}-th sample, {energy.n_points} points per chain",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7,
    )
    return fig


def plot_cross_chain(rows: Sequence[MixingRow], ax: Axes | None = None) -> Figure:
    """The correlation between pairs of chains at equal sample index, per observable: every
    pair (dots) and the mean with a band of two standard errors. Independent chains centre on
    0; an undefined observable is marked 'undefined'."""
    fig, ax = _single(ax, (max(6.0, 0.6 * len(rows) + 2), 3.8))
    rng = np.random.default_rng(0)  # jitter only
    for j, row in enumerate(rows):
        cc = row.cross_chain
        if cc is None:
            ax.text(
                j, 0, "undefined", rotation=90, ha="center", va="center", fontsize=7, color=GREY
            )
            continue
        ax.plot(j + rng.uniform(-0.15, 0.15, cc.pairs.size), cc.pairs, ".", color=GREY, alpha=0.5)
        ax.errorbar(j, cc.mean, 2 * cc.se, fmt="o", color=TRAIN_COLOUR, capsize=3, ms=5)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(len(rows)), [r.name for r in rows], rotation=60, ha="right", fontsize=8)
    ax.set(ylabel="correlation between chains", ylim=(-1, 1))
    ax.set_title("cross-chain correlation: mean +- 2 SE, and every pair", fontsize=9)
    return fig


def _colours(n: int) -> np.ndarray:
    """n distinct colours: tab10 up to 10, then a continuous map, so none repeats."""
    return plt.cm.tab10(np.arange(n)) if n <= 10 else plt.cm.turbo(np.linspace(0, 1, n))


def plot_initial_forgetting(
    rows: Sequence[MixingRow], epochs: np.ndarray, B: int, ax: Axes | None = None
) -> Figure:
    """The correlation over chains of each observable with its value at the chain's initial
    state, against the sample epoch, with a band of one standard error. Only the samples after
    the burn-in are shown, so a decay from 1 is not visible: the figure checks that the
    correlation is consistent with 0, the grey band being the +-2 / sqrt(B - 1) a correlation of
    B independent pairs stays within. Observables with no defined correlation are named in the
    legend as undefined."""
    fig, ax = _single(ax, (7.5, 3.8))
    colours = _colours(len(rows))
    bound = 2 / math.sqrt(B - 1)
    ax.axhspan(-bound, bound, color=GREY, alpha=0.15, lw=0, label="+-2 / sqrt(B - 1) about 0")
    for row, colour in zip(rows, colours):
        init = row.initial
        if init is None:
            ax.plot([], [], color=colour, ls=":", label=f"{row.name} (undefined)")
            continue
        ax.plot(epochs, init.r, color=colour, lw=1.2, label=row.name)
        ax.fill_between(epochs, init.r - init.se, init.r + init.se, color=colour, alpha=0.12, lw=0)
    ax.axhline(0, color="k", lw=0.6)
    ax.set(xlabel="sample epoch", ylabel="correlation with the initial state", ylim=(-1.05, 1.05))
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    return fig


# --------------------------------------------------------------------------- (e) Phi against N


def _reference_lines(ax: Axes, N: np.ndarray, values: np.ndarray) -> None:
    """The slopes of `SLOPES_SHOWN` through the geometric centre of the data."""
    x0, y0 = np.exp(np.mean(np.log(N))), np.exp(np.mean(np.log(values)))
    grid = np.geomspace(N.min(), N.max(), 20)
    labels = {0.0: "slope 0 (O(1))", 0.5: "slope +1/2", -0.5: "slope -1/2"}
    for b in SLOPES_SHOWN:
        style, colour = REFERENCE_STYLES[b]
        ax.plot(grid, y0 * (grid / x0) ** b, ls=style, color=colour, lw=1, label=labels[b])


def plot_phi_scaling(scaling: PhiScaling, axes=None) -> Figure:
    """The `phi_summary` statistics against the width N, on log axes for the positive ones:
    mean over chains and samples with error bars of one chain SE, the reference slopes 0
    (O(1)), +1/2 and -1/2 through the centre of the data, and in each title the fitted slope
    with its 95% Student-t interval. The signed off-diagonal mean is on a linear y axis against
    0."""
    names = (*POSITIVE_STATISTICS, *SIGNED_STATISTICS)
    fig, flat = _grid(axes, 2, 3, (4.0, 3.2))
    for ax, name in zip(flat, names):
        values, ses = scaling.values[name], scaling.ses[name]
        ax.errorbar(scaling.N, values, ses, fmt="o", color="k", capsize=3, ms=4, zorder=3)
        ax.set_xscale("log")
        ax.set_xlabel("N")
        if name in scaling.slopes:
            _reference_lines(ax, scaling.N, values)
            lo, hi = scaling.slope_intervals[name]
            ax.set_yscale("log")
            ax.set_title(
                f"{STAT_LABELS[name]}\nslope {scaling.slopes[name][0]:+.2f}  95% [{lo:+.2f}, {hi:+.2f}]",
                fontsize=8,
            )
        else:
            ax.axhline(0, color=GREY, lw=0.8)
            ax.set_title(f"{STAT_LABELS[name]}\n(linear axis)", fontsize=8)
    flat[0].legend(frameon=False, fontsize=7)
    return fig


def slope_table(scaling: PhiScaling) -> str:
    """A markdown table of the fitted log-log slopes: slope, standard error, the 95% Student-t
    interval (`PhiScaling.slope_intervals`) and whether it contains 0 (O(1)), +1/2 and -1/2."""
    head = (
        "| statistic | slope | SE | 95% interval | contains 0 | contains +1/2 | contains -1/2 |\n"
        "|---|---|---|---|---|---|---|"
    )
    lines = [head]
    for name in POSITIVE_STATISTICS:
        slope, se = scaling.slopes[name]
        lo, hi = scaling.slope_intervals[name]
        inside = ["yes" if lo <= b <= hi else "no" for b in SLOPES_SHOWN]
        lines.append(
            f"| {name} | {slope:+.3f} | {se:.3f} | [{lo:+.3f}, {hi:+.3f}] | "
            + " | ".join(inside)
            + " |"
        )
    lines += [
        "",
        f"Student t quantile {scaling.t_quantile:.2f} ({scaling.N.size - 2} degrees of freedom).",
    ]
    return "\n".join(lines)
