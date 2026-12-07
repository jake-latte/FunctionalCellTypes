"""Figures of the toy notebook: single-panel `plot_*` functions that draw into an axis (a new
figure only when none is given) and `fig_*` functions that assemble them, in `fct.draw`'s style.

Nothing here reads files or computes beyond what drawing needs; the numbers come from
`fct.toy_stats` and `fct.toy_analysis`. Arrays are (T or S, B) with one column per member: each
member is a thin line in its own colour, the member mean a thick black line, with the standard
error over members as a band where one is drawn.
"""

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from fct.draw import FIG_WIDTH, LAYER_COLORS, ArrayLike, _get_ax, _np, _styled

MEAN_COLOR = "#0b0b0b"
PREDICTION_COLOR = "#7f7f7f"
MEASURED_COLOR = LAYER_COLORS[0]
MIR_COLORS = {"raw": LAYER_COLORS[0], "corrected": LAYER_COLORS[2], "chance": "#7f7f7f"}
DIVERGING = "RdBu_r"
PANEL = 3.2  # inches per small panel


def member_color(member: int) -> str:
    return LAYER_COLORS[member % len(LAYER_COLORS)]


def _mean_sem(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and SE over the member axis (the last), NaN-aware; SE 0 for one member."""
    n = np.sum(np.isfinite(values), axis=-1)
    mean = np.nanmean(values, axis=-1)
    sd = np.nanstd(values, axis=-1, ddof=1) if values.shape[-1] > 1 else np.zeros_like(mean)
    return mean, sd / np.sqrt(np.maximum(n, 1))


def _positive(values: np.ndarray) -> bool:
    finite = values[np.isfinite(values)]
    return finite.size > 0 and bool(np.all(finite > 0))


def plot_member_series(
    x: ArrayLike,
    values: ArrayLike,
    ax: Axes | None = None,
    ylabel: str = "",
    log_x: bool = False,
    band: bool = True,
    color: str = MEAN_COLOR,
    label: str = "member mean",
) -> Axes:
    """values (T, B) against x (T,): each member thin, the mean thick with its SE band. The y
    axis is logarithmic when every value is positive; with `log_x` the x axis is too, and the
    points at x <= 0 (the step-0 log) are left out."""
    ax = _get_ax(ax)
    x, values = _np(x), _np(values)
    if log_x:
        kept = x > 0
        x, values = x[kept], values[kept]
    for m in range(values.shape[1]):
        ax.plot(x, values[:, m], lw=0.8, alpha=0.5, color=member_color(m))
    mean, sem = _mean_sem(values)
    ax.plot(x, mean, lw=2.5, color=color, label=label)
    if band and values.shape[1] > 1:
        ax.fill_between(x, mean - sem, mean + sem, color=color, alpha=0.2, lw=0)
    ax.set(ylabel=ylabel, yscale="log" if _positive(values) else "linear")
    if log_x:
        ax.set_xscale("log")
    ax.grid(alpha=0.25, lw=0.5)
    return ax


@_styled
def fig_loss_parts(epochs: ArrayLike, parts: Mapping[str, ArrayLike], title: str) -> Figure:
    """One panel per logged loss part (T, B) against the step, both axes logarithmic where the
    values allow."""
    n_cols = 3
    n_rows = -(-len(parts) // n_cols)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(FIG_WIDTH, 3.6 * n_rows), layout="constrained", squeeze=False
    )
    for ax, (name, values) in zip(axes.flat, parts.items(), strict=False):
        plot_member_series(epochs, values, ax=ax, log_x=True, band=False)
        ax.set_title(name)
        ax.set_xlabel("step")
    for ax in axes.flat[len(parts) :]:
        ax.set_visible(False)
    fig.suptitle(title)
    return fig


@_styled
def fig_chain_series(
    epochs: ArrayLike, series: Mapping[str, ArrayLike], title: str, references=None
) -> Figure:
    """One panel per measure (S, B) over the chain samples; `references` maps a panel to a
    horizontal reference line (a prediction)."""
    references = references or {}
    n_cols = min(3, len(series))
    n_rows = -(-len(series) // n_cols)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(FIG_WIDTH, 3.4 * n_rows), layout="constrained", squeeze=False
    )
    for ax, (name, values) in zip(axes.flat, series.items(), strict=False):
        plot_member_series(epochs, values, ax=ax)
        ax.set_yscale("linear")
        if name in references:
            ax.axhline(references[name], color=PREDICTION_COLOR, ls="--", lw=1.5, label="predicted")
        ax.set(title=name, xlabel="step")
    for ax in axes.flat[len(series) :]:
        ax.set_visible(False)
    fig.suptitle(title)
    return fig


@_styled
def fig_chain_mir(epochs: ArrayLike, mir: Mapping[str, ArrayLike], title: str) -> Figure:
    """The MIR kinds ("raw", "corrected", "chance": (S, B) each) over the chain samples."""
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, 4.5), layout="constrained")
    x = _np(epochs)
    for kind, values in mir.items():
        values = _np(values)
        for m in range(values.shape[1]):
            ax.plot(x, values[:, m], lw=0.7, alpha=0.4, color=MIR_COLORS[kind])
        mean, sem = _mean_sem(values)
        ax.errorbar(x, mean, yerr=sem, color=MIR_COLORS[kind], lw=2.5, capsize=3, label=kind)
    ax.set(xlabel="step (chain sample)", ylabel="MIR (sector groups)", ylim=(-0.05, 1.05))
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.set_title(title)
    return fig


# ------------------------------------------------------------------------------ tuning
def plot_disk_map(
    image: ArrayLike,
    extent: Sequence[float],
    ax: Axes | None = None,
    vmax: float | None = None,
    cmap: str = DIVERGING,
    centred: bool = True,
):
    """An (n, n) map over a sector's disk (NaN outside it), t_2 up; a diverging scale centred
    at 0 unless `centred` is False. Returns the image."""
    ax = _get_ax(ax)
    image = _np(image)
    finite = image[np.isfinite(image)]
    if centred:
        vmax = vmax or (float(np.abs(finite).max()) if finite.size else 1.0) or 1.0
        vmin = -vmax
    else:
        vmin = float(finite.min()) if finite.size else 0.0
        vmax = vmax or (float(finite.max()) if finite.size else 1.0)
    im = ax.imshow(image, origin="lower", extent=extent, cmap=cmap, vmin=vmin, vmax=vmax)
    radius = extent[1]
    ax.add_patch(plt.Circle((0, 0), radius, fill=False, color=PREDICTION_COLOR, lw=0.8))
    ax.set(xticks=[-radius, 0, radius], yticks=[-radius, 0, radius], aspect="equal")
    return im


@_styled
def fig_tuning_grid(
    maps: ArrayLike,
    extents: Sequence[Sequence[float]],
    row_labels: Sequence[str],
    col_titles: Sequence[str],
    title: str,
) -> Figure:
    """maps (rows, M, n, n): one row per neuron, one column per sector, each row on its own
    diverging scale (a colourbar per row)."""
    maps = _np(maps)
    n_rows, n_cols = maps.shape[:2]
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(min(FIG_WIDTH, PANEL * n_cols + 2.5), 2.9 * n_rows),
        layout="constrained",
        squeeze=False,
    )
    for row in range(n_rows):
        finite = maps[row][np.isfinite(maps[row])]
        vmax = float(np.abs(finite).max()) if finite.size else 1.0
        for col in range(n_cols):
            im = plot_disk_map(maps[row, col], extents[col], ax=axes[row, col], vmax=vmax or 1.0)
            if row == 0:
                axes[row, col].set_title(col_titles[col])
        axes[row, 0].set_ylabel(row_labels[row], fontsize=11)
        fig.colorbar(im, ax=axes[row, :], shrink=0.9, label="rate")
    fig.suptitle(title)
    return fig


@_styled
def fig_aligned_profiles(
    t: Sequence[ArrayLike], profiles: ArrayLike, sector_titles: Sequence[str], title: str
) -> Figure:
    """profiles (M, T, B): per sector, the aligned tuning profile of each member against the
    projection t (T,) of the input on the neuron's preferred direction, with the member mean
    and its SE."""
    profiles = _np(profiles)
    n = profiles.shape[0]
    fig, axes = plt.subplots(
        1, n, figsize=(min(FIG_WIDTH, 5.0 * n + 1), 4.2), layout="constrained", squeeze=False
    )
    for a, ax in enumerate(axes[0]):
        plot_member_series(t[a], profiles[a], ax=ax)
        ax.set_yscale("linear")
        ax.axhline(0, color=PREDICTION_COLOR, lw=0.8)
        ax.set(title=sector_titles[a], xlabel="input along the preferred direction", ylabel="rate")
    fig.suptitle(title)
    return fig


@_styled
def fig_disk_maps(
    maps: ArrayLike,
    extents: Sequence[Sequence[float]],
    titles: Sequence[str],
    title: str,
    centred: bool = False,
) -> Figure:
    """maps (n_panels, n, n) over sector disks, one colourbar each."""
    maps = _np(maps)
    n = maps.shape[0]
    fig, axes = plt.subplots(
        1, n, figsize=(min(FIG_WIDTH, 4.6 * n + 1), 4.2), layout="constrained", squeeze=False
    )
    for ax, image, extent, name in zip(axes[0], maps, extents, titles, strict=True):
        im = plot_disk_map(image, extent, ax=ax, cmap="viridis" if not centred else DIVERGING,
                           centred=centred)  # fmt: skip
        ax.set_title(name)
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.suptitle(title)
    return fig


# ------------------------------------------------------------------------------ matrices
def _block_lines(ax: Axes, dims: Sequence[int], rows: bool = True, cols: bool = True) -> None:
    for edge in np.cumsum(dims)[:-1]:
        if cols:
            ax.axvline(edge - 0.5, color=MEAN_COLOR, lw=1.2)
        if rows:
            ax.axhline(edge - 0.5, color=MEAN_COLOR, lw=1.2)


def plot_matrix(
    matrix: ArrayLike,
    ax: Axes | None = None,
    vmax: float | None = None,
    centred: bool = True,
    cmap: str | None = None,
):
    """A matrix as an image (rows down), diverging and centred at 0 unless `centred` is False.
    Returns the image."""
    ax = _get_ax(ax)
    matrix = _np(matrix)
    vmax = vmax or float(np.nanmax(np.abs(matrix))) or 1.0
    vmin = -vmax if centred else 0.0
    im = ax.imshow(matrix, cmap=cmap or (DIVERGING if centred else "viridis"), vmin=vmin,
                   vmax=vmax, aspect="auto", interpolation="nearest")  # fmt: skip
    return im


@_styled
def fig_covariance(
    data: ArrayLike,
    sector: ArrayLike,
    eigenvalues: ArrayLike,
    law: ArrayLike,
    dims: Sequence[int],
    title: str,
) -> Figure:
    """The data covariance in the data and the sector basis (sector blocks outlined), and its
    eigenvalues against the law's lambda_a."""
    fig, axes = plt.subplots(1, 3, figsize=(FIG_WIDTH, 4.3), layout="constrained")
    vmax = float(max(np.abs(_np(data)).max(), np.abs(_np(sector)).max()))
    for ax, matrix, name in zip(axes[:2], (data, sector), ("data basis", "sector basis S^T C S")):
        im = plot_matrix(matrix, ax=ax, vmax=vmax)
        ax.set(title=name, aspect="equal", xticks=range(len(_np(law))), yticks=range(len(_np(law))))
    _block_lines(axes[1], dims)
    fig.colorbar(im, ax=axes[:2], shrink=0.85)
    k = np.arange(1, len(_np(law)) + 1)
    axes[2].plot(k, _np(law), "s", color=PREDICTION_COLOR, ms=11, mfc="none", mew=2, label="law")
    axes[2].plot(k, _np(eigenvalues), "o", color=MEASURED_COLOR, label="sample")
    axes[2].set(title="eigenvalues", xlabel="rank", ylabel="variance", xticks=k)
    axes[2].grid(alpha=0.25, lw=0.5)
    axes[2].legend(frameon=False)
    fig.suptitle(title)
    return fig


@_styled
def fig_encoder(
    W: ArrayLike, WS: ArrayLike, dims: Sequence[int], group_sizes: Sequence[int], title: str
) -> Figure:
    """One member's effective first layer W = U / sqrt(D_in) in the data basis and W S in the
    sector basis, neurons (rows) in the given order, grouped by dominant sector (lines)."""
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH * 0.7, 7.0), layout="constrained")
    vmax = float(max(np.abs(_np(W)).max(), np.abs(_np(WS)).max()))
    for ax, matrix, name in zip(axes, (W, WS), ("W (data basis)", "W S (sector basis)")):
        im = plot_matrix(matrix, ax=ax, vmax=vmax)
        ax.set(title=name, xlabel="input coordinate", xticks=range(_np(W).shape[1]))
        for edge in np.cumsum(group_sizes)[:-1]:
            ax.axhline(edge - 0.5, color=MEAN_COLOR, lw=1.2)
    _block_lines(axes[1], dims, rows=False)
    axes[0].set_ylabel("neuron (sorted)")
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.suptitle(title)
    return fig


@_styled
def fig_member_encoders(WS: Sequence[ArrayLike], dims: Sequence[int], title: str) -> Figure:
    """Every member's W S (sector basis), rows sorted per member, on one colour scale."""
    n = len(WS)
    fig, axes = plt.subplots(1, n, figsize=(FIG_WIDTH, 5.0), layout="constrained", squeeze=False)
    vmax = float(max(np.abs(_np(w)).max() for w in WS))
    for m, (ax, matrix) in enumerate(zip(axes[0], WS, strict=True)):
        im = plot_matrix(matrix, ax=ax, vmax=vmax)
        _block_lines(ax, dims, rows=False)
        ax.set(title=f"member {m}", xticks=[], yticks=[])
    fig.colorbar(im, ax=axes[0], shrink=0.8)
    fig.suptitle(title)
    return fig


@_styled
def fig_gram(mean: ArrayLike, sem: ArrayLike, dims: Sequence[int], title: str) -> Figure:
    """The member mean of Q~ and its SE, sector blocks outlined."""
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH * 0.75, 4.6), layout="constrained")
    k = range(_np(mean).shape[0])
    im = plot_matrix(mean, ax=axes[0])
    axes[0].set(title="mean Q~ over members", xticks=k, yticks=k, aspect="equal")
    fig.colorbar(im, ax=axes[0], shrink=0.85)
    im = plot_matrix(sem, ax=axes[1], centred=False)
    axes[1].set(title="its SE", xticks=k, yticks=k, aspect="equal")
    fig.colorbar(im, ax=axes[1], shrink=0.85)
    for ax in axes:
        _block_lines(ax, dims)
    fig.suptitle(title)
    return fig


# ------------------------------------------------------------------------------ measures
@_styled
def fig_sector_weights(
    q_mean: ArrayLike,
    q_sem: ArrayLike,
    q_pred: ArrayLike,
    ratio_mean: ArrayLike,
    ratio_sem: ArrayLike,
    title: str,
) -> Figure:
    """Per sector: the measured q^_a (member mean, SE bars) beside the prediction scale * q_a,
    and the ratios q^_a / (scale q_a), predicted 1."""
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH * 0.8, 4.3), layout="constrained")
    a = np.arange(len(_np(q_mean)))
    width = 0.38
    axes[0].bar(a - width / 2, _np(q_mean), width, yerr=_np(q_sem), capsize=4,
                color=MEASURED_COLOR, label="measured q^")  # fmt: skip
    axes[0].bar(a + width / 2, _np(q_pred), width, color=PREDICTION_COLOR,
                label="toy.tex, fitted scale")  # fmt: skip
    axes[0].set(xticks=a, xlabel="sector", ylabel="q^_a = tr Q~_aa / d_a", title="sector weights")
    axes[0].legend(frameon=False)
    axes[1].errorbar(a, _np(ratio_mean), yerr=_np(ratio_sem), fmt="o", color=MEASURED_COLOR,
                     capsize=4)  # fmt: skip
    axes[1].axhline(1.0, color=PREDICTION_COLOR, ls="--")
    axes[1].set(
        xticks=a, xlabel="sector", ylabel="q^_a / (scale q_a)", title="ratios (predicted 1)"
    )
    for ax in axes:
        ax.grid(alpha=0.25, lw=0.5, axis="y")
    fig.suptitle(title)
    return fig


@_styled
def fig_mixing(per_member: Sequence[ArrayLike], title: str) -> Figure:
    """Histograms of the per-neuron cross-sector mixing (silent neurons left out): one small
    panel per member, then all members pooled."""
    values = [_np(m)[np.isfinite(_np(m))] for m in per_member]
    n = len(values) + 1
    n_cols = min(n, 5)
    n_rows = -(-n // n_cols)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(FIG_WIDTH, 2.8 * n_rows), layout="constrained", squeeze=False
    )
    bins = np.linspace(0, 1, 21)
    for m, (ax, v) in enumerate(zip(axes.flat, values, strict=False)):
        ax.hist(v, bins=bins, color=member_color(m))
        ax.set_title(f"member {m}", fontsize=12)
    pooled = axes.flat[len(values)]
    pooled.hist(np.concatenate(values), bins=bins, color=MEAN_COLOR)
    pooled.set_title("pooled", fontsize=12)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("mixing m_i")
    fig.suptitle(title)
    return fig


@_styled
def fig_bias(b: ArrayLike, b_star: ArrayLike, b_emp: ArrayLike, title: str) -> Figure:
    """The trained hidden bias of every active neuron (B, N; NaN for silent ones) against
    toy.tex's b* and the data's b^emp, one colour per member, with the line b = reference."""
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH * 0.8, 4.8), layout="constrained")
    b = _np(b)
    for ax, reference, name in zip(axes, (b_star, b_emp), ("b* = sum_a a_a |u~_a|", "b^emp")):
        reference = _np(reference)
        for m in range(b.shape[0]):
            ax.plot(reference[m], b[m], ".", color=member_color(m), alpha=0.7)
        finite = np.isfinite(reference) & np.isfinite(b)
        top = float(max(reference[finite].max(), b[finite].max(), 0.0)) if finite.any() else 1.0
        bottom = float(min(reference[finite].min(), b[finite].min(), 0.0)) if finite.any() else 0.0
        ax.plot([bottom, top], [bottom, top], "--", color=PREDICTION_COLOR, label="b = reference")
        ax.set(xlabel=name, ylabel="trained b", title=f"b against {name.split(' ')[0]}")
        ax.grid(alpha=0.25, lw=0.5)
        ax.legend(frameon=False)
    fig.suptitle(title)
    return fig


@_styled
def fig_sector_directions(
    angles: Sequence[ArrayLike], weights: Sequence[ArrayLike], title: str
) -> Figure:
    """Each member's neurons in one 2-d sector as stems at their direction angle, of length
    n_{a,i}^2 (their weight in the loading similarity): the arrangement the seeds compare."""
    n = len(angles)
    n_cols = min(n, 4)
    n_rows = -(-n // n_cols)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(FIG_WIDTH, 3.3 * n_rows),
        layout="constrained",
        subplot_kw={"projection": "polar"},
        squeeze=False,
    )
    for m, (ax, theta, w) in enumerate(zip(axes.flat, angles, weights, strict=False)):
        theta, w = _np(theta), _np(w)
        ax.vlines(theta, 0, w, color=member_color(m), lw=2)
        ax.set(title=f"member {m}", yticklabels=[])
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    fig.suptitle(title)
    return fig


@_styled
def fig_temperature(ends: ArrayLike, ratio: ArrayLike, title: str) -> Figure:
    """T_eff beta per window (W, B) against the window's end step `ends` (W,), 1 at the
    nominal temperature."""
    fig, ax = plt.subplots(figsize=(FIG_WIDTH * 0.7, 4.0), layout="constrained")
    plot_member_series(ends, ratio, ax=ax)
    ax.set_yscale("linear")
    ax.axhline(1.0, color=PREDICTION_COLOR, ls="--", label="nominal")
    ax.set(xlabel="window end (step)", ylabel="T_eff beta", title=title)
    ax.legend(frameon=False)
    return fig


@_styled
def fig_output_map(M: ArrayLike, A: ArrayLike, title: str) -> Figure:
    """Entries of every member's fitted end-to-end map A (B, D, K) against those of M (D, K)."""
    fig, ax = plt.subplots(figsize=(5.5, 5.0), layout="constrained")
    M, A = _np(M), _np(A)
    for m in range(A.shape[0]):
        ax.plot(M.ravel(), A[m].ravel(), ".", color=member_color(m), alpha=0.7)
    edge = float(np.abs(M).max()) * 1.1
    ax.plot([-edge, edge], [-edge, edge], "--", color=PREDICTION_COLOR)
    ax.set(xlabel="M entry", ylabel="fitted A entry", title=title, aspect="equal")
    ax.grid(alpha=0.25, lw=0.5)
    return fig
