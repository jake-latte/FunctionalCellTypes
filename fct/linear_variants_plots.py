"""Figures and tables of the linear-variants notebook (the plotting layer: it draws what
`fct.linear_variants_view` returns; nothing here reads files or computes a statistic beyond what
a mark needs).

A `plot_*` function draws into the axes it is given and makes a figure only when it gets none,
so a panel drops into a larger figure unchanged; it returns its figure. A `*_table` function
returns markdown. The panels shared with the large-data notebook (loss curves, sample errors,
predictions, data spectra) are `fct.large_data_plots`'.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from fct import large_data_plots as lp
from fct import linear_variants_view as vv
from fct.large_data_view import Predictions, SampleObservables
from fct.samples import sample_epochs
from fct.tuning import tuning_curves

POST_COLOUR, PRIOR_COLOUR, MF_COLOUR, GREY = "#1f6fb4", "#9a9a9a", "#2b8a3e", "#6b6b6b"
KERNEL_NAMES = ("XXᵀ", "YYᵀ", "Φ (samples)", "Φ (mean field)")


def _grid(axes, n_rows: int, n_cols: int, panel: tuple[float, float]) -> tuple[Figure, np.ndarray]:
    """The given axes, flattened, with their figure, or a new grid of n_rows x n_cols panels."""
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


def _row(cells: Sequence) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def _table(head: Sequence[str], rows: Sequence[Sequence]) -> str:
    return "\n".join([_row(head), _row(["---"] * len(head)), *map(_row, rows)])


def _pm(mean: float, se: float, spec: str = ".4f") -> str:
    return f"{mean:{spec}} ± {se:{spec[:-1] + 'g'}}" if math.isfinite(se) else f"{mean:{spec}}"


def _distance(d: vv.RelativeDistance, spec: str = ".4f") -> str:
    """'0.0113 [0.0075, 0.0140], z 2.1': the debiased distance, its interval and z = d² / SE(d²)
    (`fct.linear_variants_view.RelativeDistance`)."""
    lo, hi = d.interval
    return f"{d.estimate:{spec}} [{lo:{spec}}, {hi:{spec}}], z {d.z:.1f}"


def plot_distances(
    ax: Axes, N: np.ndarray, distances: Sequence[vv.RelativeDistance], colour: str, label: str
) -> None:
    """Debiased distances against N with their intervals. One whose interval excludes 0 is a
    filled marker at the estimate with the interval as its bar; one consistent with 0 is an open
    marker at the interval's upper end with a downward arrow (an upper bound); one whose upper
    end is 0 too (d² + INTERVAL_SE SE < 0) is marked "≤ 0" at the bottom of the axes, since it
    has no extent to draw. An interval is never drawn as zero width."""
    est = np.array([d.estimate for d in distances])
    lo, hi = np.array([d.interval for d in distances]).T
    resolved = np.array([d.resolved for d in distances])
    bound = ~resolved & (hi > 0)
    if resolved.any():
        ax.errorbar(N[resolved], est[resolved],
                    yerr=[est[resolved] - lo[resolved], hi[resolved] - est[resolved]],
                    fmt="s", color=colour, capsize=2,
                    label=f"{label} (d² ± {vv.INTERVAL_SE:g} SE)")  # fmt: skip
    if bound.any():
        ax.errorbar(N[bound], hi[bound], yerr=0.25 * hi[bound], uplims=True, fmt="s", mfc="none",
                    color=colour, capsize=2,
                    label=f"{label}: consistent with 0 (upper bound)")  # fmt: skip
    for n in N[~resolved & ~bound]:
        ax.annotate("≤ 0", (n, 0.02), xycoords=("data", "axes fraction"), color=colour,
                    ha="center", fontsize=7)  # fmt: skip


def _width_axis(ax: Axes, N: np.ndarray) -> None:
    """A log axis in N labelled at the widths themselves."""
    ax.set_xscale("log")
    ax.set_xticks(N, [str(n) for n in N])
    ax.minorticks_off()


def setting_title(s: vv.VariantSetting) -> str:
    """'(i), N = 128 (P = 256, D = 16, γ = 0.125)'."""
    D_out = s.cfg.data.D_in
    return f"{s.task}, N = {s.N}  (P = {s.P}, D = {s.D_in}, γ = D/N = {D_out / s.N:.3g})"


def settings_table(settings: Sequence[vv.VariantSetting]) -> str:
    """Every setting: index, task, teacher, half-widths, N, P, D, γ, chains, samples, status."""
    rows = [
        [
            s.index,
            s.task,
            s.cfg.data.teacher,
            ", ".join(f"{a:g}" for a in s.half_widths),
            s.N,
            s.P,
            s.D_in,
            f"{s.cfg.data.D_in / s.N:.3g}",
            s.cfg.net.B,
            len(sample_epochs(s.cfg.train)),
            s.base.status,
        ]
        for s in settings
    ]
    head = ["index", "task", "teacher", "half-widths", "N", "P", "D", "γ", "B", "samples", "status"]
    return _table(head, rows)


# --------------------------------------------------------------------------- 1. solved?


def error_observables(a: vv.Analysis) -> SampleObservables:
    """The per-sample errors in the form `fct.large_data_plots.plot_sample_errors` draws."""
    return SampleObservables(
        a.reduction.epochs,
        {"mse": a.errors.single_train, "test_mse": a.errors.single_test},
        {},
    )


def plot_sample_errors(a: vv.Analysis, ax: Axes | None = None) -> Figure:
    """Every sample's train and held-out mse with the two baselines, and the posterior mean's
    held-out mse as a horizontal band (± 2 SE)."""
    fig = lp.plot_sample_errors(error_observables(a), a.errors.baseline, ax)
    ax = fig.axes[0] if ax is None else ax
    e = a.errors
    ax.axhspan(
        e.post_test - 2 * e.post_test_se,
        e.post_test + 2 * e.post_test_se,
        color=MF_COLOUR,
        alpha=0.4,
        lw=0,
        label="posterior mean, held-out (± 2 SE)",
    )
    ax.axhline(e.post_test, color=MF_COLOUR, lw=1)
    ax.legend(frameon=False, fontsize=7)
    ax.set_title(setting_title(a.setting), fontsize=9)
    return fig


def error_table(analyses: Sequence[vv.Analysis]) -> str:
    """Section 1's numbers per setting: one sample's mse (mean over chains and samples), the
    posterior mean's (debiased, ± jackknife SE), the training-mean and zero baselines, the
    margin (baseline - posterior mean) / SE and the verdict."""
    rows = []
    for a in analyses:
        e = a.errors
        rows.append(
            [
                a.setting.N,
                f"{e.single_train.mean():.4f}",
                f"{e.single_test.mean():.4f}",
                _pm(e.post_train, e.post_train_se),
                _pm(e.post_test, e.post_test_se),
                f"{e.baseline.mean_test:.4f}",
                f"{e.baseline.zero_test:.4f}",
                f"{e.margin_se:.0f}",
                "yes" if e.solved else "**no**",
            ]
        )
    head = [
        "N",
        "one sample, train",
        "one sample, held-out",
        "posterior mean, train",
        "posterior mean, held-out",
        "training-mean baseline (held-out)",
        "zero baseline (held-out)",
        "margin (SE)",
        "solved",
    ]
    return _table(head, rows)


def subsample(pred: Predictions, n: int, seed: int = 0) -> Predictions:
    """`pred` on at most `n` random training and held-out points (for a legible scatter)."""
    rng = np.random.default_rng(seed)

    def pick(m: int) -> np.ndarray:
        return np.sort(rng.choice(m, size=min(n, m), replace=False))

    tr, te = pick(pred.y_train.shape[0]), pick(pred.y_test.shape[0])
    return Predictions(
        pred.epoch, pred.f_train[:, tr], pred.y_train[tr], pred.f_test[:, te], pred.y_test[te]
    )


# --------------------------------------------------------------------------- 2. tuning


def tuning_table(
    analyses: Sequence[vv.Analysis], isotropic: tuple[float, float] | None = None
) -> str:
    """Section 2's numbers per setting, the last sample against each chain's initial state (a
    prior draw): the MIR (raw, shuffle-corrected, chance), the mean axis alignment of the latent
    directions, and the block contrasts of the rate and MI overlaps (mean ± SE over chains).
    `isotropic` (mean, MC SE), the alignment of isotropic directions
    (`fct.linear_variants_view.isotropic_alignment`), is printed as the reference if given."""
    rows = []
    for a in analyses:
        post, prior = vv.tuning_summary(a.tuning), vv.tuning_summary(a.tuning_prior)

        def cell(key: str, p=post, q=prior) -> str:
            return f"{_pm(p.mean[key], p.se[key], '.3f')} / {_pm(q.mean[key], q.se[key], '.3f')}"

        rows.append([a.setting.N, *map(cell, ("mir", "mir_corrected", "mir_chance")),
                     *map(cell, ("alignment", "rate_contrast", "mi_contrast"))])  # fmt: skip
    head = [
        "N",
        "MIR raw",
        "MIR corrected",
        "MIR chance",
        "axis alignment",
        "rate-overlap contrast",
        "MI-overlap contrast",
    ]
    note = "Each cell: samples / prior (initial state)."
    if isotropic is not None:
        note += (
            f" Axis alignment of directions isotropic in latent space: {isotropic[0]:.4f} ± "
            f"{isotropic[1]:.1g} (Monte Carlo)."
        )
    return note + "\n\n" + _table(head, rows)


def plot_tuning_examples(
    rates: torch.Tensor, Z: torch.Tensor, units: Sequence[int], n_bins: int = 10, axes=None
) -> Figure:
    """The tuning curves (mean rate per latent bin, ± SEM) of the `units` to each latent: one
    panel per unit, one line per latent."""
    fig, flat = _grid(axes, 1, len(units), (2.4, 2.2))
    curves = tuning_curves(rates, Z, n_bins)
    colours = plt.cm.tab10(np.arange(Z.shape[1]))
    for ax, unit in zip(flat, units):
        for k, colour in enumerate(colours):
            ax.errorbar(
                curves.centres[k].numpy(),
                curves.mean[unit, k].numpy(),
                yerr=curves.sem[unit, k].numpy(),
                color=colour,
                lw=1,
                ms=2,
                marker="o",
                label=f"z{k}",
            )
        ax.set_title(f"unit {unit}", fontsize=8)
        ax.set_xlabel("latent value", fontsize=8)
    flat[0].set_ylabel("rate", fontsize=8)
    flat[0].legend(frameon=False, fontsize=7)
    return fig


def plot_alignment(a: vv.Analysis, ax: Axes | None = None) -> Figure:
    """Histogram of every unit's axis alignment max_k |r_k| / |r| (all chains), at the last
    sample and at the initial state, with the two extremes marked: 1 (one latent) and
    1/sqrt(K) (all latents equally)."""
    fig, ax = plt.subplots(figsize=(4, 3), layout="constrained") if ax is None else (ax.figure, ax)
    K = a.tuning[0].directions.shape[1]
    bins = np.linspace(1 / math.sqrt(K), 1, 25)
    for chains, colour, name in (
        (a.tuning_prior, PRIOR_COLOUR, "prior"),
        (a.tuning, POST_COLOUR, "samples"),
    ):
        values = np.concatenate([c.alignment for c in chains])
        ax.hist(values, bins=bins, histtype="step", color=colour, lw=1.5, density=True, label=name)
    ax.set(xlabel="axis alignment  max_k |r_k| / |r|", ylabel="density")
    ax.set_title(f"N = {a.setting.N}", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    return fig


def plot_mi_profile(chain: vv.ChainTuning, ax: Axes | None = None) -> Figure:
    """The MI (nats) of every unit of one chain with each latent, units sorted by preferred
    latent and then by that MI."""
    fig, ax = plt.subplots(figsize=(3, 4), layout="constrained") if ax is None else (ax.figure, ax)
    order = np.lexsort((-chain.member_mi.max(1), chain.preferred))
    image = ax.imshow(
        chain.member_mi[order], aspect="auto", interpolation="nearest", cmap="viridis"
    )
    ax.set(xlabel="latent", ylabel="unit (sorted)", xticks=range(chain.member_mi.shape[1]))
    fig.colorbar(image, ax=ax, label="MI (nats)")
    return fig


def plot_overlaps(rate: torch.Tensor, mi: torch.Tensor, order: torch.Tensor, axes=None) -> Figure:
    """The rate overlap (signed, symmetric colour scale) and the MI overlap of one chain, units
    sorted by preferred latent."""
    fig, flat = _grid(axes, 1, 2, (3.6, 3.2))
    idx = order.numpy()
    r = rate.numpy()[np.ix_(idx, idx)]
    lim = np.abs(r).max()
    for ax, values, name, cmap, kw in (
        (flat[0], r, "rate overlap", "RdBu_r", {"vmin": -lim, "vmax": lim}),
        (flat[1], mi.numpy()[np.ix_(idx, idx)], "MI overlap", "viridis", {}),
    ):
        image = ax.imshow(values, interpolation="nearest", cmap=cmap, **kw)
        ax.set_title(name, fontsize=9)
        ax.set(xticks=[], yticks=[])
        fig.colorbar(image, ax=ax, shrink=0.8)
    return fig


# --------------------------------------------------------------------------- 3. kernels


def point_order(Z: torch.Tensor, n: int, seed: int = 0) -> np.ndarray:
    """`n` random training points (at most P), sorted by their first latent, to draw a P x P
    kernel legibly."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(Z.shape[0], size=min(n, Z.shape[0]), replace=False)
    return pick[np.argsort(Z[pick, 0].numpy())]


def plot_kernels(kernels: vv.Kernels, order: np.ndarray, axes=None) -> Figure:
    """XXᵀ, YYᵀ, the samples' posterior-mean Φ and the mean-field Φ on the points `order`."""
    mats = [kernels.XX, kernels.YY, kernels.Phi, kernels.Phi_mf]
    shown = [(n, m) for n, m in zip(KERNEL_NAMES, mats) if m is not None]
    fig, flat = _grid(axes, 1, len(shown), (2.8, 2.6))
    for ax, (name, mat) in zip(flat, shown):
        values = mat.numpy()[np.ix_(order, order)]
        lim = np.abs(values).max()
        image = ax.imshow(values, cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
        ax.set_title(name, fontsize=9)
        ax.set(xticks=[], yticks=[])
        fig.colorbar(image, ax=ax, shrink=0.75)
    return fig


def kernel_spectra(kernels: vv.Kernels, k: int) -> dict[str, np.ndarray]:
    """The top `k` eigenvalues of each kernel, by name."""
    mats = [kernels.XX, kernels.YY, kernels.Phi, kernels.Phi_mf]
    return {
        n: torch.linalg.eigvalsh(m).flip(0)[:k].numpy()
        for n, m in zip(KERNEL_NAMES, mats)
        if m is not None
    }


def plot_kernel_spectra(spectra: dict[str, np.ndarray], ax: Axes | None = None) -> Figure:
    """The top eigenvalues of each kernel, each divided by its largest (log y): the K data
    modes stand out, the rest are round-off of the data's dtype (absolute values are
    printed beside, in the notebook's table)."""
    fig, ax = plt.subplots(figsize=(4, 3), layout="constrained") if ax is None else (ax.figure, ax)
    for (name, w), marker in zip(spectra.items(), "osd^"):
        w = np.asarray(w)
        keep = w > 0
        ax.plot(np.flatnonzero(keep) + 1, w[keep] / w[0], marker, ms=4, label=name, alpha=0.8)
    ax.set(yscale="log", xlabel="index", ylabel="eigenvalue / largest")
    ax.legend(frameon=False, fontsize=7)
    return fig


def plot_loadings(
    loadings: dict[str, np.ndarray], gaps: dict[str, np.ndarray], axes=None
) -> Figure:
    """For each kernel, the cosines of its top eigenvectors (rows) with the normalised latent
    columns z_k (columns), with the relative gaps between its eigenvalues in the title: where a
    gap is small the rows of that span are an arbitrary rotation of each other."""
    fig, flat = _grid(axes, 1, len(loadings), (2.6, 2.4))
    for ax, (name, L) in zip(flat, loadings.items()):
        ax.imshow(L, cmap="RdBu_r", vmin=-1, vmax=1)
        for (i, j), v in np.ndenumerate(L):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
        gap = ", ".join(f"{g:.1%}" for g in gaps[name])
        ax.set_title(f"{name}\ngaps {gap}", fontsize=8)
        ax.set(xticks=range(L.shape[1]), yticks=range(L.shape[0]), xlabel="latent", ylabel="mode")
    return fig


def modes_table(analyses: Sequence[vv.Analysis]) -> str:
    """Per setting: the relative gaps of the mean-field Φ's top eigenvalues, the spans
    (`span_groups`), and how each chain's eigenvectors align with the mean field's: labelled
    |cos| per mode and the pooled span alignment (min over chains)."""
    rows = []
    for a in analyses:
        m = a.modes
        rows.append(
            [
                a.setting.N,
                ", ".join(f"{g:.1%}" for g in m.gaps),
                str([[i + 1 for i in g] for g in m.groups]),
                ", ".join(f"{v:.3f}" for v in m.labelled.min(0)),
                ", ".join(f"{v:.4f}" for v in m.pooled.min(0)),
            ]
        )
    head = ["N", "gaps of Φ_mf", "spans", "labelled |cos| (min over chains)", "pooled span (min)"]
    return _table(head, rows)


# --------------------------------------------------------------------------- 4. commutator


def commutator_table(analyses: Sequence[vv.Analysis]) -> str:
    """Per setting: the commutator's normalised size and its largest |ω| relative to
    ||XXᵀ|| ||YYᵀ|| (from `fct.large_data.data_spectra`)."""
    rows = []
    for a in analyses:
        s = a.spectra
        norm = math.sqrt(np.sum(s.sv_x**4)) * math.sqrt(np.sum(s.sv_y**4))
        rows.append(
            [a.setting.N, f"{s.commutator_size:.3g}", f"{s.commutator_eigs.max() / norm:.3g}"]
        )
    return _table(["N", "‖C‖ / (‖XXᵀ‖ ‖YYᵀ‖)", "max |ω| / (‖XXᵀ‖ ‖YYᵀ‖)"], rows)


# --------------------------------------------------------------------------- 5. mean field


def agreement_table(analyses: Sequence[vv.Analysis]) -> str:
    """Section 5's numbers per setting (see `fct.linear_variants_view.KernelAgreement`). Every
    distance is tested on the d² scale (`fct.linear_variants_view.RelativeDistance`)."""
    rows = []
    for a in analyses:
        g, mf = a.agreement, a.meanfield
        groups = "; ".join(
            f"{_pm(m, s, '.4f')} vs {t:.4f}"
            for (m, s), t in zip(g.group_trace, g.group_trace_target)
        )
        rows.append(
            [
                a.setting.N,
                f"{mf.general_sweeps}",
                f"{g.distance.raw:.4f}",
                f"{g.distance.noise:.4f}",
                _distance(g.distance),
                f"{g.of_learned:.3f}",
                (
                    f"{_pm(*g.trace, '.4f')} vs {g.trace_target:.4f} ({g.trace_z:+.2f} SE); "
                    f"prior {g.trace_prior:.4f}"
                ),
                groups,
                f"{a.predictor.raw:.4f} / {_distance(a.predictor)}",
            ]
        )
    head = [
        "N",
        "sweeps",
        "‖Φ̄ − Φ_mf‖/‖Φ_mf‖ raw",
        "noise",
        f"debiased [interval: d² ± {vv.INTERVAL_SE:g} SE], z = d² / SE(d²)",
        "of learned",
        "tr Φ / P: samples vs mean field",
        "tr(P_g Φ)/P per span: samples vs mean field",
        "outputs: raw / debiased [interval], z",
    ]
    return _table(head, rows)


def plot_agreement(analyses: Sequence[vv.Analysis], axes=None) -> Figure:
    """Against N: the relative distance of the samples' Φ from the mean field (raw, the noise of
    the chain mean, and debiased with its interval, `plot_distances`), and tr Φ / P of the
    samples (± 2 SE), of the mean field and of the prior."""
    fig, flat = _grid(axes, 1, 2, (4.2, 3.2))
    N = np.array([a.setting.N for a in analyses])
    g = [a.agreement for a in analyses]
    left, right = flat[:2]
    left.plot(N, [x.distance.raw for x in g], "o-", color=POST_COLOUR, label="raw")
    plot_distances(left, N, [x.distance for x in g], MF_COLOUR, "debiased")
    left.plot(N, [x.distance.noise for x in g], ":", color=GREY, label="noise of the chain mean")
    left.set(xlabel="N", ylabel="‖Φ̄ − Φ_mf‖ / ‖Φ_mf‖")
    _width_axis(left, N)
    left.legend(frameon=False, fontsize=7)
    tr = np.array([x.trace for x in g])
    right.errorbar(N, tr[:, 0], yerr=2 * tr[:, 1], fmt="o", color=POST_COLOUR, label="samples")
    right.plot(
        N, [x.trace_target for x in g], "s-", mfc="none", color=MF_COLOUR, label="mean field"
    )
    right.plot(N, [x.trace_prior for x in g], "--", color=PRIOR_COLOUR, label="prior saddle")
    right.set(xlabel="N", ylabel="tr Φ / P")
    _width_axis(right, N)
    right.legend(frameon=False, fontsize=7)
    return fig


# --------------------------------------------------------------------------- 6. ansatz


def ansatz_table(analyses: Sequence[vv.Analysis]) -> str:
    """Section 6's numbers per setting: the commutator, sweeps, and per basis the distance of
    the ansatz from the general solve (kernel, on the learned scale, predictor) and the train
    mse of each; then the samples' debiased distance (interval, z) from the general solve and
    from the xx ansatz, which says which of the two the networks follow."""
    rows = []
    for a in analyses:
        mf = a.meanfield
        sweeps = f"{mf.general_sweeps} / {mf.ansatz_sweeps['xx']} / {mf.ansatz_sweeps['yy']}"
        cells = [a.setting.N, f"{mf.commutator:.2g}", sweeps]
        for basis in ("xx", "yy"):
            d = mf.distance[basis]
            cells += [
                f"{d.kernel.max():.3g}",
                f"{np.nanmax(d.of_learned):.3g}",
                f"{d.predictor:.3g}",
            ]
        d = mf.distance["xx"]
        cells += [
            f"{d.mse_general:.5f}",
            f"{d.mse_ansatz:.5f}",
            f"{mf.distance['yy'].mse_ansatz:.5f}",
        ]
        g, x = a.agreement, a.agreement_ansatz["xx"]
        cells += [_distance(g.distance), _distance(x.distance)]
        rows.append(cells)
    head = ["N", "commutator", "sweeps g / xx / yy",
            "dist xx", "of learned xx", "predictor xx",
            "dist yy", "of learned yy", "predictor yy",
            "train mse g", "train mse xx", "train mse yy",
            "samples vs general (debiased)", "samples vs ansatz xx (debiased)"]  # fmt: skip
    return _table(head, rows)


def plot_ansatz(analyses: Sequence[vv.Analysis], ax: Axes | None = None) -> Figure:
    """The distance of each ansatz from the general solve against N (log y; a value at
    round-off is drawn at its value), and the samples' debiased distance from the general solve
    and from the xx ansatz with their intervals (`plot_distances`: one consistent with 0 is
    drawn as its upper bound, an open marker)."""
    fig, ax = (
        plt.subplots(figsize=(4.2, 3.2), layout="constrained") if ax is None else (ax.figure, ax)
    )
    N = np.array([a.setting.N for a in analyses])
    for basis, marker in (("xx", "o-"), ("yy", "s-")):
        ax.plot(N, [a.meanfield.distance[basis].kernel.max() for a in analyses], marker,
                label=f"ansatz ({basis} basis) vs general")  # fmt: skip
    plot_distances(ax, N, [a.agreement.distance for a in analyses], GREY, "samples vs general")
    plot_distances(ax, N, [a.agreement_ansatz["xx"].distance for a in analyses], MF_COLOUR,
                   "samples vs ansatz xx")  # fmt: skip
    ax.set(yscale="log", xlabel="N", ylabel="relative Frobenius distance")
    _width_axis(ax, N)
    ax.legend(frameon=False, fontsize=7)
    return fig
