"""What each section of the toy notebook shows (`notebooks/build_toy.py`): markdown text built
from the numbers, so no claim is typed by hand, and figures (`fct.toy_draw`).

Each `*_items` function takes one loaded setting (`fct.toy_view.ToyData`) and returns the items
`fct.report.show` displays; the analysis is `fct.toy_analysis` and `fct.toy_stats`, and nothing
here reads files. A partial setting's titles say "PARTIAL" with its step. Every mean is over the
B members of the ensemble (independent chains), with its standard error, unless a text says
otherwise.
"""

import itertools
import math
from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor

from fct.config import sgld_step
from fct.report import Item
from fct.spectrum import member_mean_sem
from fct.toy_analysis import (
    KAPPA,
    active_neurons,
    cross_sector_mixing,
    loading_norms,
    population_law,
    run_measures,
    summarise_members,
)
from fct.toy_draw import (
    fig_aligned_profiles,
    fig_bias,
    fig_chain_mir,
    fig_chain_series,
    fig_covariance,
    fig_disk_maps,
    fig_encoder,
    fig_gram,
    fig_loss_parts,
    fig_member_encoders,
    fig_mixing,
    fig_output_map,
    fig_sector_directions,
    fig_sector_weights,
    fig_temperature,
    fig_tuning_grid,
)
from fct.toy_stats import (
    OVERVIEW_COLUMNS,
    SeedSummary,
    chain_measures,
    chain_mir,
    chain_seed_measures,
    data_covariance,
    disk_grid,
    dominant_sector,
    drift_threshold,
    ensemble_tuning,
    gram_mean_sem,
    half_drift,
    history_array,
    neuron_order,
    output_agreement,
    plane_fraction,
    rate_nonlinearity,
    representative_neurons,
    sector_allocation,
    sector_plane,
    seed_summary,
    slice_rates,
    temperature_windows,
)
from fct.toy_view import OverviewRow, ToyData, net_outputs, no_samples_reason, overview_table

LOSS_PARTS = ("loss", "mse", "weight_l2", "rate_l2", "neg_l2", "bias_l2")
GRID = 41  # points per side of a tuning map
PROFILE_POINTS = 81
N_ROTATIONS = 50  # Haar rotations per sector of the rotation null
N_GAUGE = 20  # gauge draws per member of the gauge reference
N_DRAWS = 20  # draws per member of the Gram-matched and weights-only references
STATUS_ORDER = ("done", "partial", "missing", "stale")
N_TEMPERATURE_WINDOWS = 8
QUIET_MIXING = 0.1  # a neuron below this mixing counts as loading one sector


def _title(data: ToyData, what: str) -> str:
    tag = f"  [PARTIAL: step {data.step} of {data.n_steps}]" if data.provisional else ""
    return f"{data.label}: {what}{tag}"


def check_member(data: ToyData, member: int) -> None:
    """IndexError unless 0 <= member < B."""
    if not 0 <= member < data.B:
        raise IndexError(f"MEMBER {member} is out of range: the ensemble has B = {data.B}")


def _mean_sem(values: Sequence[float] | Tensor) -> tuple[float, float]:
    mean, sem = member_mean_sem(torch.as_tensor(values, dtype=torch.float64))
    return mean.item(), sem.item()


def _ms(values: Sequence[float] | Tensor, digits: int = 3) -> str:
    mean, sem = _mean_sem(values)
    return f"{mean:.{digits}g} ± {sem:.2g}"


def _per_sector(values: Sequence[str]) -> str:
    return ", ".join(f"sector {a}: {v}" for a, v in enumerate(values))


# ------------------------------------------------------------------------------ overview
OVERVIEW_TEXT = (
    "The end state of every setting (final.pt, or the latest checkpoint of a partial one), "
    "member mean ± SE over the B members, on the evaluation set. Columns: "
    + "; ".join(OVERVIEW_COLUMNS.values())
    + ". toy.tex predicts an off-block mass, block anisotropy and mixing of 0, a non-negative "
    "fraction of 1 with b = b*, and q^_last / q^_first equal to the bracketed value (the law's "
    "lambda_a and radius a_a, with the weight prior's shift). With one sector (iso) the ratio "
    "is 1 and the mixing 0 by construction. A partial setting's numbers are provisional."
)


def overview_items(rows: Sequence[OverviewRow]) -> list[Item]:
    """The counts of every status, the column legend, and the table."""
    found = [r.status for r in rows]
    statuses = [s for s in STATUS_ORDER if s in found] + sorted(set(found) - set(STATUS_ORDER))
    head = ", ".join(f"{found.count(s)} {s}" for s in statuses)
    return [f"{len(rows)} settings: {head}. " + OVERVIEW_TEXT, overview_table(rows)]


# ------------------------------------------------------------------------------ loss
def _batch_text(data: ToyData) -> str:
    tc = data.cfg.train
    if tc.online:
        return (
            f"that step's training batch (online learning: a fresh batch of {tc.batch_size} "
            "per step), so the curves carry batch noise"
        )
    return "the training set"


def loss_items(data: ToyData) -> list[Item]:
    """The logged loss parts per member and their mean, and their last logged values."""
    parts = {key: history_array(data.history, key) for key in LOSS_PARTS if key in data.history}
    epochs = np.asarray(data.history["epoch"], dtype=float)
    last = "; ".join(f"{key} {np.mean(values[-1]):.4g}" for key, values in parts.items())
    text = (
        f"Logged every {data.cfg.train.log_int} steps on {_batch_text(data)}. The parts are as "
        "logged, not weighted: the loss is 0.5 N mse + the penalties times their coefficients "
        f"/ (2 beta). Member means at the last logged step ({int(epochs[-1])}): {last}."
    )
    return [
        text,
        fig_loss_parts(epochs, parts, _title(data, "loss parts (members thin, mean thick)")),
    ]


# ------------------------------------------------------------------------------ MIR
MIR_UNAVAILABLE = (
    "MIR is not available for this setting: its spectrum has one sector, so the latents form a "
    "single factor group, and the MIR compares a neuron's information about two groups or more."
)


def _monitor_text(data: ToyData) -> str:
    interval = data.cfg.train.monitor_int
    if interval == 0:
        return "The run had no MIR monitor (monitor_int 0)"
    return f"The run's own MIR monitor (every {interval} steps) is in its history"


def mir_items(data: ToyData) -> list[Item]:
    """The MIR of the hidden layer for the sector groups over the chain samples, computed post
    hoc with the MIR monitor's estimator; or why it is not available."""
    sectors = data.run.sectors
    if sectors.M < 2:
        return [MIR_UNAVAILABLE]
    if not data.cfg.train.samples_on:
        return [f"MIR is not available: {no_samples_reason(data.cfg.train)}."]
    if data.chain is None:
        return ["MIR is not available: the run has written no chain samples yet."]
    tc, chain = data.cfg.train, data.chain
    mir = chain_mir(
        chain.epochs,
        chain.W,
        chain.b,
        data.run.dataset,
        data.run.phi,
        tc.monitor_bins,
        tc.monitor_shuffles,
        tc.seed,
    )
    text = (
        f"{_monitor_text(data)}; here the MIR is computed from the {len(chain)} chain samples, "
        f"with the monitor's estimator (`layer_mir_report`: {tc.monitor_bins} rate bins, "
        f"{tc.monitor_shuffles} shuffles) on the evaluation set (P = {len(data.run.dataset.x)}). "
        f"Factors are the sector-basis latents, groups the {sectors.M} sectors, so a neuron "
        f"that loads one sector scores 1. At the last sample (step {chain.epochs[-1]}): "
        f"corrected {_ms(mir.corrected[-1])}, raw {_ms(mir.raw[-1])}, chance "
        f"{_ms(mir.chance[-1])}. Mean over the samples: corrected "
        f"{_ms(mir.corrected.mean(dim=0))}."
    )
    series = {"raw": mir.raw, "corrected": mir.corrected, "chance": mir.chance}
    return [text, fig_chain_mir(chain.epochs, series, _title(data, "MIR over the chain samples"))]


# ------------------------------------------------------------------------------ tuning
def _radius(data: ToyData, sector: int) -> float:
    return float(data.cfg.data.toy_sector_radii[sector])


def _mapped_sectors(data: ToyData) -> list[int]:
    return [a for a, d in enumerate(data.run.sectors.dims) if d >= 2]


def _disk_image(values: Tensor, inside: Tensor) -> np.ndarray:
    image = values.detach().to(torch.float64).where(inside, torch.tensor(math.nan))
    return image.reshape(GRID, GRID).numpy()


def _plane_text(data: ToyData) -> str:
    big = [a for a in _mapped_sectors(data) if data.run.sectors.dims[a] > 2]
    if not big:
        return "Each 2-d sector is drawn over its whole disk."
    return (
        f"Sector(s) {big} have d > 2: their map is the slice through the sector's first two "
        "sector-basis axes (the other axes at 0), which shows only the part of a neuron's "
        "loading that lies in that plane (the 'in plane' share below)."
    )


def tuning_items(data: ToyData, member: int, per_sector: int = 2) -> list[Item]:
    """Example neurons of one member: each neuron's rate over each sector's disk, every other
    sector held at 0."""
    check_member(data, member)
    run, sectors = data.run, data.run.sectors
    W, b = run.W[member], None if run.b is None else run.b[member]
    norms = loading_norms(W, sectors)
    mixing = cross_sector_mixing(norms)
    chosen = representative_neurons(norms, mixing, per_sector)
    mapped = _mapped_sectors(data)
    if not mapped:
        return ["No sector has d >= 2, so there is no 2-D tuning map to draw."]
    grids = {a: disk_grid(_radius(data, a), GRID) for a in mapped}
    planes = {a: sector_plane(sectors.dims[a]) for a in mapped}
    rates = {a: slice_rates(W, b, sectors, a, run.phi, grids[a][0], planes[a]) for a in mapped}
    maps = np.stack(
        [np.stack([_disk_image(rates[a][:, i], grids[a][1]) for a in mapped]) for i, _ in chosen]
    )
    shares = {a: plane_fraction(W, sectors, a, planes[a]) for a in mapped}
    rows = [
        f"| {i} | {label} | "
        + ", ".join(f"{n:.3g}" for n in norms[i].tolist())
        + f" | {mixing[i]:.2f} | {'-' if b is None else f'{b[i]:.3g}'} | "
        + ", ".join(f"{shares[a][i]:.2f}" for a in mapped)
        + " |"
        for i, label in chosen
    ]
    table = "\n".join(
        [
            "| neuron | why shown | loading per sector n_a | mixing | b | in plane, per mapped sector |",
            "|---|---|---|---|---|---|",
            *rows,
        ]
    )
    text = (
        f"Member {member}: per sector the {per_sector} neurons that load it most among those "
        "whose dominant sector it is, then the most mixed neuron. Each panel is phi(h) over the "
        "sector's disk (radius a_a), with every other sector at 0, in the sector basis S that "
        "all members share. A neuron of one sector is a plane wave along its preferred "
        "direction there, flat in the other sectors. " + _plane_text(data)
    )
    labels = [f"neuron {i}\n{label}" for i, label in chosen]
    titles = [f"sector {a} (d = {sectors.dims[a]})" for a in mapped]
    extents = [grids[a][2] for a in mapped]
    figure = fig_tuning_grid(
        maps, extents, labels, titles, _title(data, f"member {member}: tuning")
    )
    return [text, table, figure]


def _allocation_text(data: ToyData) -> str:
    sectors = data.run.sectors
    allocations = [sector_allocation(loading_norms(W, sectors), QUIET_MIXING) for W in data.run.W]

    def column(name: str, a: int) -> Tensor:
        return torch.stack([getattr(x, name)[a] for x in allocations]).to(torch.float64)

    per_sector = _per_sector(
        [
            f"argmax {_ms(column('argmax', a))}, nearly pure {_ms(column('pure', a))}, "
            f"participation ratio {_ms(column('participation', a))}"
            for a in range(sectors.M)
        ]
    )
    return (
        "How many neurons a sector has depends on the criterion: the argmax count gives every "
        "neuron, however mixed, to the sector it loads most; the nearly pure count keeps those "
        f"with mixing m < {QUIET_MIXING}; the participation ratio (sum_i n_a,i^2)^2 / "
        "sum_i n_a,i^4 is the effective number of neurons carrying the sector's loading. "
        f"{per_sector}."
    )


POPULATION_ID_NOTE = (
    " For phi = id the population map is affine in z, mean_i (w_i . z + b_i), so it shows only "
    "the mean loading and the mean bias."
)


def tuning_average_items(data: ToyData) -> list[Item]:
    """The ensemble's tuning, free of the neurons' order: the aligned profile per sector and the
    population map per sector, each averaged over members; and how the neurons divide among the
    sectors."""
    run, sectors = data.run, data.run.sectors
    radii = [_radius(data, a) for a in range(sectors.M)]
    tuning = ensemble_tuning(run.W, run.b, sectors, run.phi, radii, PROFILE_POINTS, GRID)
    middle = PROFILE_POINTS // 2
    numbers = _per_sector(
        [
            "rate at t = -a, 0, +a: "
            + ", ".join(_ms(tuning.profiles[a, k]) for k in (0, middle, -1))
            for a in range(sectors.M)
        ]
    )
    text = (
        "Neurons are not aligned across members: the neurons' order is arbitrary in every "
        "setting, so neuron i of one member has nothing to do with neuron i of another, and "
        "their raw maps are never averaged. Two averages that are meaningful: (1) the aligned "
        "profile: each neuron read along its own preferred direction in its dominant sector, "
        "rate phi(n_a t + b) against the input's projection t on that direction (with every "
        "other sector at 0), averaged over the neurons that prefer the sector, then over "
        "members (thin lines: members, band: SE). (2) The population map: the mean rate over all "
        "of a member's neurons on the sector's disk, which does not depend on the neurons' "
        "order (it does depend on their basis); the members share S, so it is averaged over "
        "members in the sector basis. A population with no preferred orientation gives a "
        "radially symmetric map."
        + (POPULATION_ID_NOTE if data.cfg.net.phi == "id" else "")
        + f" {numbers}. "
        + _allocation_text(data)
    )
    figures = [
        fig_aligned_profiles(
            [x.numpy() for x in tuning.t],
            tuning.profiles.numpy(),
            [f"sector {a}" for a in range(sectors.M)],
            _title(data, "aligned tuning profile (member mean ± SE)"),
        )
    ]
    if tuning.maps:
        mapped = list(tuning.maps)
        images = [_disk_image(tuning.maps[a].mean(dim=0), tuning.grids[a][1]) for a in mapped]
        figures.append(
            fig_disk_maps(
                np.stack(images),
                [tuning.grids[a][2] for a in mapped],
                [f"sector {a}" for a in mapped],
                _title(data, "population-average rate, mean over members"),
            )
        )
    return [text, *figures]


# ------------------------------------------------------------------------------ covariance
def covariance_items(data: ToyData) -> list[Item]:
    """The evaluation set's covariance in the data and sector bases, and its eigenvalues
    against the law's lambda_a = a_a^2 / (d_a + 2)."""
    run, sectors = data.run, data.run.sectors
    law_lambdas, _ = population_law(data.cfg, run.W.device, torch.float64)
    cov = data_covariance(run.dataset.x.to(torch.float64), sectors, law_lambdas)
    off = _off_blocks(cov.sector, sectors.dims)
    trained = (
        "Training was online, on fresh batches from the law, not on this sample."
        if data.cfg.train.online
        else "This sample is the training set."
    )
    which = "evaluation" if data.cfg.train.online else "training"
    text = (
        f"Sample covariance (mean subtracted) of the P = {len(run.dataset.x)} {which} inputs "
        "x = z. In the sector basis the law's is block diagonal with lambda_a I in block a, "
        "lambda_a = a_a^2 / (d_a + 2) for the uniform d_a-ball of radius a_a (toy.tex's "
        "Sigma = S Lambda S^T). Law lambda_a: "
        + ", ".join(f"{v:.4g}" for v in law_lambdas.tolist())
        + "; sample (mean of each block's diagonal): "
        + ", ".join(f"{v:.4g}" for v in cov.sector_lambdas.tolist())
        + f"; largest off-block entry {off.abs().max():.2g}. Eigenvalues: "
        + ", ".join(f"{v:.4g}" for v in cov.eigenvalues.tolist())
        + " against the law's "
        + ", ".join(f"{v:.4g}" for v in cov.law.tolist())
        + f". {trained}"
    )
    figure = fig_covariance(
        cov.data,
        cov.sector,
        cov.eigenvalues,
        cov.law,
        sectors.dims,
        _title(data, "data covariance"),
    )
    return [text, figure]


# ------------------------------------------------------------------------------ weights
def _sorted_sector_loadings(W: Tensor, data: ToyData) -> tuple[Tensor, Tensor, list[int]]:
    """(W, W S) rows in `neuron_order`, and the number of neurons per dominant sector."""
    sectors = data.run.sectors
    norms = loading_norms(W, sectors)
    order = neuron_order(norms)
    sizes = torch.bincount(dominant_sector(norms), minlength=sectors.M).tolist()
    return W[order], (W @ sectors.S)[order], sizes


def weight_items(data: ToyData, member: int) -> list[Item]:
    """One member's first layer in both bases, every member's in the sector basis, and the
    member-averaged Q~ with its SE."""
    check_member(data, member)
    run, sectors = data.run, data.run.sectors
    W, WS, sizes = _sorted_sector_loadings(run.W[member], data)
    text = (
        f"The effective first layer W = U / sqrt(D_in) (so h = W z + b), member {member}: in the "
        "data basis, and in the sector basis W S, where toy.tex predicts each neuron (row) to "
        "load one sector block. Neurons are sorted by dominant sector, then by their loading on "
        f"it (lines between the groups: {sizes} neurons per sector, by the argmax count)."
    )
    figures = [
        fig_encoder(W, WS, sectors.dims, sizes, _title(data, f"member {member}: first layer"))
    ]
    every = [_sorted_sector_loadings(w, data)[1] for w in run.W]
    figures.append(
        fig_member_encoders(every, sectors.dims, _title(data, "W S of every member (sorted rows)"))
    )
    if data.B < 2:
        return [text, *figures]
    mean, sem = gram_mean_sem(run.W, sectors)
    gram_text = (
        "U itself is not averaged over members: the neurons' order is arbitrary, so row i of "
        "one member's U has no counterpart in another's. The Gram Q~ = (W S)^T (W S) does not "
        "depend on the neurons' order or basis (it is unchanged by h -> R h for any orthogonal "
        "R); its member mean estimates E Q~, predicted block diagonal and isotropic within each "
        "block (Q~*_aa = const q_a I). "
        f"Largest |mean| off the blocks: {_off_block_max(mean, sectors.dims):.3g} (diagonal "
        f"entries {', '.join(f'{v:.3g}' for v in mean.diagonal().tolist())}); largest SE "
        f"{sem.max():.2g}."
    )
    return [
        text,
        *figures,
        gram_text,
        fig_gram(mean, sem, sectors.dims, _title(data, "Q~ over members")),
    ]


def _off_blocks(matrix: Tensor, dims: Sequence[int]) -> Tensor:
    """A copy of the (K, K) matrix with its diagonal sector blocks zeroed."""
    off = matrix.clone()
    for lo, hi in itertools.pairwise(np.cumsum([0, *dims]).tolist()):
        off[lo:hi, lo:hi] = 0
    return off


def _off_block_max(matrix: Tensor, dims: Sequence[int]) -> float:
    return _off_blocks(matrix, dims).abs().max().item()


# ------------------------------------------------------------------------------ sector weights
def sector_weight_items(data: ToyData) -> list[Item]:
    """q^_a against toy.tex's q_a, the off-block mass and the block anisotropy."""
    measures = run_measures(data.run)
    summary = summarise_members(measures)
    q = torch.stack([m.sector_weights for m in measures]).to(torch.float64)
    q_mean, q_sem = member_mean_sem(q)
    scale = summary.mean["weight_scale"]
    predicted = scale * measures[0].predicted_weights.to(torch.float64)
    ratio = q[:, -1] / q[:, 0]
    pred_ratio = (measures[0].predicted_weights[-1] / measures[0].predicted_weights[0]).item()
    M = data.run.sectors.M

    def summarised(name: str) -> list[str]:
        return [f"{summary.mean[name][a]:.3g} ± {summary.sem[name][a]:.2g}" for a in range(M)]

    ratio_text = (
        "One sector: q^ has one entry, so its ratio to the prediction is 1 by construction."
        if M == 1
        else f"q^_last / q^_first = {_ms(ratio)} against the predicted {pred_ratio:.3g}."
    )
    off_block = f"{summary.mean['off_block_mass']:.3g} ± {summary.sem['off_block_mass']:.2g}"
    text = (
        "toy.tex's optimum is Q~* = const sum_a q_a P_a with q_a = 1 / sqrt(lambda_a + a_a^2); "
        "here lambda_a and a_a are the law's (an online run trains on the law, whose support is "
        f"the ball of radius a_a), and the weight prior shifts lambda_a + a_a^2 by "
        f"{measures[0].shift:.3g} ({measures[0].shift_fraction:.1%} of the smallest). The "
        "constant holds the readout norm, so it is fitted (least squares, per member). "
        f"Measured q^_a = tr Q~_aa / d_a: {_per_sector([_ms(q[:, a]) for a in range(M)])}. "
        f"Ratios q^_a / (scale q_a), predicted 1: {_per_sector(summarised('weight_ratios'))}. "
        f"{ratio_text} Off-block mass ||Q~_off|| / ||Q~|| (predicted 0): {off_block}. Block "
        "anisotropy ||Q~_aa - q^_a I|| / ||Q~_aa|| (predicted 0): "
        f"{_per_sector(summarised('block_anisotropy'))}. For relu and tanh the prediction is "
        "approximate: their rate term is not ||h||^2."
    )
    figure = fig_sector_weights(
        q_mean,
        q_sem,
        predicted,
        summary.mean["weight_ratios"],
        summary.sem["weight_ratios"],
        _title(data, "sector weights against toy.tex"),
    )
    return [text, figure]


# ------------------------------------------------------------------------------ mixing
def basis_note(phi: str, neg_lambda: float, nonlinearity: float) -> str:
    """What the per-neuron measures read, for this activation and negativity penalty;
    `nonlinearity` is mean |phi(h) - h| / mean |h| on the data (`rate_nonlinearity`)."""
    if phi == "id":
        if neg_lambda == 0:
            return (
                "phi = id without a negativity penalty: the law is invariant under h -> R h for "
                "every rotation R of the neurons, so the neurons' basis, and with it the "
                "per-neuron mixing, is arbitrary; only Q~ (above) is meaningful."
            )
        return (
            "phi = id: without the negativity penalty the law would be invariant under "
            "h -> R h for every rotation R of the neurons; with neg_lambda = "
            f"{neg_lambda:g} that penalty alone picks the neurons' basis, so the per-neuron "
            "mixing reads the basis it selects. Q~ (above) does not depend on the basis."
        )
    return (
        f"phi = {phi}: the rotation symmetry of the linear law is broken by the nonlinearity "
        f"(here mean |phi(h) - h| / mean |h| = {nonlinearity:.2g} on the evaluation set)"
        + (f" and by the negativity penalty (neg_lambda = {neg_lambda:g})" if neg_lambda else "")
        + ", so the mixing is a property of the solution, up to the neurons' order."
    )


def mixing_items(data: ToyData) -> list[Item]:
    """The per-neuron cross-sector mixing, per member and pooled."""
    if data.run.sectors.M < 2:
        return ["One sector: the cross-sector mixing is 0 by definition, so it is not shown."]
    run = data.run
    measures = run_measures(run)
    per_member = [m.mixing for m in measures]
    pooled = torch.cat(per_member)
    pooled = pooled[~pooled.isnan()]
    quiet = (pooled < QUIET_MIXING).to(torch.float64).mean().item()
    bias = [None] * data.B if run.b is None else list(run.b)
    nonlinearity = float(
        np.mean(
            [
                rate_nonlinearity(W, b, run.dataset.x, run.phi)
                for W, b in zip(run.W, bias, strict=True)
            ]
        )
    )
    text = (
        "Each neuron's m_i = sum_{a != b} n_a n_b / ((M - 1) sum_a n_a^2): 0 when it loads one "
        "sector, 1 when it loads all equally; toy.tex predicts 0. Summary (energy-weighted "
        f"mean over neurons): {_ms([m.mixing_summary for m in measures])}. Pooled over members, "
        f"{quiet:.0%} of the active neurons have m < {QUIET_MIXING}. "
        + basis_note(data.cfg.net.phi, data.cfg.train.neg_lambda, nonlinearity)
    )
    return [text, fig_mixing(per_member, _title(data, "per-neuron mixing"))]


# ------------------------------------------------------------------------------ rates
def rate_items(data: ToyData) -> list[Item]:
    """Non-negative fraction, the negativity, and the trained b against b* and b^emp."""
    measures = run_measures(data.run)
    text = (
        f"Fraction of non-negative rates over the active neurons: "
        f"{_ms([m.nonneg_overall for m in measures])} (toy.tex: 1); silent neurons per member "
        f"{_ms([m.n_silent for m in measures])}. Lowest rate {_ms([m.min_rate for m in measures])}; "
        f"mean negative part {_ms([m.mean_negative for m in measures])}, which is "
        f"{_ms([m.relative_negative for m in measures])} of the mean |rate|. "
    )
    if data.run.b is None:
        return [text + "The net has no hidden bias, so b is not compared."]
    b_star = torch.stack([m.predicted_bias for m in measures])
    b_emp = torch.stack([m.required_bias for m in measures])
    active = torch.stack([active_neurons(W) for W in data.run.W])
    b = data.run.b.to(torch.float64).where(active, torch.tensor(math.nan, dtype=torch.float64))
    text += (
        "toy.tex's bias b_i* = sum_a a_a ||u~_{a,i}|| (the law's radius) is the least that keeps "
        "neuron i non-negative on the whole support; b_i^emp = max_p (-W z_p)_i is what the "
        "evaluation sample needs. Median over neurons of b / b*: "
        f"{_ms([m.bias_ratio_predicted.nanmedian().item() for m in measures])}; of b / b^emp: "
        f"{_ms([m.bias_ratio_required.nanmedian().item() for m in measures])}."
    )
    return [text, fig_bias(b, b_star, b_emp, _title(data, "hidden bias against b* and b^emp"))]


# ------------------------------------------------------------------------------ seeds
def _seed_rows(summary: SeedSummary, dims: Sequence[int]) -> list[str]:
    """One markdown row per sector of the `SeedSummary` table."""
    B = summary.self_rotation.shape[0]
    matched_gap = summary.self_rotation - summary.matched
    below = (summary.self_rotation < summary.matched - 2 * summary.matched_sd).sum(dim=0)
    return [
        f"| {a} | {d} | {_ms(summary.between[:, a])} | {_ms(summary.null[:, a])} | "
        f"{_ms(summary.excess[:, a])} | {_ms(summary.self_rotation[:, a])} | "
        f"{_ms(summary.matched[:, a])} | {_ms(matched_gap[:, a])} | {below[a]}/{B} | "
        f"{_ms(summary.self_rotation[:, a] - summary.weights_only[:, a])} | "
        f"{_ms(summary.self_rotation[:, a] - summary.gauge[:, a])} |"
        for a, d in enumerate(dims)
    ]


SEED_HEADER = (
    "| sector | d | between seeds | rotation null | between - null | self-rotation | "
    "Gram-matched reference | self - matched | members below matched - 2 sd | "
    "self - weights only | self - gauge |\n|" + "---|" * 11
)


def _kernel_text() -> str:
    width = math.degrees(math.sqrt(2 / KAPPA))
    return (
        f"kernel exp(kappa (e . e' - 1)) with kappa = {KAPPA:g}: two directions an angle Delta "
        f"apart count about exp(-kappa Delta^2 / 2), 1/e at Delta = {width:.0f} degrees"
    )


def seed_items(data: ToyData) -> list[Item]:
    """Do seeds share an orientation (rotation null), and does a member have an arrangement
    beyond independent directions with its own weights (the Gram-matched reference)? End
    state, then along the chain."""
    if data.B < 2:
        return ["The seed comparison needs at least 2 members."]
    sectors = data.run.sectors
    summary = seed_summary(data.run.W, sectors, N_ROTATIONS, N_DRAWS, N_GAUGE, seed=0)
    table = "\n".join([SEED_HEADER, *_seed_rows(summary, sectors.dims)])
    text = (
        "Within a degenerate sector toy.tex's solution is unique only up to a rotation, so seeds "
        "may break the symmetry differently. The loading similarity compares two weighted sets "
        f"of neuron directions in a sector ({_kernel_text()}). *between - null*: the similarity "
        "of two members against that of one and a Haar-rotated other "
        f"({N_ROTATIONS} rotations); 0 in expectation when each seed orients its arrangement "
        "independently, above 0 if seeds share an orientation (pairs are not independent, so "
        "these SEs are optimistic). *self-rotation*: a member against itself rotated; it is "
        "below 1 for any finite set of directions, by an amount set as much by the weights "
        "n_a,i^2 as by the directions, so it is read against references with the member's own "
        "weights. *Gram-matched* (the reference to read): the member's weights on directions "
        "drawn iid uniform in the sector, mapped linearly so that the block's Gram is the "
        f"member's ({N_DRAWS} draws per member). *weights only*: the same without the Gram "
        "match. *gauge*: Q W with Q Haar in O(N), which spreads each sector's loading over all "
        "N neurons and so changes the weights too; it is shown for comparison only. self - "
        "reference below 0 means an anisotropic arrangement at the kernel's scale; above 0 "
        "means the directions are spread more evenly than independent ones. The SEs of the "
        "self - reference columns are over members, which are independent. A value near 0 "
        "does not exclude an arrangement weaker than the members' spread can show."
    )
    items: list[Item] = [text, table]
    chain = data.chain
    if chain is not None:
        excess, self_rotation = chain_seed_measures(chain.W, sectors, N_ROTATIONS, 0)
        gap = (self_rotation - summary.matched[None]).mean(dim=0)  # (B, M), the chain mean
        items.append(
            f"Along the {len(chain)} chain samples (against the end state's Gram-matched "
            "reference): between - null averaged over samples, "
            f"{_per_sector([f'{v:.3g}' for v in excess.mean(dim=0).tolist()])}; each member's "
            f"chain-mean self - matched, mean ± SE over members, "
            f"{_per_sector([_ms(gap[:, a]) for a in range(sectors.M)])}. Samples of one chain "
            "are correlated, so they add power only as far as they are decorrelated."
        )
    for a in range(sectors.M):
        if sectors.dims[a] != 2:
            continue
        blocks = [
            (W @ sectors.S)[:, sum(sectors.dims[:a]) : sum(sectors.dims[: a + 1])]
            for W in data.run.W
        ]
        angles = [torch.atan2(blk[:, 1], blk[:, 0]) for blk in blocks]
        weights = [blk.square().sum(dim=1) for blk in blocks]
        items.append(
            fig_sector_directions(
                angles,
                weights,
                _title(data, f"sector {a}: neuron directions (stem length n^2), end state"),
            )
        )
    return items


# ------------------------------------------------------------------------------ chain drift
def chain_items(data: ToyData) -> list[Item]:
    """The measures along the chain samples, and their drift from the first half to the second."""
    if not data.cfg.train.samples_on:
        reason = no_samples_reason(data.cfg.train)
        return [f"The chain drift does not apply: {reason}. The end state's measures are above."]
    chain = data.chain
    if chain is None or len(chain) < 2:
        n = 0 if chain is None else len(chain)
        return [f"The chain drift needs at least 2 samples; this run has {n} so far."]
    run, sectors = data.run, data.run.sectors
    measures = chain_measures(chain.epochs, chain.W, chain.b, run.dataset.x, sectors, run.phi)
    series = {"non-negative fraction": measures.nonneg}
    references = {"non-negative fraction": 1.0}
    if sectors.M > 1:  # with one sector the mixing is 0 and q^ has one entry, by definition
        q = run_measures(run)[0].predicted_weights
        series["mixing summary"] = measures.mixing
        series["q^_last / q^_first"] = measures.q[:, :, -1] / measures.q[:, :, 0]
        series["off-block mass"] = measures.off_block
        references |= {
            "q^_last / q^_first": (q[-1] / q[0]).item(),
            "off-block mass": 0.0,
            "mixing summary": 0.0,
        }
    rows = []
    for name, values in series.items():
        drift = half_drift(values)
        ratio = drift.mean / drift.sem if drift.sem > 0 else math.nan
        rows.append(
            f"| {name} | {drift.first:.4g} | {drift.second:.4g} | "
            f"{drift.mean:+.3g} ± {drift.sem:.2g} | {ratio:+.2f} |"
        )
    table = "\n".join(
        [
            (
                "| measure | first half | second half | second - first (mean ± SE over members) "
                "| mean / SE |"
            ),
            "|---|---|---|---|---|",
            *rows,
        ]
    )
    threshold = drift_threshold(data.B)
    text = (
        f"The measures on each of the {len(chain)} chain samples (steps {chain.epochs[0]}.."
        f"{chain.epochs[-1]}), per member and their mean, on the evaluation set. The drift is "
        "each member's mean over the second half of its samples minus that over the first half; "
        "its SE is over members, which are independent. A row is consistent with a plateau over "
        f"the sampled steps when |mean / SE| is below {threshold:.2f}, the two-sided 95% "
        f"Student-t quantile with B - 1 = {data.B - 1} degrees of freedom; with several rows, "
        "one beyond it by chance is not unusual."
    )
    figure = fig_chain_series(chain.epochs, series, _title(data, "along the chain"), references)
    return [text, table, figure]


# ------------------------------------------------------------------------------ temperature
def temperature_items(data: ToyData) -> list[Item]:
    """T_eff beta per window of the run, from the logged param_msd."""
    if data.cfg.train.optimizer != "sgld":
        optimizer = data.cfg.train.optimizer.capitalize()
        text = (
            "T_eff beta does not apply: it compares a step's displacement with the noise SGLD "
            f"injects, and this run is optimised by {optimizer}, which injects none."
        )
        return [text]
    if "param_msd" not in data.history:
        return ["T_eff beta is not available: the history has no param_msd."]
    tc = data.cfg.train
    step = sgld_step(tc, data.cfg.net.N)
    edges, ratio = temperature_windows(
        data.history["epoch"],
        history_array(data.history, "param_msd"),
        step,
        tc.beta,
        N_TEMPERATURE_WINDOWS,
    )
    logged = ~ratio.isnan().any(dim=1)  # a window shorter than log_int holds no log
    finite = ratio[logged]
    text = (
        f"T_eff beta = beta * param_msd / (2 h), h = N lr = {step:.3g}, averaged over the logged "
        f"steps of each of {N_TEMPERATURE_WINDOWS} windows: 1 when a step moves the parameters as "
        "the injected noise alone would; drift and minibatch noise raise it. It is an average "
        "over all parameters, so a few stiff directions could run hot without moving it. "
        f"Last window: {_ms(finite[-1])}; first: {_ms(finite[0])}."
    )
    figure = fig_temperature(edges[1:][logged], finite, _title(data, "effective temperature"))
    return [text, figure]


# ------------------------------------------------------------------------------ output
def output_items(data: ToyData) -> list[Item]:
    """The end-to-end map's agreement with M on the evaluation set."""
    dataset = data.run.dataset
    M = dataset.extras["M"]
    out = output_agreement(dataset.x, dataset.y, net_outputs(data.net, dataset.x), M)
    text = (
        "The output f = V phi(h) / N + c / sqrt(N) against the target y = M z. Fit "
        f"mean (f - y)^2 / mean y^2: {_ms(out.fit)}. The least-squares affine map f ~ A z + c "
        f"(exact for phi = id): ||A - M|| / ||M|| = {_ms(out.map_error)}, ||c|| = "
        f"{_ms(out.offset)}."
    )
    return [text, fig_output_map(M, out.maps, _title(data, "end-to-end map against M"))]
