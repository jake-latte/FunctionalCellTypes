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
    active_neurons,
    cross_sector_mixing,
    gauge_reference,
    loading_norms,
    population_law,
    rotation_null_similarity,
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
    aligned_profile,
    chain_measures,
    chain_mir,
    chain_seed_measures,
    data_covariance,
    disk_grid,
    dominant_sector,
    gram_mean_sem,
    half_drift,
    history_array,
    neuron_order,
    output_agreement,
    plane_fraction,
    population_map,
    representative_neurons,
    sector_plane,
    slice_rates,
    temperature_windows,
)
from fct.toy_view import OverviewRow, ToyData, net_outputs, overview_table

LOSS_PARTS = ("loss", "mse", "weight_l2", "rate_l2", "neg_l2", "bias_l2")
GRID = 41  # points per side of a tuning map
PROFILE_POINTS = 81
N_ROTATIONS = 50  # Haar rotations per sector of the rotation null
N_GAUGE = 20  # gauge draws per member of the gauge reference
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
    counts = {s: sum(r.status == s for r in rows) for s in ("done", "partial", "missing")}
    head = ", ".join(f"{n} {s}" for s, n in counts.items() if n)
    return [f"{len(rows)} settings: {head}. " + OVERVIEW_TEXT, overview_table(rows)]


# ------------------------------------------------------------------------------ loss
def loss_items(data: ToyData) -> list[Item]:
    """The logged loss parts per member and their mean, and their last logged values."""
    parts = {key: history_array(data.history, key) for key in LOSS_PARTS if key in data.history}
    epochs = np.asarray(data.history["epoch"], dtype=float)
    last = "; ".join(f"{key} {np.mean(values[-1]):.4g}" for key, values in parts.items())
    text = (
        f"Logged every {data.cfg.train.log_int} steps on that step's training batch (online "
        f"learning: a fresh batch of {data.cfg.train.batch_size} per step), so the curves carry "
        f"batch noise. The parts are as logged, not weighted: the loss is 0.5 N mse + the "
        f"penalties times their coefficients / (2 beta). Member means at the last logged step "
        f"({int(epochs[-1])}): {last}."
    )
    return [
        text,
        fig_loss_parts(epochs, parts, _title(data, "loss parts (members thin, mean thick)")),
    ]


# ------------------------------------------------------------------------------ MIR
MIR_UNAVAILABLE = (
    "MIR is not available for this setting: its spectrum has one sector, so the latents form a "
    "single factor group, and the MIR compares a neuron's information about two groups or "
    "more. (The run had no MIR monitor either: monitor_int is 0.)"
)


def mir_items(data: ToyData) -> list[Item]:
    """The MIR of the hidden layer for the sector groups over the chain samples, computed post
    hoc with the MIR monitor's estimator; or why it is not available."""
    sectors = data.run.sectors
    if sectors.M < 2:
        return [MIR_UNAVAILABLE]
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
        f"The run had no MIR monitor (monitor_int 0), so the MIR is computed here from the "
        f"{len(chain)} chain samples, with the monitor's estimator (`layer_mir_report`: "
        f"{tc.monitor_bins} rate bins, {tc.monitor_shuffles} shuffles) on the evaluation set "
        f"(P = {len(data.run.dataset.x)}). Factors are the sector-basis latents, groups the "
        f"{sectors.M} sectors, so a neuron that loads one sector scores 1. At the last sample "
        f"(step {chain.epochs[-1]}): corrected {_ms(mir.corrected[-1])}, raw "
        f"{_ms(mir.raw[-1])}, chance {_ms(mir.chance[-1])}. Mean over the samples: corrected "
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


def tuning_average_items(data: ToyData) -> list[Item]:
    """The ensemble's tuning, gauge-free: the aligned profile per sector and the population map
    per sector, each averaged over members."""
    run, sectors = data.run, data.run.sectors
    bias = [None] * data.B if run.b is None else list(run.b)
    t = [
        torch.linspace(-_radius(data, a), _radius(data, a), PROFILE_POINTS)
        for a in range(sectors.M)
    ]
    profiles = np.stack(
        [
            np.stack(
                [
                    aligned_profile(W, b, sectors, run.phi, t[a])[a].numpy()
                    for W, b in zip(run.W, bias, strict=True)
                ],
                axis=1,
            )
            for a in range(sectors.M)
        ]
    )  # (M, T, B)
    counts = torch.stack(
        [
            torch.bincount(dominant_sector(loading_norms(W, sectors)), minlength=sectors.M)
            for W in run.W
        ]
    ).to(torch.float64)
    middle = PROFILE_POINTS // 2
    numbers = _per_sector(
        [
            f"{_ms(counts[:, a])} neurons prefer it; rate at t = -a, 0, +a: "
            + ", ".join(_ms(torch.as_tensor(profiles[a, k])) for k in (0, middle, -1))
            for a in range(sectors.M)
        ]
    )
    text = (
        "Neurons are not aligned across members: for phi = id the law is invariant under "
        "h -> R h (any rotation R of the neurons), and in every setting the neurons' order is "
        "arbitrary, so neuron i of one member has nothing to do with neuron i of another, and "
        "their raw maps are never averaged. Two averages that are meaningful: (1) the aligned "
        "profile: each neuron read along its own preferred direction in its dominant sector, "
        "rate phi(n_a t + b) against the input's projection t on that direction (with every "
        "other sector at 0), averaged over the neurons that prefer the sector, then over "
        "members (thin lines: members, band: SE). (2) The population map: the mean rate over all "
        "of a member's neurons on the sector's disk, which does not depend on the neurons' order "
        "or gauge; the members share S, so it is averaged over members in the sector basis. A "
        "population with no preferred orientation gives a radially symmetric map. "
        f"{numbers}."
    )
    figures = [
        fig_aligned_profiles(
            [x.numpy() for x in t],
            profiles,
            [f"sector {a}" for a in range(sectors.M)],
            _title(data, "aligned tuning profile (member mean ± SE)"),
        )
    ]
    mapped = _mapped_sectors(data)
    if mapped:
        maps = []
        for a in mapped:
            coords, inside, _ = disk_grid(_radius(data, a), GRID)
            plane = sector_plane(sectors.dims[a])
            mean = torch.stack(
                [
                    population_map(W, b, sectors, a, run.phi, coords, plane)
                    for W, b in zip(run.W, bias, strict=True)
                ]
            ).mean(dim=0)
            maps.append(_disk_image(mean, inside))
        figures.append(
            fig_disk_maps(
                np.stack(maps),
                [disk_grid(_radius(data, a), GRID)[2] for a in mapped],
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
    text = (
        f"Sample covariance (mean subtracted) of the P = {len(run.dataset.x)} evaluation inputs "
        "x = z. In the sector basis it is block diagonal with lambda_a I in block a, "
        "lambda_a = a_a^2 / (d_a + 2) for the uniform d_a-ball of radius a_a (toy.tex's "
        "Sigma = S Lambda S^T). Law lambda_a: "
        + ", ".join(f"{v:.4g}" for v in law_lambdas.tolist())
        + "; sample (mean of each block's diagonal): "
        + ", ".join(f"{v:.4g}" for v in cov.sector_lambdas.tolist())
        + f"; largest off-block entry {off.abs().max():.2g}. Eigenvalues: "
        + ", ".join(f"{v:.4g}" for v in cov.eigenvalues.tolist())
        + " against the law's "
        + ", ".join(f"{v:.4g}" for v in cov.law.tolist())
        + ". (Training was online, on fresh batches from the law, not on this sample.)"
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
        f"it (lines between the groups: {sizes} neurons per sector)."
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
        "U itself is not averaged over members: its rows are a gauge choice (for phi = id any "
        "rotation h -> R h of the neurons is an equally likely state; otherwise at least their "
        "order is arbitrary), so the mean of U across members is meaningless. The Gram "
        "Q~ = (W S)^T (W S) is invariant under h -> R h; its member mean estimates E Q~, "
        "predicted block diagonal and isotropic within each block (Q~*_aa = const q_a I). "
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
GAUGE_NOTES = {
    "id": (
        "phi = id: the law is invariant under h -> R h for every rotation R of the neurons "
        "except through the negativity penalty, which alone picks the neurons' basis. So the "
        "per-neuron mixing reads the gauge that penalty selects; only Q~ (above) is "
        "gauge-invariant whatever neg_lambda is."
    ),
    "tanh": (
        "phi = tanh is nearly linear at these rates, so as for id the per-neuron basis is "
        "picked by the negativity penalty, and the mixing reads that choice."
    ),
    "relu": (
        "phi = relu: the rates are non-negative by construction and the rotation gauge is "
        "broken by the nonlinearity itself, so the neurons are physical and their mixing is a "
        "property of the solution, up to the neurons' order."
    ),
}


def mixing_items(data: ToyData) -> list[Item]:
    """The per-neuron cross-sector mixing, per member and pooled."""
    if data.run.sectors.M < 2:
        return ["One sector: the cross-sector mixing is 0 by definition, so it is not shown."]
    measures = run_measures(data.run)
    per_member = [m.mixing for m in measures]
    pooled = torch.cat(per_member)
    pooled = pooled[~pooled.isnan()]
    quiet = (pooled < QUIET_MIXING).to(torch.float64).mean().item()
    text = (
        "Each neuron's m_i = sum_{a != b} n_a n_b / ((M - 1) sum_a n_a^2): 0 when it loads one "
        "sector, 1 when it loads all equally; toy.tex predicts 0. Summary (energy-weighted "
        f"mean over neurons): {_ms([m.mixing_summary for m in measures])}. Pooled over members, "
        f"{quiet:.0%} of the active neurons have m < {QUIET_MIXING}. "
        + GAUGE_NOTES.get(data.cfg.net.phi, "")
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
def _seed_rows(data: ToyData) -> tuple[list[str], dict]:
    run, sectors = data.run, data.run.sectors
    null = rotation_null_similarity(run.W, sectors, N_ROTATIONS, 0)
    off = ~torch.eye(data.B, dtype=torch.bool)
    excess = (null.between - null.null)[off]  # (pairs, M)
    self_rotation = torch.diagonal(null.null, dim1=0, dim2=1).T  # (B, M)
    references = [
        gauge_reference(W, sectors, N_GAUGE, N_ROTATIONS, seed=m) for m, W in enumerate(run.W)
    ]
    ref_mean = torch.stack([r.mean for r in references])
    ref_sd = torch.stack([r.sd for r in references])
    gap = self_rotation - ref_mean
    below = (self_rotation < ref_mean - 2 * ref_sd).sum(dim=0)
    rows = [
        f"| {a} | {sectors.dims[a]} | {_ms(null.between[off][:, a])} | {_ms(null.null[off][:, a])} | "
        f"{_ms(excess[:, a])} | {_ms(self_rotation[:, a])} | {_ms(ref_mean[:, a])} | "
        f"{_ms(gap[:, a])} | {below[a]}/{data.B} |"
        for a in range(sectors.M)
    ]
    return rows, {"ref_mean": ref_mean}


def seed_items(data: ToyData) -> list[Item]:
    """Do seeds share an orientation (rotation null), and does a member have an arrangement
    beyond finite-N sampling (gauge reference)? End state, then along the chain."""
    if data.B < 2:
        return ["The seed comparison needs at least 2 members."]
    sectors = data.run.sectors
    rows, extra = _seed_rows(data)
    table = "\n".join(
        [
            "| sector | d | between seeds | rotation null | between - null | self-rotation | gauge reference | self - reference | members below ref - 2 sd |",
            "|---|---|---|---|---|---|---|---|---|",
            *rows,
        ]
    )
    text = (
        "Within a degenerate sector toy.tex's solution is unique only up to a rotation, so seeds "
        "may break the symmetry differently. The loading similarity (kernel kappa = 10, about "
        "25 degrees) compares two members' weighted neuron directions in a sector. *between - "
        f"null*: the similarity of two members against that of one and a Haar-rotated other "
        f"({N_ROTATIONS} rotations); 0 in expectation when each seed orients its arrangement "
        "independently, above 0 if seeds share an orientation (pairs are not independent, so "
        "these SEs are optimistic). *self - reference*: a member against itself rotated, minus "
        f"the same for the member with its neurons replaced by a gauge-random set with the same "
        f"Gram ({N_GAUGE} draws per member); below 0 means the member has an arrangement beyond "
        "finite-N sampling (an anisotropy at the kernel's scale); above 0 means its weighted "
        "directions cover the sector more evenly than a gauge-random set does. The gauge-random "
        "set also spreads each sector's loading over all N neurons, so the reference changes the "
        "weights as well as the directions. The SE of this column is over members, which are "
        "independent. "
        "Resolution: in earlier tuning a weak modulation below about 18 degrees was estimated "
        "not to be resolvable at B = 8 from end states alone, so a 0 here does not exclude one."
    )
    items: list[Item] = [text, table]
    chain = data.chain
    if chain is not None:
        excess, self_rotation = chain_seed_measures(chain.W, sectors, N_ROTATIONS, 0)
        gap = (self_rotation - extra["ref_mean"][None]).mean(dim=0)  # (B, M), the chain mean
        items.append(
            f"Along the {len(chain)} chain samples (the end-state gauge reference): "
            f"between - null averaged over samples, "
            f"{_per_sector([f'{v:.3g}' for v in excess.mean(dim=0).tolist()])}; each member's "
            f"chain-mean self - reference, mean ± SE over members, "
            f"{_per_sector([_ms(gap[:, a]) for a in range(sectors.M)])}. Samples of one chain "
            "are correlated (the slowest relaxation time was about 5e5 steps in the tuning), so "
            "they add power only as far as they are decorrelated."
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
        rows.append(
            f"| {name} | {drift.first:.4g} | {drift.second:.4g} | {drift.mean:+.3g} ± {drift.sem:.2g} |"
        )
    table = "\n".join(
        [
            "| measure | first half | second half | second - first (mean ± SE over members) |",
            "|---|---|---|---|",
            *rows,
        ]
    )
    text = (
        f"The measures on each of the {len(chain)} chain samples (steps {chain.epochs[0]}.."
        f"{chain.epochs[-1]}), per member and their mean, on the evaluation set. The drift is "
        "each member's mean over the second half of its samples minus that over the first half; "
        "its SE is over members, which are independent, so a drift within about 2 SE of 0 is "
        "consistent with a plateau over the sampled steps."
    )
    if sectors.M > 1:
        text += (
            " The mixing summary is the slowest measure (it fell throughout a 1e6-step tuning "
            "run), so its row is the key plateau check."
        )
    figure = fig_chain_series(chain.epochs, series, _title(data, "along the chain"), references)
    return [text, table, figure]


# ------------------------------------------------------------------------------ temperature
def temperature_items(data: ToyData) -> list[Item]:
    """T_eff beta per window of the run, from the logged param_msd."""
    if "param_msd" not in data.history:
        return ["T_eff beta is not available: the history has no param_msd (not an SGLD run)."]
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
