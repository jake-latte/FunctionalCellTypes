"""Task specs and pure generators for the linear-teacher, object-action and what-where tasks.

Each task is a `TaskSpec` (input size, output size, config validation, generator) so that the
sizes the config validates, `task_dims` reports and the generator produces come from one place.
Generators return a `Dataset` carrying the ground-truth `factors`, their `groups` for
modularity scoring and the `extras` needed to draw further examples. All randomness comes from
a CPU generator seeded with `cfg.seed` and is moved to `device` afterwards, because CPU and
CUDA generators give different streams and the cache key does not include the device.

This module must not import `fct.config` at run time: the config imports `TASK_SPECS` to
validate itself.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import torch
from torch import Tensor

from fct.schema import LatentBound, per_latent_bounds

if TYPE_CHECKING:
    from fct.config import DataConfig

ACTION_NAMES = ("stay", "up", "down", "left", "right")
# (d_row, d_col) of the four moves, in the column order of ACTION_NAMES[1:].
MOVE_STEPS = ((-1, 0), (1, 0), (0, -1), (0, 1))

MOTIF_SIZE = 3  # motifs are 3x3 binary patterns
N_MACRO = 3  # the micro-grid holds N_MACRO x N_MACRO macro-cells
N_MICRO = MOTIF_SIZE * N_MACRO  # micro-grid side: 9, so 81 input pixels
MOTIF_LIBRARY_SIZE = 2 ** (MOTIF_SIZE**2) - 1  # 511 non-empty patterns


@dataclass(frozen=True)
class Dataset:
    x: Tensor  # (P, D_in)
    y: Tensor  # (P, D_out); position task: (P, d)
    Q: Tensor | None  # (D_in, d) orthonormal map for embedding="linear", else None
    period: float | None  # y.max() - y.min() at generation for "fourier", else None
    # Ground-truth task variables, for scoring what the hidden units encode. Each factor is a
    # (P,) tensor: int64 = categorical labels 0..C-1, floating = continuous. `groups` maps a
    # group name to the factor names it contains (a factor that is its own group is a singleton
    # group); `extras` holds tensors needed to draw further examples of the task.
    factors: dict[str, Tensor] | None = None
    groups: dict[str, list[str]] | None = None
    extras: dict[str, Tensor] | None = None


@dataclass(frozen=True)
class TaskSpec:
    input_dim: Callable[[DataConfig], int]
    output_dim: Callable[[DataConfig], int]
    # Raises ValueError for a config the task cannot generate (called by DataConfig and by
    # the generator, which also protects direct calls).
    validate: Callable[[DataConfig], None]
    generate: Callable[[DataConfig, torch.device, torch.dtype], Dataset]


def _singleton_groups(names: list[str]) -> dict[str, list[str]]:
    return {n: [n] for n in names}


def _validate_linear_teacher(cfg: DataConfig) -> None:
    if cfg.D_in <= cfg.n_latents:
        raise ValueError(
            f"D_in (the number of features m) must exceed n_latents; "
            f"got D_in={cfg.D_in}, n_latents={cfg.n_latents}"
        )


def _check_input_dim(cfg: DataConfig, expected: int) -> None:
    if cfg.D_in != expected:
        raise ValueError(
            f"task {cfg.task!r} fixes the input dimension at {expected}; set data.D_in={expected} "
            f"(got D_in={cfg.D_in})"
        )


def _orthonormal_columns(w: Tensor) -> Tensor:
    """The Gram-Schmidt basis of the columns of `w` (m, k): the Q factor of its reduced QR
    decomposition with the sign of each column fixed so that diag(R) >= 0, giving Q^T Q = I_k.

    The sign fix makes Q canonical (column j of Q has a positive overlap with column j of `w`)
    and so independent of the LAPACK backend and the dtype; Q is a deterministic function of
    the Gaussian draws, not a Haar-distributed draw of its own.
    """
    q, r = torch.linalg.qr(w, mode="reduced")
    sign = torch.where(r.diagonal() < 0, -1.0, 1.0).to(q.dtype)  # a zero diagonal counts as +1
    return q * sign


def _scale_latents(u: Tensor, lo: LatentBound, hi: LatentBound) -> Tensor:
    """Latents on [lo, hi] from `u` (..., k) uniform on [0, 1): latent i is
    lo_i + (hi_i - lo_i) u_i.

    Scalar bounds keep the one-line formula, so the values (hence every existing dataset) are
    bit for bit what they were; per-latent bounds are the same formula with (k,) tensors, the
    widths taken in double precision like the scalar's Python float.
    """
    if not isinstance(lo, list) and not isinstance(hi, list):
        return lo + (hi - lo) * u
    los, his = per_latent_bounds(lo, hi, u.shape[-1])
    lo_t = torch.tensor(los, dtype=u.dtype, device=u.device)
    width = torch.tensor([b - a for a, b in zip(los, his)], dtype=u.dtype, device=u.device)
    return lo_t + width * u


def linear_teacher(cfg: DataConfig, device: torch.device, dtype: torch.dtype) -> Dataset:
    """x = Z W_X^T and y = Z W_Y^T for latents Z (P, k) independent and uniform on
    [latent_min, latent_max] (each bound a float, or one float per latent).

    W_X and W_Y are (m, k) with iid N(0, 1/k) entries, fixed by the seed; m = cfg.D_in is the
    number of features of both x and y. With cfg.teacher = "orthonormal" each map is replaced
    by the Gram-Schmidt basis of its columns (`_orthonormal_columns`); the random stream, and
    so Z, is the same as for the Gaussian teacher. This changes the scale: a Gaussian column
    has norm about sqrt(m / k), an orthonormal one norm 1, so the variance of each feature of x
    and y falls by a factor of about k / m; with cfg.orthonormal_scale = "variance_matched" the
    maps are multiplied by sqrt(m / k), so W^T W = (m / k) I and the variance of each feature
    matches the Gaussian teacher's. With cfg.center the training mean of Z is subtracted before
    x and y are formed and kept in extras["z_mean"], which held-out points subtract too (the
    factors are the centred latents). Every latent is its own factor and its own group.
    """
    _validate_linear_teacher(cfg)
    k, m = cfg.n_latents, cfg.D_in
    gen = torch.Generator().manual_seed(cfg.seed)
    # With the default [-1, 1] this is -1 + 2 * rand, bit for bit the symmetric 2 * rand - 1.
    z = _scale_latents(
        torch.rand((cfg.P, k), dtype=dtype, generator=gen), cfg.latent_min, cfg.latent_max
    )
    w_x = torch.randn((m, k), dtype=dtype, generator=gen) / k**0.5
    w_y = torch.randn((m, k), dtype=dtype, generator=gen) / k**0.5
    if cfg.teacher == "orthonormal":
        w_x, w_y = _orthonormal_columns(w_x), _orthonormal_columns(w_y)
        if cfg.orthonormal_scale == "variance_matched":
            # Each map is scaled by its own row count D (W^T W = (D / K) I).
            w_x, w_y = (w * (w.shape[0] / k) ** 0.5 for w in (w_x, w_y))
    extras = {"W_X": w_x, "W_Y": w_y}
    if cfg.center:
        z_mean = z.mean(dim=0)
        z = z - z_mean
        extras["z_mean"] = z_mean
    z = z.to(device)
    extras = {key: value.to(device) for key, value in extras.items()}
    names = [f"z{i}" for i in range(k)]
    return Dataset(
        x=z @ extras["W_X"].T,
        y=z @ extras["W_Y"].T,
        Q=None,
        period=None,
        factors={n: z[:, i].contiguous() for i, n in enumerate(names)},
        groups=_singleton_groups(names),
        extras=extras,
    )


def _min_distance_to_objects(objects: Tensor) -> Tensor:
    """(P, G, G) Manhattan distance from every cell to the nearest object of that sample.

    Samples without objects get a distance larger than any real one (2G), so callers must
    test for emptiness separately. Memory is P * G**4 entries: fine for the small grids used.
    """
    P, G, _ = objects.shape
    rows, cols = torch.meshgrid(torch.arange(G), torch.arange(G), indexing="ij")
    rows, cols = rows.flatten().to(objects.device), cols.flatten().to(objects.device)
    between = (rows[:, None] - rows[None]).abs() + (cols[:, None] - cols[None]).abs()  # (G², G²)
    far = 2 * G
    dist = torch.where(objects.reshape(P, 1, G * G), between[None], far)
    return dist.amin(dim=2).reshape(P, G, G)


def optimal_actions(agent_rc: Tensor, objects: Tensor) -> Tensor:
    """Optimal action of an agent on a G x G grid, as (P, 5) float32 columns
    [stay, up, down, left, right] (up = row-1, down = row+1, left = col-1, right = col+1).

    `agent_rc` is (P, 2) integer (row, col); `objects` is (P, G, G) bool. With Manhattan
    distance: stay = 1 iff there are no objects or the agent stands on one; otherwise stay = 0
    and each move is 1 iff it stays on the grid and lowers the distance to the nearest object
    by exactly one. Several equally good moves are all marked (diagonal and tied objects).
    """
    P, G, _ = objects.shape
    dist = _min_distance_to_objects(objects)
    batch = torch.arange(P, device=objects.device)
    here = dist[batch, agent_rc[:, 0], agent_rc[:, 1]]
    stay = ~objects.flatten(1).any(dim=1) | (here == 0)
    moves = []
    for d_row, d_col in MOVE_STEPS:
        row, col = agent_rc[:, 0] + d_row, agent_rc[:, 1] + d_col
        inside = (row >= 0) & (row < G) & (col >= 0) & (col < G)
        # Clamp so the lookup is valid; out-of-grid moves are masked by `inside`.
        there = dist[batch, row.clamp(0, G - 1), col.clamp(0, G - 1)]
        moves.append(inside & ~stay & (there == here - 1))
    return torch.stack([stay, *moves], dim=1).to(torch.float32)


def _object_action_input_dim(cfg: DataConfig) -> int:
    return 2 * cfg.grid_size**2


def _validate_object_action(cfg: DataConfig) -> None:
    cells = cfg.grid_size**2
    if cfg.max_objects > cells:
        raise ValueError(
            f"max_objects={cfg.max_objects} exceeds the {cells} cells of a "
            f"{cfg.grid_size}x{cfg.grid_size} grid"
        )
    _check_input_dim(cfg, _object_action_input_dim(cfg))


def _random_object_maps(cfg: DataConfig, gen: torch.Generator) -> Tensor:
    """(P, G*G) bool: a uniform number in 0..A of distinct cells per sample, chosen uniformly.

    Ranking iid uniform scores and keeping the n lowest ranks selects a uniformly random
    n-subset of the cells.
    """
    n_cells = cfg.grid_size**2
    n_objects = torch.randint(0, cfg.max_objects + 1, (cfg.P,), generator=gen)
    ranks = torch.rand((cfg.P, n_cells), generator=gen).argsort(dim=1).argsort(dim=1)
    return ranks < n_objects[:, None]


def object_action(cfg: DataConfig, device: torch.device, dtype: torch.dtype) -> Dataset:
    """An agent on a G x G grid (cells row-major) with up to A objects; y is the optimal action.

    The agent's cell is uniform, the object count is uniform on 0..A, and object cells are
    distinct and drawn from all G*G cells, so an object can sit under the agent. x is the
    one-hot agent cell concatenated with the binary object map, shape (P, 2*G*G).
    """
    _validate_object_action(cfg)
    G = cfg.grid_size
    gen = torch.Generator().manual_seed(cfg.seed)
    agent = torch.randint(0, G * G, (cfg.P,), generator=gen)
    objects = _random_object_maps(cfg, gen)
    agent, objects = agent.to(device), objects.to(device)

    agent_rc = torch.stack([agent // G, agent % G], dim=1)
    actions = optimal_actions(agent_rc, objects.reshape(cfg.P, G, G))
    onehot = torch.nn.functional.one_hot(agent, G * G)
    factors = {"position": agent}
    factors |= {f"object_{i}": objects[:, i].long() for i in range(G * G)}
    factors |= {f"action_{n}": actions[:, j].long() for j, n in enumerate(ACTION_NAMES)}
    return Dataset(
        x=torch.cat([onehot, objects], dim=1).to(dtype),
        y=actions.to(dtype),
        Q=None,
        period=None,
        factors=factors,
        groups={
            "position": ["position"],
            "objects": [f"object_{i}" for i in range(G * G)],
            "actions": [f"action_{n}" for n in ACTION_NAMES],
        },
        extras={},
    )


def _motif_library(device: torch.device) -> Tensor:
    """(511, 9) every non-empty binary 3x3 pattern: bit i of the code (least significant
    first) is cell i of the row-major pattern, for codes 1..511."""
    codes = torch.arange(1, MOTIF_LIBRARY_SIZE + 1, device=device)
    return ((codes[:, None] >> torch.arange(MOTIF_SIZE**2, device=device)) & 1).to(torch.int64)


def _place_motifs(where: Tensor, motifs: Tensor) -> Tensor:
    """(P, 81) micro-grids: motif (P, 9) copied into macro-cell `where` (P,), zero elsewhere."""
    macro = torch.nn.functional.one_hot(where, N_MACRO**2).reshape(-1, N_MACRO, N_MACRO)
    patterns = motifs.reshape(-1, MOTIF_SIZE, MOTIF_SIZE)
    # indices [sample, macro row R, pixel row r, macro col C, pixel col c]: flattening them in
    # this order gives the row-major micro-grid with pixel (3R + r, 3C + c).
    grid = torch.einsum("pR,pC,prc->pRrCc", macro.sum(2), macro.sum(1), patterns)
    return grid.reshape(-1, N_MICRO**2)


def _validate_what_where(cfg: DataConfig) -> None:
    if cfg.n_motifs > MOTIF_LIBRARY_SIZE:
        raise ValueError(
            f"n_motifs={cfg.n_motifs} exceeds the {MOTIF_LIBRARY_SIZE} non-empty 3x3 binary "
            "patterns"
        )
    _check_input_dim(cfg, N_MICRO**2)


def what_where(cfg: DataConfig, device: torch.device, dtype: torch.dtype) -> Dataset:
    """A 3x3 motif placed in one of the 3x3 macro-cells of a 9x9 micro-grid.

    The motif library is all 2^9 - 1 = 511 non-empty binary 3x3 patterns (the all-on pattern
    included); the `n_motifs` motifs in use are chosen uniformly without replacement. `where`
    (macro-cell, 9 values, row-major) and `what` (motif index) are drawn independently and
    uniformly. y is the one-hot `where` followed by the one-hot `what`, shape (P, 9 + m).
    """
    _validate_what_where(cfg)
    m = cfg.n_motifs
    gen = torch.Generator().manual_seed(cfg.seed)
    chosen = torch.randperm(MOTIF_LIBRARY_SIZE, generator=gen)[:m]
    where = torch.randint(0, N_MACRO**2, (cfg.P,), generator=gen)
    what = torch.randint(0, m, (cfg.P,), generator=gen)
    chosen, where, what = chosen.to(device), where.to(device), what.to(device)

    motifs = _motif_library(device)[chosen]
    onehot = torch.nn.functional.one_hot
    return Dataset(
        x=_place_motifs(where, motifs[what]).to(dtype),
        y=torch.cat([onehot(where, N_MACRO**2), onehot(what, m)], dim=1).to(dtype),
        Q=None,
        period=None,
        factors={"where": where, "what": what},
        groups=_singleton_groups(["where", "what"]),
        extras={"motifs": motifs.to(dtype)},
    )


def _toy_dims(cfg: DataConfig) -> tuple[int, int]:
    """(K, D_out) of the toy task: K = sum of the sector dimensions."""
    k = sum(cfg.toy_sector_dims)
    return k, k if cfg.toy_D_out is None else cfg.toy_D_out


def _validate_toy(cfg: DataConfig) -> None:
    if len(cfg.toy_sector_dims) != len(cfg.toy_sector_radii):
        raise ValueError(
            "toy_sector_dims and toy_sector_radii must have the same length (one entry per "
            f"sector); got {len(cfg.toy_sector_dims)} and {len(cfg.toy_sector_radii)}"
        )
    if cfg.center:
        raise ValueError(
            "task 'toy' has zero-mean latents by construction; data.center must be false"
        )
    k, d_out = _toy_dims(cfg)
    if d_out < k:
        raise ValueError(
            f"toy_D_out must be at least K = sum(toy_sector_dims) = {k} so that M has "
            f"orthonormal columns; got toy_D_out={d_out}"
        )
    _check_input_dim(cfg, k)


def _uniform_ball(
    d: int, radius: float, n: int, gen: torch.Generator, dtype: torch.dtype
) -> Tensor:
    """(n, d) points uniform in the d-ball of the given radius: a Gaussian direction times
    radius * u^(1/d) with u uniform, because P(|z| <= r) = (r / radius)^d.

    Stream: n * d normals, then n uniforms, from `gen`, on the generator's device.
    """
    direction = torch.randn((n, d), dtype=dtype, generator=gen, device=gen.device)
    direction = direction / direction.norm(dim=1, keepdim=True)
    u = torch.rand((n, 1), dtype=dtype, generator=gen, device=gen.device)
    return direction * radius * u ** (1.0 / d)


def _sector_names(dims: list[int]) -> list[list[str]]:
    return [[f"z{a}_{j}" for j in range(d)] for a, d in enumerate(dims)]


def _toy_dataset(z_blocks: Tensor, s: Tensor, m: Tensor, cfg: DataConfig, extras: dict) -> Dataset:
    """x = z = S z_blocks and y = M z for sector-basis latents `z_blocks` (P, K)."""
    names = _sector_names(cfg.toy_sector_dims)
    flat = [n for group in names for n in group]
    z = z_blocks @ s.T
    return Dataset(
        x=z,
        y=z @ m.T,
        Q=None,
        period=None,
        factors={n: z_blocks[:, i].contiguous() for i, n in enumerate(flat)},
        groups={f"sector{a}": group for a, group in enumerate(names)},
        extras=extras,
    )


def toy(cfg: DataConfig, device: torch.device, dtype: torch.dtype) -> Dataset:
    """The toy task: symmetry-sector latents, x = z and y = M z.

    Sector a (dimension d_a = toy_sector_dims[a], radius a_a = toy_sector_radii[a]) holds a
    latent block uniform in the d_a-ball of radius a_a, independent across sectors, so each of
    its coordinates has variance lambda_a = a_a^2 / (d_a + 2) and Sigma = S Lambda S^T has
    degenerate eigenvalues within a sector. The data latents are z = S z_blocks with S a seeded
    random orthogonal K x K matrix, so the sectors are not coordinate blocks; x = z exactly
    (W_X = I) and y = z M^T with M a seeded (D_out, K) matrix of orthonormal columns.

    Stream (CPU generator seeded with cfg.seed): K^2 normals for S, D_out * K normals for M,
    then each sector's ball draws in order (`_uniform_ball`). S and M come before the samples,
    so `resample` can re-express fresh samples with the reference's S and M.

    factors: the K sector-basis latents z{a}_{j} (S^T z); groups: one per sector.
    extras: S, M, sector_dims, sector_radii, lambdas (per sector) and sector_projectors
    (n_sectors, K, K) with P_a = S_a S_a^T.
    """
    _validate_toy(cfg)
    k, d_out = _toy_dims(cfg)
    gen = torch.Generator().manual_seed(cfg.seed)
    s = _orthonormal_columns(torch.randn((k, k), dtype=dtype, generator=gen))
    m = _orthonormal_columns(torch.randn((d_out, k), dtype=dtype, generator=gen))
    blocks = [
        _uniform_ball(d, a, cfg.P, gen, dtype)
        for d, a in zip(cfg.toy_sector_dims, cfg.toy_sector_radii, strict=True)
    ]
    s_sectors = s.split(cfg.toy_sector_dims, dim=1)
    extras = {
        "S": s,
        "M": m,
        "sector_dims": torch.tensor(cfg.toy_sector_dims),
        "sector_radii": torch.tensor(cfg.toy_sector_radii, dtype=dtype),
        "lambdas": torch.tensor(
            [
                a**2 / (d + 2)
                for d, a in zip(cfg.toy_sector_dims, cfg.toy_sector_radii, strict=True)
            ],
            dtype=dtype,
        ),
        "sector_projectors": torch.stack([sa @ sa.T for sa in s_sectors]),
    }
    z_blocks = torch.cat(blocks, dim=1).to(device)
    return _toy_dataset(
        z_blocks,
        extras["S"].to(device),
        extras["M"].to(device),
        cfg,
        {key: value.to(device) for key, value in extras.items()},
    )


TASK_SPECS: dict[str, TaskSpec] = {
    "linear_teacher": TaskSpec(
        input_dim=lambda cfg: cfg.D_in,
        output_dim=lambda cfg: cfg.D_in,
        validate=_validate_linear_teacher,
        generate=linear_teacher,
    ),
    "object_action": TaskSpec(
        input_dim=_object_action_input_dim,
        output_dim=lambda cfg: len(ACTION_NAMES),
        validate=_validate_object_action,
        generate=object_action,
    ),
    "what_where": TaskSpec(
        input_dim=lambda cfg: N_MICRO**2,
        output_dim=lambda cfg: N_MACRO**2 + cfg.n_motifs,
        validate=_validate_what_where,
        generate=what_where,
    ),
    "toy": TaskSpec(
        input_dim=lambda cfg: _toy_dims(cfg)[0],
        output_dim=lambda cfg: _toy_dims(cfg)[1],
        validate=_validate_toy,
        generate=toy,
    ),
}


def _subtract_training_mean(z: Tensor, reference: Dataset) -> Tensor:
    """`z` (n, k) minus the training mean the reference was centred with (`extras["z_mean"]`);
    `z` itself when the reference is not centred."""
    z_mean = (reference.extras or {}).get("z_mean")
    return z if z_mean is None else z - z_mean.to(z.dtype)


def _redefine_linear_teacher(cfg: DataConfig, new: Dataset, reference: Dataset) -> Dataset:
    z = torch.stack([new.factors[f"z{i}"] for i in range(cfg.n_latents)], dim=1)
    z = _subtract_training_mean(z, reference)
    w_x, w_y = reference.extras["W_X"], reference.extras["W_Y"]
    names = [f"z{i}" for i in range(cfg.n_latents)]
    return Dataset(
        x=z @ w_x.T,
        y=z @ w_y.T,
        Q=None,
        period=None,
        factors={n: z[:, i].contiguous() for i, n in enumerate(names)},
        groups=new.groups,
        extras=reference.extras,
    )


def _redefine_what_where(cfg: DataConfig, new: Dataset, reference: Dataset) -> Dataset:
    motifs = reference.extras["motifs"]
    x = _place_motifs(new.factors["where"], motifs[new.factors["what"]]).to(new.x.dtype)
    return Dataset(
        x=x,
        y=new.y,
        Q=None,
        period=None,
        factors=new.factors,
        groups=new.groups,
        extras=reference.extras,
    )


def _redefine_toy(cfg: DataConfig, new: Dataset, reference: Dataset) -> Dataset:
    extras = reference.extras
    k, d_out = _toy_dims(cfg)
    radii = extras["sector_radii"]
    # The radii are stored in the data dtype, so they equal the config's float64 values only up
    # to that dtype's rounding; the dims and the M shape are integers and match exactly.
    same_radii = radii.shape == (len(cfg.toy_sector_radii),) and torch.allclose(
        radii, torch.tensor(cfg.toy_sector_radii, dtype=radii.dtype)
    )
    same_shape = extras["sector_dims"].tolist() == list(cfg.toy_sector_dims) and tuple(
        extras["M"].shape
    ) == (d_out, k)
    if not (same_radii and same_shape):
        raise ValueError(
            f"reference.extras (sector dims {extras['sector_dims'].tolist()}, radii "
            f"{radii.tolist()}, M shape {tuple(extras['M'].shape)}) does not match the config's "
            f"toy sectors {cfg.toy_sector_dims}, {cfg.toy_sector_radii} and "
            f"(D_out, K) = {(d_out, k)}"
        )
    z_blocks = torch.stack(list(new.factors.values()), dim=1)
    return _toy_dataset(
        z_blocks, reference.extras["S"], reference.extras["M"], cfg, reference.extras
    )


# object_action has no task definition beyond the config: a new seed alone gives new samples.
_REDEFINE: dict[str, Callable[[DataConfig, Dataset, Dataset], Dataset]] = {
    "linear_teacher": _redefine_linear_teacher,
    "object_action": lambda cfg, new, reference: new,
    "what_where": _redefine_what_where,
    "toy": _redefine_toy,
}


def resample(
    cfg: DataConfig, reference: Dataset, seed: int, device: torch.device, dtype: torch.dtype
) -> Dataset:
    """Fresh samples of the task `reference` was generated from, drawn with data seed `seed`.

    A generator draws the task definition (the linear teacher's W_X and W_Y, the what-where
    motif set) from the same seeded stream as the samples, so generating with a new seed alone
    would be a different task. The new samples are re-expressed with the definition held in
    `reference.extras`, so they are held-out data of the same task. Pure: generator outputs
    are unchanged and nothing is read or written on disk.
    """
    if cfg.task not in _REDEFINE:
        raise ValueError(f"resample is defined for tasks {sorted(_REDEFINE)}, not {cfg.task!r}")
    if seed == cfg.seed:
        raise ValueError(f"seed must differ from the reference data seed {cfg.seed}")
    # Never centred on the new sample's own mean: the redefinition subtracts the reference's.
    new_cfg = cfg.model_copy(update={"seed": seed, "center": False})
    new = TASK_SPECS[cfg.task].generate(new_cfg, device, dtype)
    return _REDEFINE[cfg.task](cfg, new, reference)


class Batch(NamedTuple):
    """One step's training samples: x (n, D_in) and y (n, D_out), with a leading member axis
    when stacked over the members of an ensemble (`fct.online.DataStreams`). Read through `.x`
    and `.y` like a `Dataset`, so a training step takes either."""

    x: Tensor
    y: Tensor


# The online samplers below draw for several members at once, each member's numbers from its
# own generator. Everything that could round differently with the shape it runs on (reductions,
# transcendental functions such as pow, matmuls) runs per member on a tensor of the same shape
# whatever the number of members; only single IEEE operations (+, *) are batched across
# members, so member b's samples are bit for bit its generator's alone, on the CPU and on CUDA.
Generators = Sequence[torch.Generator]


def _per_member_map(z: Tensor, *maps: Tensor) -> list[Tensor]:
    """[stack over members b of z[b] @ m^T] for each map m: z (B, n, k) -> (B, n, rows of m)."""
    return [torch.stack([zb @ m.T for zb in z]) for m in maps]


def _draw(gens: Generators, draw: Callable[[torch.Generator], Tensor]) -> Tensor:
    """(B, ...) the stacked draws of every generator, in order."""
    return torch.stack([draw(g) for g in gens])


def _draw_toy(cfg: DataConfig, reference: Dataset, n: int, gens: Generators) -> Batch:
    """n fresh toy samples per generator: each sector's ball draws in order (n * d normals, then
    n uniforms per sector, as `_uniform_ball` draws them), mapped by the reference's S and M as
    `toy` maps its own. No QR and no S or M draws, unlike `resample`."""
    dtype = reference.x.dtype

    def direction(g: torch.Generator, d: int) -> Tensor:
        e = torch.randn((n, d), dtype=dtype, generator=g, device=g.device)
        return e / e.norm(dim=1, keepdim=True)

    def radius_factor(g: torch.Generator, d: int) -> Tensor:
        return torch.rand((n, 1), dtype=dtype, generator=g, device=g.device) ** (1.0 / d)

    blocks = []
    for d, a in zip(cfg.toy_sector_dims, cfg.toy_sector_radii, strict=True):
        # The norm and the power run per member, on its own (n, d) or (n, 1) tensor: on the CPU
        # a reduction or a transcendental may round an element differently by its place in a
        # larger buffer (vectorised body or scalar tail), so batching them would make a member's
        # samples depend on B. The products below are single IEEE operations, the same anywhere.
        e = _draw(gens, lambda g, d=d: direction(g, d))
        r = _draw(gens, lambda g, d=d: radius_factor(g, d))
        blocks.append(e * a * r)
    x = _per_member_map(torch.cat(blocks, dim=-1), reference.extras["S"])[0]
    return Batch(x, _per_member_map(x, reference.extras["M"])[0])


def _draw_linear_teacher(cfg: DataConfig, reference: Dataset, n: int, gens: Generators) -> Batch:
    """n fresh latents per generator, uniform on [latent_min, latent_max], mapped by the
    reference's W_X and W_Y. A centred reference is refused: its offset is the mean of one
    fixed sample."""
    if "z_mean" in (reference.extras or {}):
        raise ValueError("a centred linear teacher (data.center) has no per-step sampler")
    w_x, w_y = _teacher_maps(cfg, reference)
    k = cfg.n_latents
    u = _draw(gens, lambda g: torch.rand((n, k), dtype=w_x.dtype, generator=g, device=g.device))
    z = _scale_latents(u, cfg.latent_min, cfg.latent_max)
    return Batch(*_per_member_map(z, w_x, w_y))


# The tasks online learning (`train.batch_size`) supports, each with its per-step sampler. The
# others are left out: the position task's Fourier period and the grid tasks' discrete laws
# would need samplers of their own, which nothing uses yet.
ONLINE_TASKS: dict[str, Callable[[DataConfig, Dataset, int, Generators], Batch]] = {
    "toy": _draw_toy,
    "linear_teacher": _draw_linear_teacher,
}


def draw_batches(cfg: DataConfig, reference: Dataset, n: int, gens: Generators) -> Batch:
    """(x (B, n, D_in), y (B, n, D_out)): n fresh samples per generator (B of them) of the task
    `reference` was generated from, member b's drawn from gens[b] alone, on the generators'
    device (no copy to or from the CPU, no loop over samples), in the reference's dtype, with
    the task's fixed structure taken from `reference.extras`. The per-step sampler of online
    learning; `resample` draws a whole dataset from a data seed instead. ValueError for a task
    without one (`ONLINE_TASKS`)."""
    if cfg.task not in ONLINE_TASKS:
        raise ValueError(
            f"task {cfg.task!r} has no per-step sampler; online learning supports "
            f"{sorted(ONLINE_TASKS)}"
        )
    if not gens:
        raise ValueError("draw_batches needs at least one generator")
    return ONLINE_TASKS[cfg.task](cfg, reference, n, gens)


def draw_batch(cfg: DataConfig, reference: Dataset, n: int, gen: torch.Generator) -> Batch:
    """(x (n, D_in), y (n, D_out)): `draw_batches` of the one generator `gen`."""
    x, y = draw_batches(cfg, reference, n, [gen])
    return Batch(x[0], y[0])


def _teacher_maps(cfg: DataConfig, reference: Dataset) -> tuple[Tensor, Tensor]:
    """W_X and W_Y of `reference`, each checked to be (D_in, n_latents)."""
    extras = reference.extras or {}
    missing = [key for key in ("W_X", "W_Y") if key not in extras]
    if missing:
        raise ValueError(f"reference.extras lacks the teacher maps {missing}")
    expected = (cfg.D_in, cfg.n_latents)
    shapes = {key: tuple(extras[key].shape) for key in ("W_X", "W_Y")}
    if any(shape != expected for shape in shapes.values()):
        raise ValueError(
            f"teacher maps must have shape (D_in, n_latents) = {expected}; got {shapes}"
        )
    return extras["W_X"], extras["W_Y"]


def latent_lattice_dataset(cfg: DataConfig, reference: Dataset) -> Dataset:
    """One sample per point of the lattice {lo, mid, hi}^k of a linear teacher's latents.

    k = cfg.n_latents, and for latent i lo_i, hi_i = its bounds (`latent_min`, `latent_max`, a
    float or one per latent) and mid_i = (lo_i + hi_i) / 2, giving 3^k rows. Row i is the i-th element of the Cartesian product of the k triples
    (lo_i, mid_i, hi_i): z0 varies slowest, the last latent fastest, so row i is reproducible from i alone (digit j
    of i in base 3, most significant first, selects latent j's value from its triple). x and
    y use the W_X and W_Y in `reference.extras`, so the points are held-out data of the same
    teacher. Pure: nothing is read or written on disk.

    `cfg` must be the DataConfig `reference` was generated from. Its D_in and n_latents are
    checked against the shapes of the maps; `latent_min` and `latent_max` cannot be verified
    from the reference and are taken on trust. The maps are assumed to share `reference.x`'s
    dtype and device, which the result inherits.
    """
    if cfg.task != "linear_teacher":
        raise ValueError(
            f"latent_lattice_dataset is defined for task 'linear_teacher', not {cfg.task!r}"
        )
    w_x, w_y = _teacher_maps(cfg, reference)
    k = cfg.n_latents
    los, his = per_latent_bounds(cfg.latent_min, cfg.latent_max, k)
    triples = [
        torch.tensor([lo, (lo + hi) / 2, hi], dtype=reference.x.dtype, device=reference.x.device)
        for lo, hi in zip(los, his)
    ]
    z = torch.cartesian_prod(*triples).reshape(-1, k)  # reshape: k = 1 yields a 1-D tensor
    z = _subtract_training_mean(z, reference)
    names = [f"z{i}" for i in range(k)]
    return Dataset(
        x=z @ w_x.T,
        y=z @ w_y.T,
        Q=None,
        period=None,
        factors={n: z[:, i].contiguous() for i, n in enumerate(names)},
        groups=_singleton_groups(names),
        extras=reference.extras,
    )
