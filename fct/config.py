"""Hyperparameter schema, JSON I/O and section hashes; the CLI's `init` writes it to
CACHE_DIR/config.json.

Every model forbids unknown keys and is strict about types, so a typo or a "5" where an int
is expected fails at load time instead of silently becoming a default or a coerced value.
Fields are range-constrained too, so impossible values fail at load time naming the field.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Annotated, Any, Literal, Self, get_args

import torch
from pydantic import Field, model_validator

# The constrained types and StrictModel are re-exported: other modules import them from here.
from fct.schema import (
    LatentBound,
    NonNegFloat,
    NonNegInt,
    PosFloat,
    PosInt,
    StrictModel,
    exclude_at_default,
    per_latent_bounds,
)
from fct.spatial import SpatialConfig
from fct.tasks import ONLINE_TASKS, TASK_SPECS

# Version of the training-loss definition (`fct.train.compute_loss`). The loss belongs to the
# train section but is code, not a config field, so it is hashed separately: artefacts made
# under another definition are rejected as stale instead of mixed with new ones. Increase it
# whenever the loss changes in a way the TrainConfig fields do not express. History: 1 summed
# the rate penalty over the samples, 2 averaged it over them, 3 sums it again, 4 scales the
# weight prior by 1 / (2 beta) (beta = 1 for Adam), 5 scales the rate penalty by 1 / (2 beta) too.
LOSS_VERSION = 5
# The last LOSS_VERSION that changed the loss of a config without a rate penalty
# (train.rate_lambda = 0), which is the version hashed for such a config (`hashed_loss_version`):
# version 5 rescales only the rate penalty, so their numbers and caches are those of version 4.
# A loss change that reaches rate-free configs too must raise both constants.
RATE_FREE_LOSS_VERSION = 4

# Version of the network definition (`fct.model.MLP`), folded into every hash that holds the
# net section, for the same reason: a trained net or a mean-field result made with another
# forward pass is rejected as stale. History: 1 read the output from the pre-activation,
# V^T h^L / N; 2 reads it from the post-activation, V^T phi(h^L) / N.
MODEL_VERSION = 2

# Version of the SGLD step rule (`sgld_step`), folded into every hash that holds the train
# section of an SGLD config: a run made under another rule took another step for the same
# `train.lr`, so its artefacts are refused as stale instead of read with the new meaning of lr.
# Adam hashes never carry it, so they keep theirs. History: 1 stepped by lr (and is hashed as
# the absence of the key, so `section_hash(..., sgld_step_version=1)` gives the hashes written
# then); 2 steps by N * lr, which makes lr intensive.
SGLD_STEP_VERSION = 2
SGLD_STEP_VERSIONS = (1, 2)

# Version of the biases (`NetConfig.bias`), folded into every hash that holds the net or the
# train section of a config with biases, and into no other: a bias-free hash never carries it.
# History: 1 added c to the output unscaled and put no prior on the biases (hashed as the
# absence of the key); 2 adds c / sqrt(N) and the prior |b|^2 / (2 bias_var) on b and c
# (`TrainConfig.bias_var`), which change both the forward pass and the loss.
BIAS_VERSION = 2

# Version of the mean-field action (`fct.meanfield`), folded into every hash that holds the
# meanfield section: a solve of another action is another saddle point, so its cache is refused
# as stale instead of read as this one's. History: 1 had no readout determinant term; 2 adds
# (gamma / 2) log det(alpha I + Phi_L), gamma = D_out / net.N, and solves on every training
# point unless meanfield.n_points says otherwise.
MEANFIELD_ACTION_VERSION = 2

# Version of the spatial exact linear solve (`fct.spatial_meanfield` and the spectral path of
# `fct.linear_meanfield`), folded into the hash that holds the meanfield section only when the
# config sets `spatial` and is solved exactly (`MeanFieldConfig.is_exact_linear`): a fix to the
# spatial solve invalidates the spatial solves alone, and no other hash carries it.
SPATIAL_MEANFIELD_VERSION = 1


def reject_latent_range(data: Any) -> None:
    """ValueError naming the replacement fields if `data` (a raw mapping) carries the removed
    `latent_range`; the strict models would reject it anyway, but without saying what to use."""
    if isinstance(data, dict) and "latent_range" in data:
        raise ValueError(
            "latent_range was replaced by latent_min and latent_max (the latents are uniform "
            f"on [latent_min, latent_max]); for latent_range={data['latent_range']!r} set "
            "latent_min=-latent_range and latent_max=latent_range"
        )


Teacher = Literal["gaussian", "orthonormal"]
# "unit": orthonormal maps (W^T W = I). "variance_matched": scaled by sqrt(D / K), so W^T W =
# (D / K) I and each feature has the variance of a Gaussian map's (entries N(0, 1 / K)).
OrthonormalScale = Literal["unit", "variance_matched"]


def require_orthonormal_for_scale(teacher: Teacher, scale: OrthonormalScale) -> None:
    """ValueError unless `scale` is "unit" or the teacher is orthonormal: the scale rescales
    orthonormal maps and has no meaning for the Gaussian teacher, so it is refused, not ignored."""
    if scale != "unit" and teacher != "orthonormal":
        raise ValueError(
            f'orthonormal_scale={scale!r} rescales orthonormal maps and needs teacher="orthonormal"; '
            f"got teacher={teacher!r}"
        )


class DataConfig(StrictModel):
    """Data settings. `task` selects the generator and only that task's fields are read: the
    fields of other tasks are ignored, but they still enter the cache hash, so changing one
    makes an existing data cache stale. Sizes and counts are PosInt (>= 1) except
    `max_objects` (>= 0). Constraints between fields (latent_min < latent_max, the task's
    fixed D_in, max_objects <= grid_size**2, n_motifs <= 511, D_in > n_latents) are checked
    here so a bad config fails at load time.
    """

    # `task` selects the generator; the fields below it are grouped by the task that reads them.
    task: Literal["position", "linear_teacher", "object_action", "what_where", "toy"] = "position"
    P: PosInt = 4096
    # position: input dimension of the embedding. linear_teacher: the number of features m of
    # both x and y. object_action / what_where: fixed by the task (2*grid_size**2 / 81) and
    # checked by make_dataset.
    D_in: PosInt = 64
    # position
    d: PosInt = 2
    var: PosFloat = 10.0
    cov: list[list[float]] | None = None  # None -> identity
    embedding: Literal["linear", "fourier"] = "fourier"
    # linear_teacher
    n_latents: PosInt = 3
    # The latents are independent and uniform on [latent_min, latent_max]; each bound is one float
    # for every latent, or a list of n_latents floats (latent i on [latent_min[i], latent_max[i]]).
    latent_min: LatentBound = -1.0
    latent_max: LatentBound = 1.0
    # W_X, W_Y: iid N(0, 1/k) entries, or the orthonormal-column Q factor of those draws.
    teacher: Teacher = "gaussian"
    orthonormal_scale: OrthonormalScale = "unit"
    # Subtract the training sample mean of the latents Z exactly, before x and y are formed;
    # held-out points subtract the same (training) mean, so the map is a fixed affine transform.
    center: bool = False
    # object_action
    grid_size: PosInt = 5
    max_objects: NonNegInt = 3
    # what_where
    n_motifs: PosInt = 8
    # toy: z is uniform in a ball of radius toy_sector_radii[a] and dimension toy_sector_dims[a]
    # in each symmetry sector a (independently), rotated by a seeded orthogonal S. D_in is fixed
    # at K = sum(toy_sector_dims); the output dimension is toy_D_out (None -> K, else >= K).
    # All three enter the hash only off their defaults (`HASH_OMITTED_AT_DEFAULT`).
    toy_sector_dims: list[PosInt] = Field(default_factory=lambda: [2, 2], min_length=1)
    toy_sector_radii: list[PosFloat] = Field(default_factory=lambda: [1.0, 1.0])
    toy_D_out: PosInt | None = None
    seed: int = 0

    @model_validator(mode="before")
    @classmethod
    def _latent_range_was_replaced(cls, data: Any) -> Any:
        reject_latent_range(data)
        return data

    @model_validator(mode="after")
    def _latent_interval_is_nonempty(self) -> Self:
        per_latent_bounds(self.latent_min, self.latent_max, self.n_latents)
        return self

    @model_validator(mode="after")
    def _scale_needs_an_orthonormal_teacher(self) -> Self:
        require_orthonormal_for_scale(self.teacher, self.orthonormal_scale)
        return self

    @model_validator(mode="after")
    def _fourier_needs_even_D_in(self) -> Self:
        # The fourier embedding stacks cos and sin features, so D_in must split into pairs.
        if self.task == "position" and self.embedding == "fourier" and self.D_in % 2:
            raise ValueError(
                f"D_in must be even for the fourier embedding (cos/sin pairs); got {self.D_in}"
            )
        return self

    @model_validator(mode="after")
    def _task_accepts_the_fields(self) -> Self:
        # Each non-position task checks its own constraints (sizes that must agree, limits).
        if self.task in TASK_SPECS:
            TASK_SPECS[self.task].validate(self)
        return self


Phi = Literal["relu", "tanh", "sigmoid", "id"]
InitLaw = Literal["standard", "prior"]
Readout = Literal["N", "sqrt_D_over_N"]
Optimizer = Literal["adam", "sgld"]
MonitorKind = Literal["mir", "spectrum"]


class NetConfig(StrictModel):
    N: PosInt = 100
    L: PosInt = 3
    g: PosFloat = 1.0
    phi: Phi = "relu"
    seed: int = 0
    # Ensemble size: B > 1 trains B non-interacting copies of the network in one run
    # (`fct.model.EnsembleMLP`); they share the data and differ in initial weights and SGLD
    # noise. B enters the hash only when it is not 1, so single-network caches keep theirs.
    B: PosInt = 1
    # Initial weights: "standard" draws every parameter N(0, 1); "prior" draws W from its prior,
    # N(0, (K_post (x) K_pre) / weight_lambda) with the kernels the trained prior encodes (the
    # floored M^{-1} under the penalty, K itself under "whitened", I without a spatial prior),
    # from the same standard-normal draw (`fct.train.make_net_from_config`). Hashed only as
    # "prior", so every earlier cache keeps its hash; the whitened parametrisation requires it.
    init: InitLaw = "standard"
    # Scale of the linear readout, Z = c V^T phi(h^L) / N: "N" has c = 1, "sqrt_D_over_N" has
    # c = sqrt(D_out) (`fct.model.readout_gain`), which keeps both the fit and the kernel O(1)
    # in the large-data limit (latex/notes/large_data_saddle_point.tex, Section 6). Hashed only
    # when it is not "N", so every earlier cache keeps its hash.
    readout: Readout = "N"
    # Biases (`fct.model.MLP`): a hidden bias b_l per layer inside the pre-activation,
    # h^l = W_l phi(h^{l-1}) + b_l, and an output bias c outside the readout gain,
    # Z = c_r V^T phi(h^L) / N + c / sqrt(N). They start at 0 and are not in the weight penalty;
    # their prior N(0, train.bias_var) is a loss term of its own (`fct.train.compute_loss`). The
    # mean-field theories and the spatial prior do not describe them and refuse them
    # (`refuse_bias`). Hashed only when true (with `BIAS_VERSION`), so every bias-free cache
    # keeps its hash.
    bias: bool = False


class BiasUnsupportedError(ValueError):
    """A theory or prior that has no biases in its model was given a net with them."""


def refuse_bias(net: NetConfig, reader: str) -> None:
    """BiasUnsupportedError naming `reader` when the net has biases (`net.bias`): the mean-field
    theories and the spatial prior are derived for the bias-free network, and a bias would
    otherwise be silently left out of their predictions."""
    if net.bias:
        raise BiasUnsupportedError(
            f"{reader} describes the network without biases, but net.bias is true; set "
            "net.bias = false"
        )


class OnlineUnsupportedError(ValueError):
    """A theory that assumes one fixed dataset was given an online run (`train.batch_size`)."""


def refuse_online(train: "TrainConfig", reader: str) -> None:
    """OnlineUnsupportedError naming `reader` when the run learns online: the mean-field and
    linear theories, the Gibbs sampler and the continuation describe the posterior of one fixed
    dataset of data.P samples, which an online run never trains on (it is its evaluation set)."""
    if train.online:
        raise OnlineUnsupportedError(
            f"{reader} describes training on one fixed dataset, but train.batch_size is "
            f"{train.batch_size} (online learning on fresh batches); set train.batch_size = null"
        )


class TrainConfig(StrictModel):
    n_epochs: NonNegInt = 15_000
    # Adam's step size; under SGLD the intensive learning rate, whose step is N * lr with
    # N = net.N (`sgld_step`): with the 1/N readout the data term's curvature per weight is
    # O(1 / N), so a fixed lr gives the data dynamics the same time scale at every N. Under
    # net.readout "sqrt_D_over_N" it is O(1) (the output scales by sqrt(D_out), the curvature by
    # D_out), so N * lr * lambda_max grows like N at fixed lr: check it at the widths in use.
    lr: PosFloat = 1e-3
    # The loss carries the weight prior as weight_lambda / (2 beta) * quadratic form and the rate
    # penalty as rate_lambda / (2 beta) * sum phi^2, with beta = `beta` for SGLD and 1 for Adam
    # (`fct.train.prior_coefficient`, `fct.train.rate_coefficient`), so beta L carries
    # (rate_lambda / 2) sum phi^2: rate_lambda is the notes' r.
    weight_lambda: NonNegFloat = 2e-4
    rate_lambda: NonNegFloat = 1e-3
    # The prior variance of the biases (net.bias): the loss carries 1 / (2 beta bias_var) times
    # sum_l |b_l|^2 + |c|^2, with beta as for weight_lambda (`fct.train.bias_prior_coefficient`),
    # so the law exp(-beta L) holds every bias N(0, bias_var) at every beta, and Adam's loss the
    # ridge |b|^2 / (2 bias_var). A variance, not a precision like weight_lambda: the biases are
    # O(1) numbers, and bias_var = 1 says so directly. It lives here, beside weight_lambda,
    # because it is a coefficient of the loss (`loss_coefficients` reads the train section
    # alone). Hashed exactly when net.bias is true, at any value, since it then shapes the law;
    # without biases it is not hashed and must stay at its default (`Config`).
    bias_var: PosFloat = 1.0
    # The negativity penalty neg_lambda / (2 beta) * sum min(phi(h), 0)^2 over samples, neurons
    # and hidden layers (`fct.train.neg_coefficient`): a soft constraint h >= 0 with the same
    # beta convention as the rate penalty. Identically 0 for relu. Hashed only above 0
    # (`HASH_OMITTED_AT_DEFAULT`); the loss of a config without it is unchanged, so it needs no
    # loss version of its own (the hash carries the field itself).
    neg_lambda: NonNegFloat = 0.0
    log_int: PosInt = 100
    save_int: PosInt = 100
    seed: int = 0
    # Training monitor: monitor_int = 0 disables it; bins and shuffles are the MIR monitor's.
    # The settings that shape the history are hashed with the run, so a cached run always
    # matches the monitor that produced it (bins and shuffles not under the spectrum monitor).
    monitor_int: NonNegInt = 0
    monitor_bins: Annotated[int, Field(ge=2)] = 10
    monitor_shuffles: PosInt = 5
    # Which monitor runs every monitor_int epochs (`fct.monitor.make_monitor`): the MIR, or the
    # tuning-map spectra and angle statistics. Hashed only as "spectrum", so every cache made
    # with the MIR monitor keeps its hash.
    monitor_kind: MonitorKind = "mir"
    # "sgld" adds Gaussian noise of variance 2 * step / beta to every step of size
    # step = N * lr (see fct.sgld, `sgld_step`). `beta`
    # is read only by SGLD; both fields enter the hash only for SGLD (`section_hash`), so
    # adam runs keep the hashes they had before these fields existed.
    optimizer: Optimizer = "adam"
    beta: PosFloat = 1.0
    # Posterior samples along each SGLD chain (`fct.samples`): the parameters of every member
    # at epochs sample_start, sample_start + sample_int, ... <= n_epochs, each written to
    # train/samples/sample_<epoch>.pt in float32. sample_int = 0 draws none (the default);
    # sample_start is the burn-in and sample_int the mixing interval, in epochs. Both fields
    # enter the hash only off their defaults (`HASH_OMITTED_AT_DEFAULT`).
    sample_start: NonNegInt = 0
    sample_int: NonNegInt = 0
    # SGLD draws each member's noise from a generator of its own (`fct.train.member_noise_seed`)
    # instead of the one global stream, so member b's chain depends on b alone and an extended
    # ensemble equals a from-scratch one of B + K bit for bit. Sampling needs it (the samples
    # of an extension must be a from-scratch run's); SGLD runs without it keep the global
    # stream. Adam draws no noise, so it is refused there. Hashed only when True.
    member_noise: bool = False
    # The largest sample store a run may write, in bytes (samples x B x parameters x 4), checked
    # at run start. Never hashed (`UNHASHED_TRAIN_FIELDS`): it changes no number, and raising
    # it to extend a finished run must not make that run stale. It is a limit per setting on
    # the final store: not the peak during an extension (the old store, the staging copy and a
    # temporary file), nor the sum over the settings of an experiment.
    max_sample_bytes: PosInt = 20 * 10**9
    # Online learning: None (the default) trains full-batch on the dataset of data.P samples;
    # an int makes every step draw, for each member, a fresh batch of batch_size samples from
    # the task's law (`fct.online`), with the dataset's fixed structure (the toy task's S and M,
    # the teacher maps). The dataset is then the fixed evaluation set (monitors, analyses, the
    # SGLD start check), never trained on, and the loss's rate and negativity terms are means
    # over the batch rather than sums (`fct.train.LossCoefficients.per_sample`). One field
    # rather than a switch and a size, so no config can be online without a batch. An "epoch"
    # is then one step: n_epochs, log_int, save_int, monitor_int and the sample schedule count
    # steps. Hashed only when set (`HASH_OMITTED_AT_DEFAULT`).
    batch_size: PosInt | None = None

    @property
    def samples_on(self) -> bool:
        """Whether this run writes posterior samples."""
        return self.sample_int > 0

    @property
    def online(self) -> bool:
        """Whether every step trains on a fresh batch (`batch_size` set), not the dataset."""
        return self.batch_size is not None

    @model_validator(mode="after")
    def _the_sample_schedule_is_coherent(self) -> Self:
        if self.sample_start > 0 and not self.samples_on:
            raise ValueError(
                f"train.sample_start is {self.sample_start} but train.sample_int is 0, which "
                "draws no samples; set sample_int > 0 (the epochs between samples), or leave "
                "sample_start at 0"
            )
        if not self.samples_on:
            return self
        if self.sample_start > self.n_epochs:
            raise ValueError(
                f"train.sample_start is {self.sample_start}, after the last epoch "
                f"(n_epochs={self.n_epochs}), so no sample would be drawn"
            )
        # Adam has no stationary law: its states along a run are an optimisation path, not
        # draws from the posterior these samples stand for.
        if self.optimizer != "sgld":
            raise ValueError(
                f'train.sample_int is {self.sample_int} but train.optimizer is "{self.optimizer}"; '
                "posterior samples are drawn only along SGLD chains"
            )
        return self

    @model_validator(mode="after")
    def _member_noise_goes_with_sgld_and_sampling(self) -> Self:
        if self.member_noise and self.optimizer != "sgld":
            raise ValueError(
                f'train.member_noise is true but train.optimizer is "{self.optimizer}"; only '
                "SGLD draws noise, so there is no stream to give each member"
            )
        if self.samples_on and not self.member_noise:
            raise ValueError(
                f"train.sample_int is {self.sample_int} but train.member_noise is false; "
                "posterior samples need each member's noise on a stream of its own, so that an "
                "extended ensemble's samples equal a from-scratch run's: set "
                "train.member_noise = true"
            )
        return self

    @model_validator(mode="after")
    def _the_spectrum_monitor_runs(self) -> Self:
        # monitor_int = 0 runs no monitor, so a "spectrum" kind would be hashed into a run whose
        # history holds no spectra.
        if self.monitor_kind == "spectrum" and self.monitor_int == 0:
            raise ValueError(
                'train.monitor_kind is "spectrum" but train.monitor_int is 0, which disables the '
                'monitor; set monitor_int > 0, or leave monitor_kind at "mir"'
            )
        return self


def law_beta(optimizer: Optimizer, beta: float) -> float:
    """The inverse temperature of the law exp(-beta L) the optimiser targets: `beta` under SGLD,
    1 under Adam, which has no temperature. It takes the two fields rather than a TrainConfig so
    the notebooks can derive weight_lambda from their loss coefficient before building one."""
    if optimizer not in get_args(Optimizer):
        raise ValueError(f"unknown optimizer {optimizer!r}; expected one of {get_args(Optimizer)}")
    return beta if optimizer == "sgld" else 1.0


def sgld_step(train: TrainConfig, N: int) -> float:
    """The SGLD step size (the Euler-Maruyama dt) of `train` on a net of width `N`: N * lr, so
    `train.lr` is intensive. The one place that turns lr into an SGLD step: the optimiser
    (`fct.train._make_optimiser`), the run-start step checks and the migration of old
    experiments all read it here. ValueError for Adam, whose step is lr itself."""
    if train.optimizer != "sgld":
        raise ValueError(f"train.optimizer is {train.optimizer!r}: only SGLD steps by N * lr")
    return N * train.lr


def lr_text(train: TrainConfig, N: int) -> str:
    """`lr = ...` for a run description; under SGLD also the step it takes, `step N lr = ...`
    (`sgld_step`), so a reader never takes the intensive lr for the step."""
    if train.optimizer != "sgld":
        return f"lr = {train.lr:g}"
    return f"lr = {train.lr:g} (step N lr = {sgld_step(train, N):g})"


def hashed_loss_version(train: TrainConfig) -> int:
    """The loss version folded into a hash that holds `train`: `LOSS_VERSION`, or
    `RATE_FREE_LOSS_VERSION` when the config has no rate penalty, whose loss it still defines."""
    return LOSS_VERSION if train.rate_lambda > 0 else RATE_FREE_LOSS_VERSION


# Solver fields that no longer exist, at the value every hash written while they did holds
# (`MeanFieldConfig.hash_payload` keeps them there, so those hashes do not move). A config that
# sets one at that value loads (every saved config.json has the key); at any other value it is
# rejected, since the value would be ignored. The text says what took the field's place.
RETIRED_SOLVER_FIELDS: dict[str, Any] = {"max_mc_err": 1.0}
_RETIRED_BECAUSE = {
    "max_mc_err": "a step's Monte Carlo error is now bounded relative to that of the accepted "
    "point before it, by max_mc_err_growth (an absolute bound rejected every step of a solve "
    "with few chains)",
}


class SolverConfig(StrictModel):
    """How the saddle point is found: Algorithm 1, the single-site sampler, the initial guess,
    logging and checkpoints. `MeanFieldConfig` holds the equations being solved.

    `sampler` picks the single-site expectations: persistent HMC chains ("hmc") or
    self-normalised importance sampling from the Gaussian prior ("importance", see
    `fct.importance`). Only HMC reads n_chains, n_leap, eps0, target_accept, adapt_rate,
    precondition, max_div_frac and eps_collapse; only importance sampling reads the importance
    block; both read everything else (a run is n_trans / n_trans_outer transitions of either).
    """

    sampler: Literal["hmc", "importance"] = "hmc"
    # Algorithm 1
    n_outer: PosInt = 300
    n_inner_max: PosInt = 30
    inner_tol: PosFloat = 1e-2
    inner_tol_mc: PosFloat = 2.0
    eta_phi: PosFloat = 0.05
    eta_phihat: PosFloat = 0.05
    eta_max: PosFloat = 0.25
    eta_grow: PosFloat = 1.1
    max_backtrack: PosInt = 8
    eta_min_rel: NonNegFloat = 1e-3
    max_div_frac: NonNegFloat = 0.02
    max_h2_growth: PosFloat = 10.0
    # A run whose sample scale ||h||^2/P exceeds max_h2_prior_ratio times the prior's (mean
    # diagonal of Sigma) is unhealthy, however it got there: max_h2_growth bounds only the jump
    # from the point before, so a scale can climb by steps or start a run already escaped.
    # Legitimate solves sit at 1 to 6; escaped HMC chains on a non-normalisable tilt at 3e3.
    max_h2_prior_ratio: PosFloat = 100.0
    # A run whose Monte Carlo error of <psi psi^T>, per transition (MC error x sqrt(transitions),
    # so runs of different length compare), exceeds max_mc_err_growth times that of the
    # accepted point before it is unhealthy: the step made the sampler mix worse. The size of
    # the MC error is a property of the sample size, which no revert cures, so only its growth
    # is held against a step. A backstop: a ratio of 10 is about a hundredfold ESS drop under
    # HMC, where the h2, divergence and step-size checks normally fire first, and under
    # importance sampling it overlaps min_ess_drop. Not lower: the estimate is itself noisy
    # (fourth moments, the lag-1 ESS estimate), and sound relu runs differ by up to 6x from the
    # point before (tanh ones by 1.3x).
    max_mc_err_growth: PosFloat = 10.0
    eps_collapse: NonNegFloat = 1e-2
    project_tilt: bool = True
    tilt_floor: Annotated[float, Field(ge=0, lt=1)] = 0.05
    max_rel_step: PosFloat = 0.1
    # Step control (`fct.meanfield`). inner_step_control "progress" also rejects an inner step
    # after which a layer's inner residual exceeds the smallest one accepted in that ascent by
    # more than the convergence tolerance, whose Monte Carlo part it caps at 0.5; "health"
    # validates a step on sampler health alone. eta_max caps only the outer step size;
    # eta_max_phihat caps each layer's inner one. phi_step_scale "kernel" steps Phi_l along
    # Phi_l dS/dPhi_l Phi_l, the Newton direction of a Gaussian layer (eta = 2 is a full Newton
    # step there; a bounded phi responds several times more weakly, hence the cap of 0.25),
    # "trace" along c_l^2 dS/dPhi_l with c_l = tr(Phi_l)/P. inner_start "target" restarts every
    # inner ascent of the last layer at its Stein target -2c A Y Y^T A (exact, no sampling), so
    # directions of Phi_hat_L the kernel barely responds to cannot collect Monte Carlo noise
    # across outer steps; the last layer's outer step is then a damped stochastic Picard step,
    # whose convergence measure is history["picard_resid"]. "previous" continues from the last
    # tilt. STEP_CONTROL_LEGACY with eta_max = 1 is the plain Algorithm 1.
    inner_step_control: Literal["health", "progress"] = "progress"
    eta_max_phihat: PosFloat = 0.25
    phi_step_scale: Literal["trace", "kernel"] = "kernel"
    inner_start: Literal["previous", "target"] = "target"
    # A tripwire for a lost tilt, not a convergence test: `solve` raises UnconvergedSolveError
    # instead of returning (and writing final.pt) when, in some layer, the largest Stein
    # fixed-point residual of Phi_hat over the last tilt_tripwire_steps outer steps is >=
    # tilt_tripwire_resid. A tilt near 0 (e.g. projected away) has a residual near 1; an
    # unconverged solve with a residual below the tripwire passes, so judge convergence from the
    # history.
    tilt_tripwire_resid: PosFloat = 0.9
    tilt_tripwire_steps: PosInt = 3
    pd_floor_rel: PosFloat = 1e-8
    inv_floor_rel: PosFloat = 1e-4
    # Sampler runs (HMC-only: n_chains, n_leap, eps0, target_accept, adapt_rate, precondition)
    n_chains: PosInt = 2048
    n_trans: PosInt = 2
    n_trans_outer: PosInt = 5
    n_leap: PosInt = 10
    eps0: PosFloat = 0.05
    target_accept: Annotated[float, Field(gt=0, lt=1)] = 0.75
    adapt_rate: PosFloat = 0.05
    warmup_trans: PosInt = 200
    sample_dtype: Literal["float32", "float64"] = "float32"
    jitter_rel: PosFloat = 1e-6
    precondition: bool = True
    # Importance sampling: draws per transition (n_trans / n_trans_outer transitions per run,
    # as for HMC) and the proposal N(0, s^2 Sigma) with s = importance_proposal_scale.
    # min_ess_drop: a step is reverted (and its step size halved, as with max_h2_growth) when
    # the ESS fraction after it is below min_ess_drop times that of the accepted point before it.
    # min_ess_frac: the ESS fraction every accepted point must reach; below it the prior
    # proposal is inadequate for the problem and `solve` raises. Both enter the importance
    # hash (conservative: lowering the floor after a raise starts a fresh cache directory
    # rather than resuming the raised run's checkpoints).
    n_importance_samples: PosInt = 4096
    importance_proposal_scale: PosFloat = 1.0
    min_ess_drop: Annotated[float, Field(gt=0, le=1)] = 0.1
    min_ess_frac: Annotated[float, Field(ge=0, le=1)] = 0.01
    # The exact linear solve (phi = id, `meanfield.linear_single_site` "exact"; see
    # `fct.linear_meanfield`): a damped Picard iteration of the saddle-point equations from the
    # prior, on the range of Phi0. Its residual is the saddle-point residual
    # max_l ||Phi_l^a - Phi_l|| / ||Phi_l|| (Phi^a: the kernels (a) gives at the tilts the
    # kernels imply). It starts at the damping linear_eta and halves it (it never grows back)
    # whenever a sweep's new tilts are not normalisable or its residual exceeds both linear_tol
    # and the largest residual of the last 10 accepted sweeps; it stops when the residual is
    # below linear_tol, and raises UnconvergedSolveError below linear_eta_min or after
    # linear_max_sweeps sweeps, or when 50 of its last 100 sweeps had non-normalisable tilts.
    # linear_tol is a threshold on that residual, not on the kernels' error: at slow
    # contraction (L >= 2 with a rate tilt) the error, about residual / (1 - rho), can be ten to
    # a thousand times linear_tol (history: exact_error_estimate). The part the data moved,
    # ||Phi - Phi_prior|| / ||Phi|| against the saddle point without data (the same iteration at
    # Y = 0, solved first), can be far more accurate, since the two solves' errors may cancel in
    # it; it is resolved only above max(100 eps, LEARNED_ERROR_FACTOR x the error estimates of
    # the two solves added), at or below which the solve warns that it is the prior to the
    # precision of the solves (history: exact_learned, exact_learned_resolved,
    # exact_prior_converged). linear_accel "anderson" accelerates the iteration: each sweep is
    # first tried as a type-II Anderson extrapolation over the last linear_anderson_depth steps
    # (mixing = the current damping), taken only when its tilts are normalisable and its
    # residual is finite and below the current one; otherwise the extrapolation memory restarts
    # and the damped Picard sweep above is taken (history: exact_accel, whether a sweep was
    # extrapolated). Under it the error estimate is residual / min |mu|, mu the Ritz values of
    # J - I (J the Picard map's Jacobian) on the span of the past steps, residual / (1 - rho)
    # for one real slow mode, and the learned part's cancellation is no longer guaranteed (the
    # two solves need not stop at the same point of a common convergence; with weak data most
    # of it survives). "none" is the damped Picard iteration alone. Only the exact solve reads
    # these six, and only its hash holds them (`EXACT_LINEAR_FIELDS`; linear_anderson_depth
    # only under "anderson").
    linear_tol: PosFloat = 1e-10
    linear_eta: Annotated[float, Field(gt=0, le=1)] = 1.0
    linear_eta_min: PosFloat = 1e-6
    linear_max_sweeps: PosInt = 10_000
    linear_accel: Literal["anderson", "none"] = "anderson"
    linear_anderson_depth: PosInt = 5
    # Initial guess, logging, checkpoints, randomness
    init: Literal["lazy", "gaussian", "net"] = "lazy"
    n_init_samples: PosInt = 20_000
    log_int: PosInt = 5
    save_int: PosInt = 10
    seed: int = 0

    @model_validator(mode="before")
    @classmethod
    def _retired_fields_only_at_their_last_value(cls, data: Any) -> Any:
        if not isinstance(data, dict) or not data.keys() & RETIRED_SOLVER_FIELDS.keys():
            return data
        for key, value in RETIRED_SOLVER_FIELDS.items():
            if key in data and data[key] != value:
                raise ValueError(
                    f"{key}={data[key]!r} is no longer a setting ({_RETIRED_BECAUSE[key]}); "
                    "delete the key"
                )
        return {k: v for k, v in data.items() if k not in RETIRED_SOLVER_FIELDS}


# The solver fields that existed before the sampler choice. They enter the mean-field result
# hash exactly as they did then (flat, next to the problem fields), so results solved before
# the sampler choice existed stay valid. log_int and save_int change no number but are among
# them: dropping them would change every existing hash (RETIRED_SOLVER_FIELDS holds those
# that are no longer settings).
LEGACY_SOLVER_FIELDS = (
    "n_outer", "n_inner_max", "inner_tol", "inner_tol_mc", "eta_phi", "eta_phihat", "eta_max",
    "eta_grow", "max_backtrack", "eta_min_rel", "max_div_frac", "max_h2_growth",
    "eps_collapse", "project_tilt", "tilt_floor", "max_rel_step", "pd_floor_rel",
    "inv_floor_rel", "n_chains", "n_trans", "n_trans_outer", "n_leap", "eps0", "target_accept",
    "adapt_rate", "warmup_trans", "sample_dtype", "jitter_rel", "precondition", "init",
    "n_init_samples", "log_int", "save_int", "seed",
)  # fmt: skip
# Fields that enter the result hash only when sampler == "importance": with "hmc" they change
# nothing, and leaving them out keeps the hash of an HMC solve what it always was.
IMPORTANCE_FIELDS = (
    "sampler", "n_importance_samples", "importance_proposal_scale", "min_ess_drop",
    "min_ess_frac",
)  # fmt: skip


# Solver fields left out of every hash: they check a result and never change a number of it.
UNHASHED_SOLVER_FIELDS = ("tilt_tripwire_resid", "tilt_tripwire_steps")
# The step-control fields, at the values under which the iteration is the plain Algorithm 1
# (with eta_max = 1, which LEGACY_SOLVER_FIELDS hashes). A field enters the hash only when it
# differs from its value here, as IMPORTANCE_FIELDS enter only off "hmc": a config set to
# these values keeps the hash it had before the fields existed, and one that leaves them
# unset gets the defaults and a new hash.
STEP_CONTROL_LEGACY: dict[str, Any] = {
    "inner_step_control": "health", "eta_max_phihat": 1.0, "phi_step_scale": "trace",
    "inner_start": "previous",
}  # fmt: skip
STEP_CONTROL_FIELDS = tuple(STEP_CONTROL_LEGACY)
# Health bounds, each hashed only when it differs from its default here, so a default config
# keeps its hash. That hash does not cover the solver's health checks themselves: a cached
# solve keyed by it may have been written by code without the check of the outer-gradient run
# (meanfield._outer_run), without these bounds, or with the absolute MC-error bound
# max_mc_err = 1 in their place, and a solve those checks would have changed keeps its hash:
# any outer run with escaped chains, divergences, resets, a step-size collapse, an ESS drop or
# an MC-error jump, and any solve with an MC error above 1 (fewer than about a hundred HMC
# chains), whose inner steps max_mc_err rejected. Solves they never trip are unchanged by them.
HEALTH_BOUND_DEFAULTS: dict[str, Any] = {"max_h2_prior_ratio": 100.0, "max_mc_err_growth": 10.0}
HEALTH_BOUND_FIELDS = tuple(HEALTH_BOUND_DEFAULTS)
# The settings of the exact linear iteration: with the problem fields, they are the whole hash
# of an exact linear solve, which reads no sampler field; no other hash holds them. The depth
# enters only under linear_accel "anderson", the only iteration that reads it.
EXACT_LINEAR_FIELDS = (
    "linear_tol", "linear_eta", "linear_eta_min", "linear_max_sweeps", "linear_accel",
    "linear_anderson_depth",
)  # fmt: skip


# The points a sampled solve takes when meanfield.n_points is unset (`MeanFieldConfig.points`).
SAMPLED_DEFAULT_POINTS = 100


class MeanFieldConfig(StrictModel):
    """The mean-field problem: which points, and the constants of the action (`beta`, the
    prior scale, `alpha`, the learning prefactor, the rate tilt; None means "follow the
    network": derived from the train section, see `fct.meanfield.network_constants`). How it is solved is `solver`.

    A flat section in the layout used before the split (solver fields next to the problem
    fields) still loads: the solver keys are moved into `solver`. A key given both flat and in
    `solver` is an error.
    """

    # Solve on the first n_points training points. None (the default): the exact linear solve
    # takes all of them, so the ridge alpha is the network's (it grows with the number of points
    # solved on); the sampled solve takes SAMPLED_DEFAULT_POINTS (`points`). The hash holds the
    # field as given for an exact linear solve (unset: all P, and P is hashed), and the points
    # the sampled solve takes for a sampled one (unset hashes as SAMPLED_DEFAULT_POINTS, not
    # clamped to P, so a config can be hashed before it is checked against P): changing the
    # default moves the hashes of the sampled solves that rely on it.
    n_points: PosInt | None = None
    beta: PosFloat | None = None  # None: train.beta for SGLD, 1 for Adam
    prior_scale: PosFloat | None = None
    alpha: PosFloat | None = None
    learning_prefactor: PosFloat | None = None
    rate_tilt: NonNegFloat | None = None
    # The single site of a linear network (net.phi "id"): "exact" is Gaussian in closed form,
    # solved without sampling; "sampled" (the sampler route, a future cross-check of the exact
    # one) is disabled and raises. Every other phi is deferred and raises whatever this is.
    # Hashed only at "sampled", so the hashes of configs that do not set it do not move.
    linear_single_site: Literal["exact", "sampled"] = "exact"
    solver: SolverConfig = SolverConfig()

    @model_validator(mode="before")
    @classmethod
    def _flat_solver_keys_into_the_group(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        solver_keys = SolverConfig.model_fields.keys() | RETIRED_SOLVER_FIELDS.keys()
        flat = {k: v for k, v in data.items() if k in solver_keys}
        if not flat:
            return data
        group = data.get("solver", {})
        if isinstance(group, SolverConfig):
            group = group.model_dump(exclude_unset=True)
        if not isinstance(group, dict):
            return data  # let field validation report the bad `solver` value
        twice = sorted(flat.keys() & group.keys())
        if twice:
            raise ValueError(
                f"{twice} given both in meanfield and in meanfield.solver; "
                "set solver fields only in meanfield.solver"
            )
        rest = {k: v for k, v in data.items() if k not in flat}
        return {**rest, "solver": {**group, **flat}}

    def points(self, P: int, phi: str) -> int:
        """How many of the P training points a network of activation `phi` is solved on:
        n_points if set; else all P for the exact linear solve (`is_exact_linear`) and
        SAMPLED_DEFAULT_POINTS for the sampled one, which an expensive sampler run per point
        keeps small. ValueError when the number exceeds P, naming n_points or, when it is
        unset, the default."""
        if self.n_points is not None:
            if self.n_points > P:
                raise ValueError(
                    f"meanfield.n_points={self.n_points} exceeds the dataset size P={P}"
                )
            return self.n_points
        if self.is_exact_linear(phi):
            return P
        if SAMPLED_DEFAULT_POINTS > P:
            raise ValueError(
                f"meanfield.n_points is unset, and the sampled solve's default "
                f"{SAMPLED_DEFAULT_POINTS} points exceed the dataset size P={P}; set n_points"
            )
        return SAMPLED_DEFAULT_POINTS

    def is_exact_linear(self, phi: str) -> bool:
        """Whether a network of activation `phi` (the net section's name) is solved by the
        exact linear iteration."""
        return phi == "id" and self.linear_single_site == "exact"

    def hash_payload(self, phi: str) -> dict[str, Any]:
        """The section as it enters a cache hash, for a network of activation `phi`.

        An exact linear solve (`is_exact_linear`): the problem fields and EXACT_LINEAR_FIELDS
        (linear_anderson_depth only under linear_accel "anderson"), nothing about the sampler,
        which it never reads.
        Otherwise: the problem fields and LEGACY_SOLVER_FIELDS in one flat dict (the pre-split
        layout), plus each of STEP_CONTROL_FIELDS that differs from STEP_CONTROL_LEGACY and each
        of HEALTH_BOUND_FIELDS that differs from HEALTH_BOUND_DEFAULTS, plus IMPORTANCE_FIELDS
        when the sampler is "importance", plus RETIRED_SOLVER_FIELDS at their last values.
        In the sampled case an unset n_points enters as SAMPLED_DEFAULT_POINTS, the number the
        solve takes (`points`), so it equals the same value set explicitly and moves with the
        default; it is not clamped to P, so hashing never raises.
        Either way `linear_single_site` enters only at "sampled"."""
        solver = self.solver.model_dump()
        payload = self.model_dump(exclude={"solver", "linear_single_site"})
        if self.linear_single_site != "exact":
            payload["linear_single_site"] = self.linear_single_site
        if self.is_exact_linear(phi):
            exact = {k: solver[k] for k in EXACT_LINEAR_FIELDS}
            if self.solver.linear_accel == "none":
                del exact["linear_anderson_depth"]
            return payload | exact
        if self.n_points is None:
            payload["n_points"] = SAMPLED_DEFAULT_POINTS
        payload.update({k: solver[k] for k in LEGACY_SOLVER_FIELDS} | RETIRED_SOLVER_FIELDS)
        payload.update(
            {k: solver[k] for k in STEP_CONTROL_FIELDS if solver[k] != STEP_CONTROL_LEGACY[k]}
        )
        payload.update(
            {k: solver[k] for k in HEALTH_BOUND_FIELDS if solver[k] != HEALTH_BOUND_DEFAULTS[k]}
        )
        if self.solver.sampler != "hmc":
            payload.update({k: solver[k] for k in IMPORTANCE_FIELDS})
        return payload


class AnalysisConfig(StrictModel):
    n_grid: PosInt = 25  # test grid is n_grid x n_grid
    n_components: PosInt = 10  # PCA components per layer
    plot_layer: NonNegInt = 0  # layer whose neuron maps are drawn
    n_cols: PosInt = 8  # columns in the neuron-map grid


# Fields left out of `section_hash` while they hold the value every hash written before they
# existed implies (their defaults), so those hashes do not move: dotted path -> that value.
HASH_OMITTED_AT_DEFAULT: dict[str, Any] = {
    "net.B": NetConfig().B,
    "net.init": NetConfig().init,
    "net.readout": NetConfig().readout,
    "net.bias": NetConfig().bias,
    "data.teacher": DataConfig().teacher,
    "data.orthonormal_scale": DataConfig().orthonormal_scale,
    "data.center": DataConfig().center,
    "data.toy_sector_dims": DataConfig().toy_sector_dims,
    "data.toy_sector_radii": DataConfig().toy_sector_radii,
    "data.toy_D_out": DataConfig().toy_D_out,
    "spatial.lambda_max": SpatialConfig().lambda_max,
    "spatial.parametrisation": SpatialConfig().parametrisation,
    "train.monitor_kind": TrainConfig().monitor_kind,
    "train.neg_lambda": TrainConfig().neg_lambda,
    "train.sample_start": TrainConfig().sample_start,
    "train.sample_int": TrainConfig().sample_int,
    "train.member_noise": TrainConfig().member_noise,
    "train.batch_size": TrainConfig().batch_size,
}
# Train fields left out of every hash: they guard a run and never change a number of it.
UNHASHED_TRAIN_FIELDS = ("max_sample_bytes",)


class Config(StrictModel):
    data: DataConfig = DataConfig()
    net: NetConfig = NetConfig()
    train: TrainConfig = TrainConfig()
    meanfield: MeanFieldConfig = MeanFieldConfig()
    analysis: AnalysisConfig = AnalysisConfig()
    # The spatial weight prior (fct.spatial); None trains with the plain weight L2 norm. It
    # changes the training loss, so `section_hash` folds it in with the train section.
    spatial: SpatialConfig | None = None
    device: Literal["auto", "cpu", "cuda"] = "auto"
    dtype: Literal["float32", "float64"] = "float64"

    @model_validator(mode="after")
    def _lambda_max_is_the_only_scale(self) -> Self:
        # lambda_max sets the prior's overall scale, so weight_lambda must not add another.
        if (
            self.spatial is not None
            and self.spatial.lambda_max is not None
            and self.train.weight_lambda != 1.0
        ):
            raise ValueError(
                f"train.weight_lambda is {self.train.weight_lambda!r} but spatial.lambda_max "
                "is set; weight_lambda must be exactly 1"
            )
        return self

    @model_validator(mode="after")
    def _whitened_starts_from_its_prior(self) -> Self:
        # The whitened parametrisation exists to sample the exact prior; a start away from it
        # would leave the directions the data does not touch to relax on the slowest scale.
        if self.is_whitened and self.net.init != "prior":
            raise ValueError(
                f'spatial.parametrisation is "whitened" but net.init is "{self.net.init}"; '
                'set net.init="prior" so that xi starts from its prior'
            )
        return self

    @model_validator(mode="after")
    def _a_prior_draw_needs_a_proper_prior(self) -> Self:
        # The prior N(0, K / weight_lambda) does not exist at weight_lambda = 0.
        if self.net.init == "prior" and self.train.weight_lambda <= 0:
            raise ValueError(
                f"train.weight_lambda is {self.train.weight_lambda!r} but net.init is "
                '"prior", whose draw N(0, K / weight_lambda) needs weight_lambda > 0'
            )
        return self

    @model_validator(mode="after")
    def _the_spatial_prior_has_no_biases(self) -> Self:
        if self.spatial is not None:
            refuse_bias(self.net, "the spatial prior (its kernels act on weights only)")
        return self

    @model_validator(mode="after")
    def _bias_var_needs_biases(self) -> Self:
        # Without biases bias_var shapes nothing and is not hashed; a value off its default
        # would be silently ignored.
        if not self.net.bias and self.train.bias_var != TrainConfig().bias_var:
            raise ValueError(
                f"train.bias_var is {self.train.bias_var!r} but net.bias is false, so there is "
                "no bias for it to set the prior of; set net.bias = true, or leave bias_var "
                "at its default"
            )
        return self

    @model_validator(mode="after")
    def _online_needs_a_per_step_sampler(self) -> Self:
        if not self.train.online:
            return self
        if self.data.task not in ONLINE_TASKS:
            raise ValueError(
                f"train.batch_size is {self.train.batch_size} (online learning) but task "
                f"{self.data.task!r} has no per-step sampler; online learning supports "
                f"{sorted(ONLINE_TASKS)}, or set train.batch_size = null"
            )
        # center subtracts the mean of the one sample drawn, which a stream of fresh samples
        # does not have: the online law would be the uncentred law shifted by a sample's mean.
        if self.data.center:
            raise ValueError(
                "train.batch_size is set (online learning) but data.center is true, which "
                "subtracts the mean of one fixed sample; set data.center = false"
            )
        return self

    @property
    def is_whitened(self) -> bool:
        """Whether this config trains the whitened parametrisation of the spatial prior."""
        return self.spatial is not None and self.spatial.parametrisation == "whitened"

    def section_hash(self, *sections: str, sgld_step_version: int = SGLD_STEP_VERSION) -> str:
        """Hash of the named sections, so an artefact can tell which config it came from.

        The top-level `dtype` is always folded in: it changes every artefact's numbers but
        belongs to no section. So is `MODEL_VERSION` when "net" is among the sections,
        `MEANFIELD_ACTION_VERSION` when "meanfield" is (and `SPATIAL_MEANFIELD_VERSION` with it
        when `spatial` is set and the solve is exact linear), and the
        loss version when "train" is (`hashed_loss_version`: `RATE_FREE_LOSS_VERSION` without a
        rate penalty), and for SGLD `sgld_step_version` (`SGLD_STEP_VERSION`; pass 1 for the hash
        a run of the old rule was stamped with, which lacks the key). A config with biases
        (`net.bias`) also folds in `BIAS_VERSION` when "net" or "train" is among the sections, and
        hashes `train.bias_var` at any value; without biases neither enters. `train.optimizer` /
        `train.beta` are left out of the hash for the adam
        optimiser, `train.monitor_bins` / `train.monitor_shuffles` for the spectrum monitor (they
        configure the MIR monitor only), `UNHASHED_TRAIN_FIELDS` always, and every field of
        `HASH_OMITTED_AT_DEFAULT` while it holds
        its default (`fct.schema.exclude_at_default`), so a config that does not set such a
        field hashes as it did before the field existed. The `spatial` section enters with
        "train" only when it is set. The meanfield section enters as
        `MeanFieldConfig.hash_payload(net.phi)`, not as its dump, whether or not "net" is among
        the sections: the activation decides which solver the section configures.
        Canonical JSON (sorted keys) makes the hash independent of field and argument order.
        """
        if not sections:
            raise ValueError("section_hash needs at least one section name")
        if sgld_step_version not in SGLD_STEP_VERSIONS:
            raise ValueError(
                f"unknown sgld_step_version {sgld_step_version!r}; valid: {SGLD_STEP_VERSIONS}"
            )
        unknown = set(sections) - set(type(self).model_fields)
        if unknown:
            raise ValueError(f"unknown config sections {sorted(unknown)}")
        omitted = exclude_at_default(self, HASH_OMITTED_AT_DEFAULT)
        omitted.setdefault("train", {}).update(dict.fromkeys(UNHASHED_TRAIN_FIELDS, True))
        hashed = self.model_dump(include={*sections, "dtype"}, exclude=omitted)
        if "meanfield" in sections:
            hashed["meanfield"] = self.meanfield.hash_payload(self.net.phi)
            hashed["meanfield_action_version"] = MEANFIELD_ACTION_VERSION
            # Only the exact linear solve reads the spatial kernels; the sampled one refuses
            # a spatial config, so its hash does not depend on how the spatial solve is done
            if self.spatial is not None and self.meanfield.is_exact_linear(self.net.phi):
                hashed["spatial_meanfield_version"] = SPATIAL_MEANFIELD_VERSION
        if "net" in sections:  # the forward pass belongs to the net section
            hashed["model_version"] = MODEL_VERSION
        if self.net.bias and ("net" in sections or "train" in sections):
            hashed["bias_version"] = BIAS_VERSION  # c / sqrt(N) and the bias prior
        if "train" in sections:  # the loss definition lives in the train section
            hashed["loss_version"] = hashed_loss_version(self.train)
            if self.train.optimizer == "adam":  # SGLD-only fields must not move adam hashes
                del hashed["train"]["optimizer"], hashed["train"]["beta"]
            elif sgld_step_version > 1:  # the meaning of lr: step lr (1) or N * lr (2)
                hashed["sgld_step_version"] = sgld_step_version
            if self.train.monitor_kind == "spectrum":  # MIR-only fields: no effect on spectra
                del hashed["train"]["monitor_bins"], hashed["train"]["monitor_shuffles"]
            if not self.net.bias:  # no bias, no bias prior: bias_var is at its default
                del hashed["train"]["bias_var"]
            if self.spatial is not None:  # the weight prior is part of the training loss
                hashed["spatial"] = self.spatial.model_dump(exclude=omitted.get("spatial"))
        canonical = json.dumps(hashed, sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def default_config() -> Config:
    return Config()


def load_config(path: str | Path) -> Config:
    """Read a config file; raises pydantic.ValidationError on unknown keys or bad types."""
    return Config.model_validate_json(Path(path).read_text())


def save_config(cfg: Config, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write then rename: an interrupted save never leaves a truncated config.json.
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(cfg.model_dump(), indent=2, sort_keys=True) + "\n")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def resolve_device(cfg: Config) -> torch.device:
    cuda = torch.cuda.is_available()
    if cfg.device == "cuda" and not cuda:
        raise RuntimeError('config requests device="cuda" but CUDA is not available on this host')
    if cfg.device == "auto":
        return torch.device("cuda" if cuda else "cpu")
    return torch.device(cfg.device)


def resolve_dtype(name: str) -> torch.dtype:
    dtypes = {"float32": torch.float32, "float64": torch.float64}
    if name not in dtypes:
        raise ValueError(f"unknown dtype {name!r}; valid: {sorted(dtypes)}")
    return dtypes[name]
