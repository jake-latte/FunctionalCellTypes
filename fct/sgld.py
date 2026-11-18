"""Stochastic gradient Langevin dynamics as a `torch.optim.Optimizer`.

One full-batch Euler-Maruyama step of d(theta) = -grad L dt + sqrt(2 / beta) dW with `dt = lr`:

    theta <- theta - lr * grad L + sqrt(2 * lr / beta) * N(0, I)

whose stationary distribution is p(theta) ~ exp(-beta L) as lr -> 0. Here `lr` is the step
itself: `fct.train` passes N * train.lr (`fct.config.sgld_step`), so the config's lr is
intensive while this optimiser, its saved state and `last_msd` all see the step. By default the noise is
drawn from the global torch generator (CPU or the parameter's CUDA generator), so the RNG state
that `fct.train` checkpoints already makes a resumed run reproduce an uninterrupted one.
"""

import math
from collections.abc import Callable, Iterable

import torch
from torch import Tensor


class SGLD(torch.optim.Optimizer):
    """SGLD with step size `lr` and inverse temperature `beta` (noise variance 2 * lr / beta).

    The optimiser keeps no per-parameter state, so `state_dict()` holds only `lr` and `beta`.
    After each step `last_msd` is the squared displacement of that step averaged over all
    parameters (a 0-d tensor, so reading it costs no host-device sync until it is converted).
    With a small `lr` and a loss that is flat on the noise scale it approaches 2 * lr / beta,
    which makes `last_msd / (2 * lr)` an effective temperature to compare with 1 / beta.

    `member_axis=True` is for the parameters of an ensemble (`fct.model.EnsembleMLP`), whose
    leading axis indexes the members: the update is the same elementwise one with iid noise
    per element, so members do not interact, and `last_msd` is (B,), each member's own average.
    `noise(p)` returns the standard normal draw for parameter `p`; the default
    `torch.randn_like` draws from the global generator, and tests inject fixed streams.
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float,
        beta: float,
        member_axis: bool = False,
        noise: Callable[[Tensor], Tensor] = torch.randn_like,
    ) -> None:
        if not lr > 0:
            raise ValueError(f"lr must be positive, got {lr}")
        if not beta > 0:
            raise ValueError(f"beta must be positive, got {beta}")
        super().__init__(params, {"lr": lr, "beta": beta})
        self.member_axis = member_axis
        self.noise = noise
        self.last_msd: Tensor | None = None

    @torch.no_grad()
    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        sq_disp, n_params = None, 0
        for group in self.param_groups:
            noise_scale = math.sqrt(2 * group["lr"] / group["beta"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                delta = noise_scale * self.noise(p) - group["lr"] * p.grad
                p.add_(delta)
                if self.member_axis:  # per member: sum over all but the leading axis
                    total = delta.square().flatten(1).sum(1)
                    n_params += p[0].numel()
                else:
                    total = delta.square().sum()
                    n_params += p.numel()
                sq_disp = total if sq_disp is None else sq_disp + total
        if sq_disp is None:
            raise ValueError("SGLD.step found no parameter with a gradient")
        self.last_msd = sq_disp / n_params
        return loss


class MemberNoise:
    """SGLD noise with one generator per member: member j's slice of every parameter is drawn
    from `generators[j]`, so a member's noise does not depend on which, or how many, other
    members train beside it. With `member_axis` False (a single network) there must be exactly
    one generator, and the whole parameter is its draw. Each generator lives on the device the
    parameters are on (`torch.Generator(device=...)`); `state` / `load_state` save and restore
    them, as the checkpoint saves the global RNG."""

    def __init__(self, generators: list[torch.Generator], member_axis: bool) -> None:
        if not generators:
            raise ValueError("MemberNoise needs at least one generator")
        if not member_axis and len(generators) != 1:
            raise ValueError(f"a single network takes one noise generator, got {len(generators)}")
        self.generators = generators
        self.member_axis = member_axis

    def __call__(self, p: Tensor) -> Tensor:
        if not self.member_axis:
            return torch.randn(
                p.shape, generator=self.generators[0], device=p.device, dtype=p.dtype
            )
        if p.shape[0] != len(self.generators):
            raise ValueError(
                f"a parameter has {p.shape[0]} members but there are {len(self.generators)} "
                "noise generators"
            )
        shape = p.shape[1:]
        return torch.stack(
            [
                torch.randn(shape, generator=g, device=p.device, dtype=p.dtype)
                for g in self.generators
            ]
        )

    def state(self) -> list[Tensor]:
        return [g.get_state() for g in self.generators]

    def load_state(self, states: list[Tensor]) -> None:
        if len(states) != len(self.generators):
            raise ValueError(
                f"{len(states)} saved noise generator states for {len(self.generators)} members"
            )
        for g, s in zip(self.generators, states, strict=True):
            g.set_state(s.cpu())  # set_state takes a CPU ByteTensor, whatever the device
