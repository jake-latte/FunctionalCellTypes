"""The mean-field-scaled MLP, ensembles of it, and their seeded constructor.

Whitened weights. With `whitening` factors (`fct.spatial.whitening_factors`) a net's parameters
are xi, not the weights: the forward pass uses W = S_rows xi S_cols (`effective_weights`), and
the trained prior on xi is the plain |xi|^2. The factors live in a `Whitening` submodule as
non-persistent buffers, so the state dict holds exactly the parameters ("U", "J.<k>", "V") in
both parametrisations and a loader rebuilds the factors from the config. Readers that analyse
trained weights read `effective_weights(net)`; `net.U` is xi under whitening.

Biases (`NetConfig.bias`). A net built with them also holds a hidden bias "b" (L, N), row l
added to layer l's pre-activation, and an output bias "c" (D_out,) added to the readout:

    h^1 = U x / sqrt(D_in) + b_1,   h^{l+1} = g J_l phi(h^l) / sqrt(N) + b_{l+1},
    Z = c_r V^T phi(h^L) / N + c / sqrt(N),

with c_r the readout gain and N the width of the last hidden layer. b sits inside the
pre-activation, so every reader of phi(h) (the rate penalty, the monitors, the analyses) sees the
shifted rates. c is divided by sqrt(N) so that the fit's curvature in it, under the loss
0.5 N mse, is 1 / D_out: unscaled it would be N / D_out, N times stiffer than any weight, and
cap the SGLD step. It is not multiplied by c_r: the gain normalises a sum over N neurons, and c
is one number per output with no sum to normalise. The parameters are then "U", "V", "b", "c",
"J.<k>" in that order (the module's own before the J list's, in the state dict as in the
optimiser), and the biases are not weights: `weight_l2` and `effective_weights` leave them out.
Their prior is a separate term, `bias_l2` (`fct.train.compute_loss`). A whitened net has no
biases (the factors act on weights). They start at 0 and draw no random numbers, so a seed gives
the same weights with or without them.
"""

import hashlib
import math
from collections.abc import Iterable, Mapping, Sequence

import torch

from fct.activations import Activation, get_phi
from fct.config import NetConfig, Readout

# The parameter names of the biases (module docstring); every other parameter is a weight.
BIAS_NAMES = ("b", "c")

# (S_rows, S_cols) of every parameter, by parameter name, each in the parameter's stored
# orientation: W = S_rows xi S_cols.
Factors = Mapping[str, tuple[torch.Tensor, torch.Tensor]]


class Whitening(torch.nn.Module):
    """The square-root factors of a whitened net, (S_rows, S_cols) per parameter name, as
    non-persistent buffers: they follow the net to a device and dtype (`like` gives both) but
    are not in its state dict. `whiten(name, xi)` is the effective weight S_rows xi S_cols,
    batched over any leading axes of xi (an ensemble's member axis)."""

    def __init__(self, factors: Factors, like: torch.Tensor):
        super().__init__()
        self.names = tuple(factors)
        for name, (rows, cols) in factors.items():
            for side, S in (("rows", rows), ("cols", cols)):
                if S.ndim != 2 or S.shape[0] != S.shape[1]:
                    raise ValueError(
                        f"the {side} whitening factor of {name!r} must be square, got "
                        f"shape {tuple(S.shape)}"
                    )
                copy = S.detach().clone().to(like.device, like.dtype)
                self.register_buffer(_buffer_name(name, side), copy, persistent=False)

    def factors(self, name: str) -> tuple[torch.Tensor, torch.Tensor]:
        if name not in self.names:
            raise ValueError(f"no whitening factors for {name!r}; have {list(self.names)}")
        return getattr(self, _buffer_name(name, "rows")), getattr(self, _buffer_name(name, "cols"))

    def whiten(self, name: str, xi: torch.Tensor) -> torch.Tensor:
        """S_rows xi S_cols for xi (..., r, c)."""
        rows, cols = self.factors(name)
        return rows @ xi @ cols

    def as_dict(self) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        return {name: self.factors(name) for name in self.names}

    def equals(self, other: "Whitening") -> bool:
        if self.names != other.names:
            return False
        return all(
            torch.equal(a, b)
            for name in self.names
            for a, b in zip(self.factors(name), other.factors(name), strict=True)
        )


def _buffer_name(name: str, side: str) -> str:
    return f"{side}_{name.replace('.', '_')}"  # buffer names may not contain dots


def _check_factors_fit(factors: Factors, params: Iterable[tuple[str, torch.Tensor]]) -> None:
    """Every parameter has factors of its own (last two) dimensions and no factor is spare."""
    params = dict(params)
    if set(factors) != set(params):
        raise ValueError(
            f"whitening factors cover {sorted(factors)} but the net has parameters {sorted(params)}"
        )
    for name, p in params.items():
        rows, cols = factors[name]
        if rows.shape != (p.shape[-2],) * 2 or cols.shape != (p.shape[-1],) * 2:
            raise ValueError(
                f"whitening factors of {name!r} have shapes {tuple(rows.shape)}, "
                f"{tuple(cols.shape)} but the parameter is {tuple(p.shape)}"
            )


def _same_whitening(a: Whitening | None, b: Whitening | None) -> bool:
    if a is None or b is None:
        return a is b
    return a.equals(b)


def readout_gain(readout: Readout, D_out: int) -> float:
    """The factor c_r of the readout Z = c_r V^T phi(h^L) / N: 1 for "N", sqrt(D_out) for
    "sqrt_D_over_N". ValueError for any other name."""
    if readout == "N":
        return 1.0
    if readout == "sqrt_D_over_N":
        return math.sqrt(D_out)
    raise ValueError(f"unknown readout {readout!r}; valid: 'N', 'sqrt_D_over_N'")


class MLP(torch.nn.Module):
    """L-layer network storing pre-activations H, with a linear readout of the last layer's
    post-activations, Z = c_r V^T phi(h^L) / N, whose gain c_r is `readout_gain` (1 by default).

    Parameters are U (N, D_in), J_1..J_{L-1} (N, N) and V (N, D_out), drawn N(0, init_std^2);
    the 1/sqrt(D_in), g/sqrt(N) and 1/N factors live in `forward`. With `whitening` the
    parameters are xi and the forward pass uses `effective_weights` (module docstring). With
    `bias` it also holds the biases b (L, N) and c (D_out,), which start at 0 (module docstring).
    """

    B = 1  # a single network: the ensemble size `fct.train` checks against `net.B`
    member_axes = 0  # leading axes of parameters and outputs that index members (none)

    def __init__(
        self,
        D_in: int,
        D_out: int,
        N: int,
        L: int,
        g: float,
        phi: Activation,
        device: torch.device,
        dtype: torch.dtype,
        generator: torch.Generator | None = None,
        whitening: Factors | None = None,
        init_std: float = 1.0,
        gain: float = 1.0,  # every config path (`make_net`) passes the gain from net.readout
        bias: bool = False,
    ):
        """generator: source of the initial weights (must live on `device`); None -> global RNG.
        The biases start at 0 and draw nothing, so a seed gives the same weights with or
        without them and, at the start, the same function."""
        super().__init__()
        for name, size in {"D_in": D_in, "D_out": D_out, "N": N, "L": L}.items():
            if size < 1:
                raise ValueError(f"{name} must be >= 1, got {size}")
        if not 0 < init_std < math.inf:
            raise ValueError(f"init_std must be positive and finite, got {init_std}")

        def init(*shape: int) -> torch.Tensor:
            # 1.0 * w is w bit for bit, so the standard draw is reproduced exactly.
            return init_std * torch.randn(shape, device=device, dtype=dtype, generator=generator)

        # Drawn in this order (U, V, then J) so a seed always gives the same weights.
        U, V = init(N, D_in), init(N, D_out)
        J = [init(N, N) for _ in range(1, L)]
        b = c = None
        if bias:
            zeros = {"device": device, "dtype": dtype}
            b, c = torch.zeros(L, N, **zeros), torch.zeros(D_out, **zeros)
        self._set(U, J, V, g, phi, whitening, gain, b, c)

    def _set(
        self,
        U: torch.Tensor,
        J: list[torch.Tensor],
        V: torch.Tensor,
        g: float,
        phi: Activation,
        whitening: Factors | None,
        gain: float,
        b: torch.Tensor | None = None,
        c: torch.Tensor | None = None,
    ) -> None:
        """Hold U (N, D_in), each J (N, N) and V (N, D_out) as parameters, with g, phi and the
        readout gain, the biases b (L, N) and c (D_out,) if given (both or neither), and the
        whitening factors (checked against the parameters) if any."""
        _check_biases(b, c, U, L=len(J) + 1, D_out=V.shape[1])
        if whitening is not None and b is not None:
            raise ValueError("a whitened net has no biases: its factors act on weights only")
        if not 0 < gain < math.inf:
            raise ValueError(f"the readout gain must be positive and finite, got {gain}")
        self.readout_gain = float(gain)
        (self.N, self.D_in), self.D_out = U.shape, V.shape[1]
        self.L, self.g, self.phi = len(J) + 1, g, phi
        self.U = torch.nn.Parameter(U)
        self.V = torch.nn.Parameter(V)
        self.J = torch.nn.ParameterList([torch.nn.Parameter(w) for w in J])
        self.b = None if b is None else torch.nn.Parameter(b)
        self.c = None if c is None else torch.nn.Parameter(c)
        self.whitening: Whitening | None = None
        if whitening is not None:
            _check_factors_fit(whitening, self.named_parameters())
            self.whitening = Whitening(whitening, like=self.U)

    @property
    def has_bias(self) -> bool:
        return self.b is not None

    @classmethod
    def from_weights(
        cls,
        U: torch.Tensor,
        J: list[torch.Tensor],
        V: torch.Tensor,
        g: float,
        phi: Activation,
        whitening: Factors | None = None,
        gain: float = 1.0,  # every config path (`make_net`) passes the gain from net.readout
        b: torch.Tensor | None = None,
        c: torch.Tensor | None = None,
    ) -> "MLP":
        """An MLP holding the given parameters as they are (no copy, no random draw): U (N, D_in),
        each J (N, N), V (N, D_out), which are xi when `whitening` is given, and the biases
        b (L, N) and c (D_out,), both or neither. ValueError for shapes that do not fit
        together."""
        N = U.shape[0]
        if U.ndim != 2 or V.ndim != 2 or V.shape[0] != N or any(w.shape != (N, N) for w in J):
            shapes = [tuple(w.shape) for w in (U, *J, V)]
            raise ValueError(f"weights of shapes {shapes} do not make an MLP")
        net = cls.__new__(cls)
        torch.nn.Module.__init__(net)
        net._set(U, list(J), V, g, phi, whitening, gain, b, c)
        return net

    # Derived from the parameters so they stay correct after net.to(...).
    @property
    def device(self) -> torch.device:
        return self.U.device

    @property
    def dtype(self) -> torch.dtype:
        return self.U.dtype

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (P, D_in) -> (H (P, L, N) pre-activations, Z (P, D_out) outputs)."""
        if x.ndim != 2 or x.shape[1] != self.D_in:
            raise ValueError(f"x must have shape (P, D_in={self.D_in}), got {tuple(x.shape)}")
        W = effective_weights(self)

        b = [None] * self.L if self.b is None else list(self.b)  # each (N,)
        H = [_plus((1 / math.sqrt(self.D_in)) * torch.einsum("id, pd -> pi", W["U"], x), b[0])]
        for layer in range(self.L - 1):
            z_prev = self.phi(H[-1])
            J = W[f"J.{layer}"]
            h_next = (self.g / math.sqrt(self.N)) * torch.einsum("ij, pj -> pi", J, z_prev)
            H.append(_plus(h_next, b[layer + 1]))

        Z = (self.readout_gain / self.N) * torch.einsum(
            "id, pi -> pd", W["V"], self.phi(H[-1])
        )  # P, D_out
        return torch.stack(H, dim=1), _plus(Z, _output_bias(self.c, self.N))

    def weight_l2(self) -> torch.Tensor:
        """Sum of squares of every weight (of xi under whitening); the biases are not in it."""
        return torch.stack([p.square().sum() for _, p in weight_items(self)]).sum()

    def bias_l2(self) -> torch.Tensor:
        """Sum of squares of the biases b and c; ValueError for a net without them."""
        return torch.stack([p.square().sum() for _, p in bias_items(self)]).sum()


class EnsembleMLP(torch.nn.Module):
    """B independent `MLP`s batched over a leading member axis: U (B, N, D_in), J_k (B, N, N),
    V (B, N, D_out), with member b's weights at index b. The members share nothing but their
    sizes, g, phi and whitening factors; `forward` runs every member on the same inputs.

    Built from its members (`EnsembleMLP([mlp_0, ..., mlp_{B-1}])`, which copies their weights)
    and read back one at a time with `member(b)`, so every function written for a single `MLP`
    applies to a member unchanged. Parameter names match `MLP`'s ("U", "J.<k>", "V").
    """

    member_axes = 1  # the leading axis of parameters and outputs indexes the members

    def __init__(self, members: Sequence[MLP], allow_single: bool = False):
        super().__init__()
        if len(members) < (1 if allow_single else 2):
            least = 1 if allow_single else 2
            raise ValueError(f"an ensemble needs at least {least} members, got {len(members)}")
        first = members[0]
        for b, m in enumerate(members[1:], start=1):
            for name in ("D_in", "D_out", "N", "L", "g", "phi", "readout_gain", "has_bias"):
                if getattr(m, name) != getattr(first, name):
                    raise ValueError(
                        f"member {b} has {name}={getattr(m, name)!r}, member 0 "
                        f"{getattr(first, name)!r}; ensemble members must share their sizes"
                    )
            if not _same_whitening(m.whitening, first.whitening):
                raise ValueError(
                    f"member {b} and member 0 differ in their whitening factors (or one has "
                    "none); ensemble members must share them"
                )
        self.D_in, self.D_out = first.D_in, first.D_out
        self.N, self.g = first.N, first.g
        self.L = first.L
        self.phi = first.phi
        self.readout_gain = first.readout_gain

        def stack(get) -> torch.nn.Parameter:
            return torch.nn.Parameter(torch.stack([get(m).detach() for m in members]))

        self.U = stack(lambda m: m.U)
        self.V = stack(lambda m: m.V)
        self.J = torch.nn.ParameterList([stack(lambda m, k=k: m.J[k]) for k in range(first.L - 1)])
        # (B, L, N) and (B, D_out): member j's biases at index j, like its weights.
        self.b = stack(lambda m: m.b) if first.has_bias else None
        self.c = stack(lambda m: m.c) if first.has_bias else None
        self.whitening: Whitening | None = None
        if first.whitening is not None:
            self.whitening = Whitening(first.whitening.as_dict(), like=self.U)

    @property
    def B(self) -> int:
        return self.U.shape[0]

    @property
    def has_bias(self) -> bool:
        return self.b is not None

    @property
    def device(self) -> torch.device:
        return self.U.device

    @property
    def dtype(self) -> torch.dtype:
        return self.U.dtype

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (P, D_in), shared by the members, or (B, P, D_in), member b's own inputs at index b
        (online learning gives each member its own batch) -> (H (B, P, L, N) pre-activations,
        Z (B, P, D_out) outputs); member b's slices are `self.member(b)(x)` (of x[b])."""
        shared = x.ndim == 2 and x.shape[1] == self.D_in
        own = x.ndim == 3 and x.shape[0] == self.B and x.shape[2] == self.D_in
        if not (shared or own):
            raise ValueError(
                f"x must have shape (P, D_in={self.D_in}) or (B={self.B}, P, D_in={self.D_in}), "
                f"got {tuple(x.shape)}"
            )
        W = effective_weights(self)

        # Every product is a batched matmul with a contiguous (B, P, .) result, and each scale
        # factor multiplies the smaller of weight and result: elementwise passes over large
        # tensors are what an ensemble pays for most on a CPU (they leave the cache).
        # Each member's bias broadcast over its P rows: (B, 1, N) per layer, (B, 1, D_out).
        b = [None] * self.L if self.b is None else list(self.b.unsqueeze(2).unbind(1))
        c = None if self.c is None else _output_bias(self.c, self.N).unsqueeze(1)
        H = [_plus(_scaled_matmul(x, W["U"].transpose(1, 2), 1 / math.sqrt(self.D_in)), b[0])]
        for layer in range(self.L - 1):
            J = W[f"J.{layer}"].transpose(1, 2)
            h_next = _scaled_matmul(self.phi(H[-1]), J, self.g / math.sqrt(self.N))
            H.append(_plus(h_next, b[layer + 1]))

        Z = _scaled_matmul(self.phi(H[-1]), W["V"], self.readout_gain / self.N)
        return torch.stack(H, dim=2) if self.L > 1 else H[0].unsqueeze(2), _plus(Z, c)

    def weight_l2(self) -> torch.Tensor:
        """(B,): each member's sum of squares of its weights (`MLP.weight_l2` per member)."""
        return torch.stack([p.square().flatten(1).sum(1) for _, p in weight_items(self)]).sum(0)

    def bias_l2(self) -> torch.Tensor:
        """(B,): each member's sum of squares of its biases (`MLP.bias_l2` per member)."""
        return torch.stack([p.square().flatten(1).sum(1) for _, p in bias_items(self)]).sum(0)

    def member(self, b: int) -> MLP:
        """A plain `MLP` holding a copy of member b's parameters and of the whitening factors
        (same device and dtype); changing it leaves the ensemble untouched."""
        if not 0 <= b < self.B:
            raise IndexError(f"member {b} out of range for an ensemble of B={self.B}")
        factors = None if self.whitening is None else self.whitening.as_dict()
        with torch.no_grad():
            J = [w[b].clone() for w in self.J]
            hidden_bias = None if self.b is None else self.b[b].clone()
            output_bias = None if self.c is None else self.c[b].clone()
            return MLP.from_weights(
                self.U[b].clone(),
                J,
                self.V[b].clone(),
                self.g,
                self.phi,
                whitening=factors,
                gain=self.readout_gain,
                b=hidden_bias,
                c=output_bias,
            )


Net = MLP | EnsembleMLP


def weight_items(net: Net) -> list[tuple[str, torch.Tensor]]:
    """(name, parameter) of every weight ("U", "V", "J.<k>"), in parameter order: every
    parameter but the biases (`BIAS_NAMES`)."""
    return [(name, p) for name, p in net.named_parameters() if name not in BIAS_NAMES]


def effective_weights(net: Net) -> dict[str, torch.Tensor]:
    """The weights the forward pass uses, by parameter name ("U", "J.<k>", "V"), never the
    biases: the parameters themselves for a plain net (the same tensors, nothing copied or
    rounded) and S_rows xi S_cols for a whitened one, whose parameters are xi. Differentiable
    with respect to the parameters. Readers that analyse trained weights read these, never
    `net.U`."""
    if net.whitening is None:
        return dict(weight_items(net))
    return {name: net.whitening.whiten(name, xi) for name, xi in weight_items(net)}


def bias_items(net: Net) -> list[tuple[str, torch.Tensor]]:
    """(name, parameter) of the biases (`BIAS_NAMES`), in parameter order; ValueError for a net
    without them, whose bias prior would otherwise be a silent 0."""
    if not net.has_bias:
        raise ValueError("the net has no biases (net.bias is false)")
    return [(name, p) for name, p in net.named_parameters() if name in BIAS_NAMES]


def _output_bias(c: torch.Tensor | None, N: int) -> torch.Tensor | None:
    """The output bias as it enters Z, c / sqrt(N) (module docstring), or None."""
    return None if c is None else c / math.sqrt(N)


def _plus(t: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    """t + bias, or t itself (the same tensor, so a bias-free pass is unchanged bit for bit)."""
    return t if bias is None else t + bias


def _check_biases(
    b: torch.Tensor | None, c: torch.Tensor | None, U: torch.Tensor, L: int, D_out: int
) -> None:
    """ValueError unless b and c are both None or both given with shapes (L, N) and (D_out,)
    and U's dtype and device (N = U.shape[0]): the forward pass adds them to U's products, so a
    mismatch would fail there or silently promote the output's dtype."""
    if (b is None) != (c is None):
        raise ValueError("give both biases b and c, or neither")
    if b is None:
        return
    N = U.shape[0]
    if b.shape != (L, N) or c.shape != (D_out,):
        raise ValueError(
            f"the biases must have shape b {(L, N)} and c {(D_out,)}, got "
            f"{tuple(b.shape)} and {tuple(c.shape)}"
        )
    for name, bias in (("b", b), ("c", c)):
        if bias.dtype != U.dtype or bias.device != U.device:
            raise ValueError(
                f"the bias {name} must have U's dtype {U.dtype} and device {U.device}, got "
                f"{bias.dtype} on {bias.device}"
            )


def _scaled_matmul(a: torch.Tensor, w: torch.Tensor, c: float) -> torch.Tensor:
    """c * (a @ w) for activations a (P, n) or (B, P, n) and weights w (B, n, m), with c
    applied to whichever of w and the (B, P, m) result is smaller."""
    if w.numel() < w.shape[0] * a.shape[-2] * w.shape[-1]:
        return a @ (c * w)
    return c * (a @ w)


def member_seed(seed: int, b: int) -> int:
    """Seed of member b's initial-weight generator: `seed` itself for member 0, so a member 0
    is the single network of the same seed, and for b > 0 the first 8 bytes (little-endian)
    of sha256("fct.model.member:<seed>:<b>"), a stream unrelated to any small seed. It does
    not depend on B, so member b is the same network in every ensemble of more than b."""
    if b < 0:
        raise ValueError(f"member index must be >= 0, got {b}")
    if b == 0:
        return seed
    digest = hashlib.sha256(f"fct.model.member:{seed}:{b}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def _make_member(
    cfg: NetConfig,
    b: int,
    D_in: int,
    D_out: int,
    dtype: torch.dtype,
    whitening: Factors | None,
    init_std: float,
) -> MLP:
    """Member b of the net `cfg` describes, built on the CPU."""
    generator = torch.Generator().manual_seed(member_seed(cfg.seed, b))
    phi = get_phi(cfg.phi)
    cpu = torch.device("cpu")
    gain = readout_gain(cfg.readout, D_out)
    return MLP(
        D_in,
        D_out,
        cfg.N,
        cfg.L,
        cfg.g,
        phi,
        cpu,
        dtype,
        generator,
        whitening,
        init_std,
        gain,
        bias=cfg.bias,
    )


def make_net(
    cfg: NetConfig,
    D_in: int,
    D_out: int,
    device: torch.device,
    dtype: torch.dtype,
    whitening: Factors | None = None,
    init_std: float = 1.0,
    members: range | None = None,
    batched: bool = False,
) -> Net:
    """Build the net `cfg` describes: an `MLP` for cfg.B = 1, else an `EnsembleMLP` of cfg.B
    members, member b drawn from a generator seeded with `member_seed(cfg.seed, b)`. Initial
    parameters are N(0, init_std^2), depending only on cfg.seed (and b), independent of device;
    with `whitening` they are xi (`fct.train.make_net_from_config` draws them from the prior).

    `members` (default `range(cfg.B)`) builds only those members of the ensemble, in order: an
    `MLP` if it holds one, else an `EnsembleMLP` whose member j is member `members[j]` of the
    full ensemble, bit for bit. This is how the members an extended ensemble lacks are built.
    With `batched` a single member is also an `EnsembleMLP` (of one member), so that it runs
    the batched forward pass its row of a larger ensemble runs, bit for bit; an `MLP`'s forward
    pass differs from it by round-off.

    Weights are drawn on the CPU from local generators and then moved to `device`, so no
    global RNG (CPU or CUDA) is read or reseeded and CPU and CUDA builds agree. The
    activation is resolved by name, so a checkpoint needs only config.json plus a
    state_dict (nothing unpicklable is stored).
    """
    members = range(cfg.B) if members is None else members
    if len(members) == 0 or members.step != 1 or members.start < 0 or members.stop > cfg.B:
        raise ValueError(
            f"members must be a non-empty range of consecutive members of the B={cfg.B} "
            f"ensemble, got {members}"
        )
    nets = [_make_member(cfg, b, D_in, D_out, dtype, whitening, init_std) for b in members]
    net = nets[0] if len(nets) == 1 and not batched else EnsembleMLP(nets, allow_single=batched)
    return net.to(device)
