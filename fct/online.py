"""Online learning (`train.batch_size`): every member's stream of fresh training batches.

Member b of a run draws its batches from a generator of its own, seeded by
`data_stream_seed(data.seed, train.seed, b)`: its data depend on b alone, not on B or on which
members train beside it, so an extension's staging run draws what a from-scratch run would.
The generators live on the net's device, so the draws never cross to or from the CPU (a CUDA
generator gives another stream than a CPU one of the same seed: a run is reproducible on its
device, as the SGLD member noise is). Their states are checkpointed (`DataStreams.state`), so a
resumed run draws exactly the batches an uninterrupted one would.

The samples themselves come from the task's per-step sampler (`fct.tasks.draw_batch`), with
the fixed structure (S, M, teacher maps) of the reference dataset: the data.P samples of
data.seed, which are the run's evaluation set and are never trained on.
"""

import hashlib
from collections.abc import Iterable

import torch
from torch import Tensor

from fct.config import Config, DataConfig
from fct.tasks import Batch, Dataset, draw_batch

# A CPU torch.Generator keeps 32 bits of a seed (as `fct.train.member_noise_seed` notes), so the
# evaluation set's data.seed is compared modulo this.
_SEED_SPACE = 2**32


def data_stream_seed(data_seed: int, train_seed: int, b: int) -> int:
    """Seed of member b's data stream: the first 4 bytes (little-endian) of
    sha256("fct.train.data_stream:<data_seed>:<train_seed>:<b>"). It holds the data seed, so
    runs of two data seeds (two tasks: other S and M) draw unrelated latents, and the train
    seed, so two training seeds of one task see different data, as they see other SGLD noise."""
    if b < 0:
        raise ValueError(f"member index must be >= 0, got {b}")
    text = f"fct.train.data_stream:{data_seed}:{train_seed}:{b}"
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")


def data_stream_seeds(data_seed: int, train_seed: int, members: Iterable[int]) -> list[int]:
    """The stream seeds of `members` (`data_stream_seed`). ValueError naming the members if two
    would draw the same data (about B^2 / 2^33 odds), or if one equals the evaluation set's
    seed: on the CPU it would replay the evaluation set's draws, and train on them."""
    members = list(members)
    seeds = [data_stream_seed(data_seed, train_seed, b) for b in members]
    first: dict[int, int] = {}
    for b, seed in zip(members, seeds, strict=True):
        if seed == data_seed % _SEED_SPACE:
            raise ValueError(
                f"member {b}'s data stream seed equals data.seed = {data_seed}, the seed of the "
                "evaluation set, whose samples it could replay; change train.seed"
            )
        if seed in first:
            raise ValueError(
                f"members {first[seed]} and {b} get the same data stream seed ({seed}) and "
                "would train on the same batches; change train.seed"
            )
        first[seed] = b
    return seeds


class DataStreams:
    """The members' generators and the draw of one step's batches: (x, y) of shape
    (B, batch_size, D) with a member axis, member j's from `generators[j]`, or
    (batch_size, D) for a single network, which takes exactly one generator."""

    def __init__(
        self,
        data: DataConfig,
        reference: Dataset,
        batch_size: int,
        generators: list[torch.Generator],
        member_axis: bool,
    ) -> None:
        if not generators:
            raise ValueError("DataStreams needs at least one generator")
        if not member_axis and len(generators) != 1:
            raise ValueError(f"a single network takes one data stream, got {len(generators)}")
        self.data, self.reference, self.batch_size = data, reference, batch_size
        self.generators, self.member_axis = generators, member_axis

    def draw(self) -> Batch:
        """The next batch of every member (one sampler call per member, none per sample)."""
        batches = [
            draw_batch(self.data, self.reference, self.batch_size, g) for g in self.generators
        ]
        if not self.member_axis:
            return batches[0]
        return Batch(torch.stack([b.x for b in batches]), torch.stack([b.y for b in batches]))

    def state(self) -> list[Tensor]:
        return [g.get_state() for g in self.generators]

    def load_state(self, states: list[Tensor]) -> None:
        if len(states) != len(self.generators):
            raise ValueError(
                f"{len(states)} saved data stream states for {len(self.generators)} members"
            )
        for g, s in zip(self.generators, states, strict=True):
            g.set_state(s.cpu())  # set_state takes a CPU ByteTensor, whatever the device


def make_data_streams(
    cfg: Config, reference: Dataset, members: range, device: torch.device, member_axis: bool
) -> DataStreams:
    """The data streams of ensemble members `members` of an online run of `cfg` (ValueError if
    it is not online), freshly seeded, their samples shaped like `reference`'s."""
    if not cfg.train.online:
        raise ValueError("train.batch_size is null: a full-batch run has no data streams")
    seeds = data_stream_seeds(cfg.data.seed, cfg.train.seed, members)
    generators = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]
    return DataStreams(cfg.data, reference, cfg.train.batch_size, generators, member_axis)
