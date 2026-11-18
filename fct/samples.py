"""The store of posterior samples drawn along SGLD chains: CACHE_DIR/train/samples/.

A run with `train.sample_int > 0` writes `sample_<epoch>.pt` at every epoch of
`sample_epochs`: the parameters of every member at the start of that epoch (after `epoch`
steps; epoch n_epochs is the final state), with a leading member axis (of 1 for a single
network), in float32 whatever the training dtype. Each file also holds its epoch and is stamped
with the train hash (`fct.cache.save_artefact`), so a stale sample is refused like any artefact.

One file per epoch makes the store resumable, since a resumed run rewrites only the samples
from its checkpoint on (`check_store`), and extendable, since an ensemble extension merges the
new members into each file along the member axis (`merge_sample`). This module is the storage
layer: `fct.train` writes the store while it trains, and its `load_samples` and `sample_net`
read it under a config.
"""

import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor

from fct.cache import StaleCacheError, load_artefact, read_config_hash, save_artefact
from fct.config import TrainConfig

SAMPLES_DIR = "samples"
SAMPLE_DTYPE = torch.float32
BYTES_PER_PARAMETER = 4  # float32
_SAMPLE_NAME = re.compile(r"sample_(\d+)\.pt")


def samples_dir(train_dir: Path) -> Path:
    """Where a run in `train_dir` (CACHE_DIR/train, or an extension's staging directory) keeps
    its samples."""
    return Path(train_dir) / SAMPLES_DIR


def sample_epochs(tc: TrainConfig) -> list[int]:
    """The epochs `tc` draws a sample at: sample_start, sample_start + sample_int, ... up to
    n_epochs inclusive; none when sample_int = 0."""
    if not tc.samples_on:
        return []
    return list(range(tc.sample_start, tc.n_epochs + 1, tc.sample_int))


def sample_path(directory: Path, epoch: int) -> Path:
    """The file of the sample at `epoch`, zero-padded to six digits like the checkpoints."""
    return Path(directory) / f"sample_{epoch:06d}.pt"


def stored_epochs(directory: Path) -> dict[int, Path]:
    """Epoch -> file of every sample in `directory` (none if it does not exist). A `.tmp` file
    an interrupted write left behind is not a sample."""
    found = {}
    for path in Path(directory).glob("sample_*.pt"):
        match = _SAMPLE_NAME.fullmatch(path.name)
        if match is None:
            raise ValueError(f"{path} is in the sample store but is not named sample_<epoch>.pt")
        found[int(match.group(1))] = path
    return found


def sample_state(net_state: dict[str, Tensor], member_axis: bool) -> dict[str, Tensor]:
    """A net's state dict as a sample: float32 on the CPU, with a member axis (a single
    network's gains one of length 1)."""
    return {
        name: (t if member_axis else t.unsqueeze(0)).detach().to("cpu", SAMPLE_DTYPE)
        for name, t in net_state.items()
    }


def write_sample(directory: Path, epoch: int, state: dict[str, Tensor], config_hash: str) -> Path:
    """Write the sample of `epoch` (a `sample_state`), stamped with `config_hash`."""
    path = sample_path(directory, epoch)
    save_artefact(path, {"epoch": epoch, "net_state_dict": state}, config_hash)
    return path


def _refuse_off_schedule(stored: dict[int, Path], schedule: Sequence[int], hint: str) -> None:
    """ValueError naming the first stored file at an epoch outside `schedule`."""
    off = sorted(set(stored) - set(schedule))
    if off:
        raise ValueError(
            f"{stored[off[0]]} is not at an epoch this config samples ({list(schedule)}){hint}"
        )


def check_store(directory: Path, schedule: Sequence[int], start: int, config_hash: str) -> None:
    """Check the store a run starting (or resuming) at epoch `start` finds: every file must be
    at an epoch of `schedule` (ValueError naming it), and every scheduled epoch before `start`
    must already have its file (FileNotFoundError) stamped with `config_hash`
    (StaleCacheError), because the run will not pass that epoch again. Files from `start` on
    are rewritten by the run, bit for bit for a run resumed from its checkpoint."""
    stored = stored_epochs(directory)
    _refuse_off_schedule(
        stored,
        schedule,
        "; it belongs to another run: use a fresh cache directory or delete the samples",
    )
    for epoch in (e for e in schedule if e < start):
        path = sample_path(directory, epoch)
        if epoch not in stored:
            raise FileNotFoundError(
                f"{path} is missing, but the run resumes after it (at epoch {start}) and cannot "
                "draw it again; delete the train directory to retrain from scratch"
            )
        found = read_config_hash(path)
        if found != config_hash:
            raise StaleCacheError(
                f"{path} was written with config hash {found!r} but the run resuming at epoch "
                f"{start} has hash {config_hash!r}; delete the train directory to retrain"
            )


def store_bytes(n_samples: int, n_members: int, n_params: int) -> int:
    """The size of a sample store on disk, without the files' small overhead: samples x
    members x parameters per member x 4 bytes."""
    return n_samples * n_members * n_params * BYTES_PER_PARAMETER


def check_budget(
    n_samples: int, n_members: int, n_params: int, limit: int, log: Callable[[str], None]
) -> None:
    """Log the size the store will reach and raise ValueError, naming it, if it exceeds
    `limit` bytes (`train.max_sample_bytes`)."""
    size = store_bytes(n_samples, n_members, n_params)
    text = (
        f"{n_samples} samples x {n_members} members x {n_params} parameters x "
        f"{BYTES_PER_PARAMETER} bytes = {size} bytes ({size / 1e9:.3g} GB)"
    )
    if size > limit:
        raise ValueError(
            f"the sample store would hold {text}, over train.max_sample_bytes = {limit} bytes; "
            "raise sample_int or sample_start, or raise max_sample_bytes"
        )
    log(f"sample store: {text}")


def _members_of(payload: dict) -> int:
    return next(iter(payload["net_state_dict"].values())).shape[0]


class ExtensionHashes(NamedTuple):
    """The three train hashes of an extension: the store's (b0 members), the staging run's (the
    K new ones) and the extended run's (B = b0 + K)."""

    old: str
    staged: str
    extended: str


def merge_sample(
    directory: Path,
    staged_directory: Path,
    epoch: int,
    hashes: ExtensionHashes,
    n_members: int,
) -> None:
    """Append the staged sample of `epoch` (an extension's new members) to the store's, along
    the member axis, and stamp the result with the extended run's hash. `n_members` is the
    extended count. A file that already carries the extended hash, with `n_members` members,
    was merged by an interrupted extension and is left as it is. StaleCacheError for a file of
    another hash, ValueError if the merged member count or the epochs do not fit."""
    old_hash, staged_hash, new_hash = hashes.old, hashes.staged, hashes.extended
    path = sample_path(directory, epoch)
    if read_config_hash(path) == new_hash:
        members = _members_of(load_artefact(path, new_hash, "cpu"))
        if members != n_members:
            raise ValueError(f"{path} holds {members} members, the extended run {n_members}")
        return
    old = load_artefact(path, old_hash, "cpu")
    staged = load_artefact(sample_path(staged_directory, epoch), staged_hash, "cpu")
    if old["epoch"] != epoch or staged["epoch"] != epoch:
        raise ValueError(
            f"the samples of epoch {epoch} hold epochs {old['epoch']}, {staged['epoch']}"
        )
    if _members_of(old) + _members_of(staged) != n_members:
        raise ValueError(
            f"{path} ({_members_of(old)} members) and its staged sample ({_members_of(staged)}) "
            f"do not add up to the extended run's {n_members}"
        )
    state = {
        name: torch.cat([t, staged["net_state_dict"][name]])
        for name, t in old["net_state_dict"].items()
    }
    write_sample(directory, epoch, state, new_hash)


@dataclass(frozen=True)
class Sample:
    """One sample epoch of a run: `params[name]` has a leading axis over `members` (the
    indices, in the ensemble, of the members it holds), in float32."""

    epoch: int
    members: tuple[int, ...]
    params: dict[str, Tensor]


class SampleSet:
    """The samples of a run, read lazily: it holds only the file names, and loading one sample
    (`[i]`, or each step of iterating) reads that one file, so a large store is never in memory
    at once. `open_samples` has checked every file's hash; each is checked again as it is loaded
    (StaleCacheError). `members` None keeps every member; else only those, in that order, read
    through a memory map so that the other members' pages are not read.
    An int indexes one sample and a slice gives the `SampleSet` of those epochs."""

    def __init__(
        self, paths: dict[int, Path], expected_hash: str, members: Sequence[int] | None = None
    ) -> None:
        self._paths = dict(sorted(paths.items()))
        self._hash = expected_hash
        self._members = None if members is None else tuple(members)

    @property
    def epochs(self) -> tuple[int, ...]:
        return tuple(self._paths)

    def __len__(self) -> int:
        return len(self._paths)

    def __getitem__(self, i: int | slice) -> "Sample | SampleSet":
        if isinstance(i, slice):
            kept = {epoch: self._paths[epoch] for epoch in self.epochs[i]}
            return SampleSet(kept, self._hash, self._members)
        if not isinstance(i, int):
            raise TypeError(f"a SampleSet is indexed by an int or a slice, not {type(i).__name__}")
        epoch = self.epochs[i]
        return self._load(epoch, self._paths[epoch])

    def __iter__(self) -> Iterator[Sample]:
        for epoch, path in self._paths.items():
            yield self._load(epoch, path)

    def _load(self, epoch: int, path: Path) -> Sample:
        payload = load_artefact(path, self._hash, "cpu", mmap=self._members is not None)
        if payload["epoch"] != epoch:
            raise ValueError(f"{path} holds the sample of epoch {payload['epoch']}")
        state = payload["net_state_dict"]
        n = _members_of(payload)
        members = tuple(range(n)) if self._members is None else self._members
        bad = [b for b in members if not 0 <= b < n]
        if bad:
            raise IndexError(f"members {bad} out of range for {path}, which holds {n}")
        if self._members is not None:
            index = torch.tensor(members)
            state = {name: t[index] for name, t in state.items()}
        return Sample(epoch, members, state)


def open_samples(
    directory: Path,
    schedule: Sequence[int],
    expected_hash: str,
    complete: bool,
    members: Sequence[int] | None = None,
    extension_pending: bool = False,
) -> SampleSet:
    """The `SampleSet` of the store in `directory`, whose run samples at `schedule`. The files
    must be the start of the schedule, without gaps (a run still going has written only the
    first ones), and all of it when `complete` (the run is finished). ValueError naming the
    first file that is missing, or one off the schedule, and StaleCacheError for the first
    whose hash is not `expected_hash`, so a mixed store fails here rather than part way through
    an iteration. Only each file's hash is read, not its tensors. With `extension_pending` (an
    extension's staging directory exists) a stale file is likely one the extension has yet to
    merge, so the error says to finish the extension rather than to delete the file."""
    stored = stored_epochs(directory)
    _refuse_off_schedule(stored, schedule, "")
    n = len(stored)
    if list(schedule[:n]) != sorted(stored) or (complete and n < len(schedule)):
        missing = next(e for e in schedule if e not in stored)
        raise ValueError(f"{sample_path(directory, missing)} is missing from the sample store")
    for path in stored.values():
        found = read_config_hash(path)
        if found != expected_hash:
            fix = (
                "An extension of this run is pending and has not merged this file yet: run the "
                "setting again to finish it (do not delete the file)."
                if extension_pending
                else "Use a fresh cache directory or delete this file."
            )
            raise StaleCacheError(
                f"{path} was written with config hash {found!r} but the current config has "
                f"hash {expected_hash!r}. {fix}"
            )
    return SampleSet(stored, expected_hash, members)
