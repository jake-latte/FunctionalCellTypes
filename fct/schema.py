"""Building blocks of every config model: the strict base model and the constrained types.

They live apart from `fct.config` so that modules whose own config is a section of `Config`
(`fct.spatial`) can use them without importing `fct.config`, which imports those sections.
`per_latent_bounds` lives here too: `fct.tasks` (which the config imports for `TASK_SPECS`) and
the config both need it, and a home in either would make an import cycle.
"""

import math
from collections.abc import Mapping
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

# Constrained types: the config is the boundary, so impossible values fail at load time.
PosInt = Annotated[int, Field(ge=1)]
NonNegInt = Annotated[int, Field(ge=0)]
PosFloat = Annotated[float, Field(gt=0)]
NonNegFloat = Annotated[float, Field(ge=0)]
# One end of the linear teacher's latent interval: a float shared by every latent, or one float
# per latent. A scalar dumps (and so hashes) as the bare float it always was.
LatentBound = FiniteFloat | list[FiniteFloat]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


def exclude_at_default(model: BaseModel, table: Mapping[str, Any]) -> dict[str, Any]:
    """A nested pydantic `exclude` for every dotted path of `table` at which `model` holds the
    value listed for it. This is how a field added after artefacts were written stays out of
    their hashes and texts: at that value it is left out, so everything that does not set it
    is byte-identical to what it was before the field existed. A path whose parent is None
    (an unset optional section) is skipped; an unknown field raises AttributeError."""
    exclude: dict[str, Any] = {}
    for path, value in table.items():
        *parents, leaf = path.split(".")
        node, target = model, exclude
        for name in parents:
            node = getattr(node, name)
            if node is None:
                break
            target = target.setdefault(name, {})
        else:
            if getattr(node, leaf) == value:
                target[leaf] = True
    return {name: sub for name, sub in exclude.items() if sub != {}}


def per_latent_bounds(
    latent_min: LatentBound, latent_max: LatentBound, n_latents: int
) -> tuple[list[float], list[float]]:
    """(lo, hi), each a list of `n_latents` floats: the bounds of every latent, a scalar being
    broadcast. ValueError naming the field if a list's length is not `n_latents`, and naming the
    latent (when either bound is a list) unless its interval is non-empty (lo < hi) with a
    finite width: the latents are lo + width * rand, so an overflowing width (finite bounds near
    +-1e308) would make them non-finite without any other error."""
    bounds = {"latent_min": latent_min, "latent_max": latent_max}
    for field, bound in bounds.items():
        if isinstance(bound, list) and len(bound) != n_latents:
            raise ValueError(
                f"{field} has {len(bound)} entries but n_latents = {n_latents}: give a float "
                "(the same for every latent) or exactly one float per latent"
            )
    lo, hi = (
        list(bound) if isinstance(bound, list) else [bound] * n_latents for bound in bounds.values()
    )
    per_latent = isinstance(latent_min, list) or isinstance(latent_max, list)
    for i, (a, b) in enumerate(zip(lo, hi)):
        where = f"latent {i}: " if per_latent else ""
        if not a < b:
            raise ValueError(
                f"{where}latent_min must be below latent_max; got latent_min={a}, latent_max={b}"
            )
        if not math.isfinite(b - a):
            raise ValueError(
                f"{where}latent_max - latent_min must be finite; got latent_min={a}, "
                f"latent_max={b}, whose difference overflows"
            )
    return lo, hi
