"""Expected-hash helpers for tests that rebuild a section hash from the config dump."""

from typing import Any

from fct.config import DataConfig

# Data fields added after the hand-written expected hashes below were first written. Each is
# omitted from the hash while at its default. Listed by name, not read from the production
# table, so the tests that name older fields by hand still check those independently.
TOY_FIELDS = ("toy_sector_dims", "toy_sector_radii", "toy_D_out")


def drop_toy_fields(payload: dict[str, Any]) -> None:
    """Remove from `payload["data"]` (a config dump, edited in place) each toy field that holds
    its default."""
    for name in TOY_FIELDS:
        if payload["data"][name] == DataConfig.model_fields[name].get_default(
            call_default_factory=True
        ):
            del payload["data"][name]
