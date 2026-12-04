"""Expected-hash helpers for tests that rebuild a section hash from the config dump."""

from typing import Any

from fct.config import HASH_OMITTED_AT_DEFAULT, Config
from fct.schema import exclude_at_default


def drop_omitted_at_default(
    cfg: Config, payload: dict[str, Any], keep: tuple[str, ...] = ()
) -> None:
    """Remove from `payload` (a dump of `cfg`, edited in place) every field the production table
    `HASH_OMITTED_AT_DEFAULT` leaves out while it holds its default, except the field names in
    `keep`. Tests that name the fields of an older generation by hand call this for the rest, so
    a field added later does not move their expected hash."""
    for section, fields in exclude_at_default(cfg, HASH_OMITTED_AT_DEFAULT).items():
        for name in fields:
            if name not in keep and section in payload:
                payload[section].pop(name, None)
