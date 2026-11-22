"""Rewrite the mean-field fixtures that move with the solve, from the code as it stands:

    uv run python scripts/regenerate_meanfield_fixtures.py

- `tests/fixtures/meanfield_exact_linear_readout_n.pt`: Phi, Phi_hat and the solve hash of the
  small "N"-readout config of `exact_linear_readout_n_problem` (L = 2, N = 16, D_out = 8, so
  gamma = 1/2, on n_points = 10 of P = 12 points), which tests/test_meanfield_readout_gain.py
  compares with bit for bit;
- the "solve" lists of `tests/fixtures/preset_hashes.json` (every preset setting's
  `meanfield_hash`), checked by tests/test_exp_hashes.py. Only those lists are rewritten: the
  script refuses to write if an experiment hash, a setting count, a directory or a train hash of
  a preset differs from its pin, since a change of the action must move the solve hashes alone.

Rerun this only when the solve is meant to change (the action, `MEANFIELD_ACTION_VERSION`, or the
exact solve's iteration, `config.EXACT_LINEAR_FIELDS`), and say why in the commit. The HMC fixtures and `meanfield_hashes.json` are written by
tests/pinned_runs.py, not here.
"""

import json
from pathlib import Path

import torch

from fct.config import Config, DataConfig, MeanFieldConfig, NetConfig, TrainConfig
from fct.data import Dataset

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
EXACT_LINEAR_READOUT_N = FIXTURES / "meanfield_exact_linear_readout_n.pt"
PRESET_HASHES = FIXTURES / "preset_hashes.json"
F64 = {"device": "cpu", "dtype": torch.float64}


def exact_linear_readout_n_problem() -> tuple[Config, Dataset]:
    """The config and data of the pinned solve: Gaussian x and y of seed 1, the sizes those of
    the config (data.d = 8 is the position task's output dimension, D_out)."""
    cfg = Config(
        data=DataConfig(P=12, D_in=8, d=8),
        net=NetConfig(N=16, L=2, phi="id"),
        train=TrainConfig(weight_lambda=0.5, rate_lambda=0.1, beta=10.0, optimizer="sgld"),
        meanfield=MeanFieldConfig(n_points=10),
        device="cpu",
    )
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(12, 8, generator=gen, **F64)
    y = torch.randn(12, 8, generator=gen, **F64)
    return cfg, Dataset(x=x, y=y, Q=None, period=None)


def exact_linear_readout_n_payload(scratch: Path = FIXTURES) -> dict:
    """The fixture's content, solved by `run_meanfield` (its cache in a throwaway directory
    under `scratch`, never the system /tmp)."""
    from tempfile import TemporaryDirectory

    from fct.meanfield import meanfield_hash, run_meanfield
    from fct.model import make_net

    cfg, dataset = exact_linear_readout_n_problem()
    net = make_net(cfg.net, cfg.data.D_in, dataset.y.shape[1], "cpu", torch.float64)
    with TemporaryDirectory(dir=scratch) as cache:
        result = run_meanfield(cfg, dataset, net, Path(cache), log=lambda _m: None)
    return {"Phi": result.Phi, "Phi_hat": result.Phi_hat, "meanfield_hash": meanfield_hash(cfg)}


def write_exact_linear_readout_n(path: Path = EXACT_LINEAR_READOUT_N) -> None:
    torch.save(exact_linear_readout_n_payload(path.parent), path)


def preset_hash_entry(name: str) -> dict:
    """The pin of preset `name` as tests/test_exp_hashes.py checks it."""
    from fct.exp import exp_hash, expand, preset, setting_config
    from fct.meanfield import meanfield_hash

    exp = preset(name)
    settings = expand(exp)
    configs = [setting_config(exp, s) for s in settings]
    return {
        "exp_hash": exp_hash(exp),
        "n_settings": len(settings),
        "relpaths": [str(s.relpath) for s in settings],
        "train": [c.section_hash("data", "net", "train") for c in configs],
        "solve": [meanfield_hash(c) for c in configs],
    }


def preset_pins_with_new_solve_hashes(pins: dict) -> dict:
    """`pins` (the content of preset_hashes.json) with every preset's "solve" list recomputed.
    ValueError, before anything is returned, when the presets and the pinned names differ (a
    preset without a pin, or a pin without a preset) or anything but a solve list would move."""
    from fct.exp import preset_names

    names = preset_names()
    unpinned, orphaned = sorted(set(names) - set(pins)), sorted(set(pins) - set(names))
    if unpinned or orphaned:
        raise ValueError(
            f"presets without a pin: {unpinned}; pins without a preset: {orphaned}. Pin a new "
            "preset by hand (tests/test_exp_hashes.py), not with this script"
        )
    new = {}
    for name, pin in pins.items():
        now = preset_hash_entry(name)
        moved = [k for k in pin if k != "solve" and now[k] != pin[k]]
        if moved or set(now) != set(pin):
            raise ValueError(f"preset {name!r}: {moved} moved, not only the solve hashes")
        new[name] = {**pin, "solve": now["solve"]}
    return new


def main() -> None:
    """Compute and check both fixtures, then write them: a refusal leaves both files as they
    were."""
    pins = preset_pins_with_new_solve_hashes(json.loads(PRESET_HASHES.read_text()))
    payload = exact_linear_readout_n_payload()
    torch.save(payload, EXACT_LINEAR_READOUT_N)
    PRESET_HASHES.write_text(json.dumps(pins, indent=1) + "\n")
    print(f"wrote {EXACT_LINEAR_READOUT_N} and the solve hashes in {PRESET_HASHES}")


if __name__ == "__main__":
    main()
