"""The linear_variants presets: three linear-teacher tasks (orthonormal and isotropic, Gaussian and
isotropic, orthonormal and anisotropic; all centred) on one axis, crossed with N, in a finite
regime (P, D fixed) and an extensive one (P, D proportional to N, as `large_data`). The SGLD step
N * lr is the same at every N, and the schedule is expressed in prior relaxation times."""

import itertools
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from fct.cli import main
from fct.config import Config
from fct.data import make_dataset
from fct.exp import ExpConfig, exp_hash, expand, preset, setting_config
from fct.samples import sample_epochs

FINITE, EXTENSIVE = "linear_variants_finite", "linear_variants_extensive"
FINITE_TINY, EXTENSIVE_TINY = "linear_variants_finite_tiny", "linear_variants_extensive_tiny"
FULL = [FINITE, EXTENSIVE]
TINY = [FINITE_TINY, EXTENSIVE_TINY]
TASK_AXIS = "data.teacher+data.orthonormal_scale+data.center+data.latent_min+data.latent_max"
N_VALUES = {FINITE: [128, 256, 512, 1024], EXTENSIVE: [64, 128, 256, 512, 1024]}
STEP = 0.0128  # h = N * lr, the same at every N
BETA = 15.0
HALF_WIDTHS = {"iso": [1.0, 1.0, 1.0], "aniso": [1.0, 0.7, 0.4]}
# (teacher, orthonormal_scale, half-widths) of the three tasks, in axis order.
TASKS = [
    ("orthonormal", "variance_matched", "iso"),
    ("gaussian", "unit", "iso"),
    ("orthonormal", "variance_matched", "aniso"),
]
PRESETS = FULL + TINY


def _by_task(exp: ExpConfig) -> dict[int, list[Config]]:
    """The configs of each task (0, 1, 2), in N order."""
    settings = expand(exp)
    per_task = len(settings) // 3
    return {
        t: [setting_config(exp, s) for s in settings[t * per_task : (t + 1) * per_task]]
        for t in range(3)
    }


def _relaxation_epochs(exp: ExpConfig) -> float:
    """1 / r of the softest prior mode: beta / (step * weight_lambda)."""
    return exp.beta / (STEP * exp.weight_lambda)


@pytest.mark.parametrize("name", PRESETS)
def test_a_preset_loads_with_three_tasks_on_its_first_axis(name):
    exp = preset(name)
    assert next(iter(exp.axes)) == TASK_AXIS
    assert len(exp.axes[TASK_AXIS]) == 3
    n_n = len(exp.axes["net.N+train.lr"])
    assert len(expand(exp)) == 3 * n_n


@pytest.mark.parametrize("name", PRESETS)
def test_each_task_has_its_teacher_scale_centring_and_half_widths(name):
    for t, configs in _by_task(preset(name)).items():
        teacher, scale, width = TASKS[t]
        for cfg in configs:
            d = cfg.data
            assert (d.teacher, d.orthonormal_scale, d.center) == (teacher, scale, True)
            assert d.latent_max == HALF_WIDTHS[width]
            assert d.latent_min == [-a for a in HALF_WIDTHS[width]]
            assert d.n_latents == 3 and d.task == "linear_teacher"


@pytest.mark.parametrize("name", FULL)
def test_the_n_axis_is_as_stated_and_every_N_shares_one_step(name):
    exp = preset(name)
    for configs in _by_task(exp).values():
        assert [c.net.N for c in configs] == N_VALUES[name]
        for c in configs:
            assert c.net.N * c.train.lr == pytest.approx(STEP, rel=1e-12)
            assert c.train.beta == BETA


@pytest.mark.parametrize("name", FULL)
def test_the_network_and_sgld_settings_follow_large_data(name):
    ld = setting_config(preset("large_data"), expand(preset("large_data"))[0])
    for configs in _by_task(preset(name)).values():
        for c in configs:
            assert (c.net.L, c.net.phi, c.net.B) == (1, "id", 8)
            assert c.net.readout == ld.net.readout == "sqrt_D_over_N"
            assert c.dtype == "float32"
            assert c.spatial is None
            for field in ("optimizer", "weight_lambda", "rate_lambda", "member_noise"):
                assert getattr(c.train, field) == getattr(ld.train, field)


def test_the_finite_sizes_are_fixed_and_the_extensive_sizes_follow_N():
    for c in itertools.chain.from_iterable(_by_task(preset(FINITE)).values()):
        assert (c.data.P, c.data.D_in) == (256, 16)
    ld = preset("large_data")
    for c in itertools.chain.from_iterable(_by_task(preset(EXTENSIVE)).values()):
        assert (c.data.P, c.data.D_in) == (2 * c.net.N, c.net.N)
    assert preset(EXTENSIVE).large_data == ld.large_data


@pytest.mark.parametrize("name", FULL)
def test_the_schedule_is_a_hundred_relaxation_times_after_fifteen_of_burn_in(name):
    exp = preset(name)
    tau = _relaxation_epochs(exp)
    cfg = _by_task(exp)[0][0]
    tc = cfg.train
    assert tau == pytest.approx(1171.875)
    assert tc.sample_start >= 15 * tau
    assert tc.sample_start <= 16 * tau
    assert (tc.n_epochs - tc.sample_start) / tau == pytest.approx(100, abs=0.5)
    assert tc.n_epochs == pytest.approx(135_000, rel=0.01)
    # one draw per relaxation time, 101 draws a chain, as large_data at N = 1024
    assert abs(tc.sample_int - tau) <= 0.5
    assert len(sample_epochs(tc)) == 101
    assert tc.member_noise


@pytest.mark.parametrize("name", PRESETS)
def test_the_data_does_not_depend_on_the_net_seed_and_differs_between_tasks(name):
    exp = preset(name)
    seeded = ExpConfig.model_validate(
        {**exp.model_dump(), "seeds": {**exp.seeds.model_dump(), "net": 7}}
    )
    first = {}
    for t, (a, b) in enumerate(zip(_by_task(exp).values(), _by_task(seeded).values())):
        for ca, cb in zip(a, b):
            assert ca.net.seed != cb.net.seed
            assert ca.section_hash("data") == cb.section_hash("data")
            assert ca.data.seed == cb.data.seed == exp.seeds.data
        first[t] = a[0].section_hash("data")
    assert len(set(first.values())) == 3


def test_the_finite_data_is_the_same_at_every_N_of_a_task():
    for configs in _by_task(preset(FINITE)).values():
        assert len({c.section_hash("data") for c in configs}) == 1


@pytest.mark.parametrize("name", TINY)
def test_the_tiny_twins_share_the_rules_of_their_preset(name):
    exp = preset(name)
    assert exp.beta == BETA
    for configs in _by_task(exp).values():
        steps = {c.net.N * c.train.lr for c in configs}
        assert len(steps) == 1


def test_centred_data_has_the_stated_moments():
    """Exact centring and the variance-matched scale are in the data the presets build."""
    cfg = _by_task(preset(FINITE_TINY))[0][0]
    ds = make_dataset(cfg.data, torch.device("cpu"), torch.float64)
    z = torch.stack([ds.factors[f"z{k}"] for k in range(3)], dim=1)
    assert z.mean(0).abs().max() < 1e-12
    wx = ds.extras["W_X"]
    d, k = cfg.data.D_in, cfg.data.n_latents
    torch.testing.assert_close(wx.T @ wx, (d / k) * torch.eye(k, dtype=wx.dtype))


@pytest.mark.parametrize("name", FULL)
def test_the_exp_hash_is_stable_for_the_preset(name):
    assert exp_hash(preset(name)) == exp_hash(
        ExpConfig.model_validate_json(preset(name).model_dump_json())
    )


@pytest.mark.parametrize("twin", TINY)
def test_a_tiny_twin_trains_end_to_end_through_exp_run(twin, tmp_path):
    root = tmp_path / "exp"
    assert main(["exp", "init", str(root), "--preset", twin]) == 0
    exp = preset(twin)
    # one setting per task, the smallest N
    n_n = len(exp.axes["net.N+train.lr"])
    for index in range(0, 3 * n_n, n_n):
        assert main(["exp", "run", str(root), "--index", str(index)]) == 0
    settings = expand(exp)
    for index in range(0, 3 * n_n, n_n):
        cfg = setting_config(exp, settings[index])
        samples = root / settings[index].relpath / "train" / "samples"
        assert (root / settings[index].relpath / "train" / "final.pt").exists()
        assert len(list(samples.glob("*.pt"))) == len(sample_epochs(cfg.train)) == 3


# ------------------------------------------------------------------------ the SLURM scripts
JOBS = Path(__file__).parents[1] / "jobs"
SCRIPT_N_SETTINGS = {FINITE: 12, EXTENSIVE: 15}


@pytest.mark.parametrize("name", FULL)
def test_a_slurm_wrapper_sizes_one_gpu_task_per_setting_and_a_dry_run_submits_nothing(
    name, tmp_path
):
    root = tmp_path / "exp"
    assert main(["exp", "init", str(root), "--preset", name]) == 0
    script = JOBS / f"{name}.sh"
    run = subprocess.run(
        ["bash", str(script), str(root), "--dry-run"],
        env={**os.environ, "FCT_PYTHON": sys.executable},
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    assert f"--array=0-{SCRIPT_N_SETTINGS[name] - 1}" in run.stdout
    assert f"{name}_%A_%a" in run.stdout
    header = [x for x in script.read_text().splitlines() if x.startswith("#SBATCH")]
    assert "#SBATCH --gres=gpu:1" in header
    assert f"#SBATCH -J {name.replace('_', '-')}" in header
