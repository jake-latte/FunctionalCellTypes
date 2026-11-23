"""`net.readout`: the scale of the linear readout, Z = c V^T phi(h) / N with c = 1 ("N") or
c = sqrt(D_out) ("sqrt_D_over_N")."""

import math

import pytest
import torch

from fct.config import Config, NetConfig
from fct.exp import exp_text, expand, preset, setting_config
from fct.model import MLP, EnsembleMLP, make_net

P, D_IN, D_OUT, N = 5, 3, 4, 6
CPU, F64 = torch.device("cpu"), torch.float64
SECTIONS = [("net",), ("data", "net", "train"), ("data", "net", "train", "meanfield")]
# Section digests written before `readout` existed (Config() and a preset-like net): they must
# not move. The meanfield one was recomputed when MEANFIELD_ACTION_VERSION 2 (the readout
# determinant term, n_points None) moved every hash holding the meanfield section.
# The meanfield digest hashes an unset `meanfield.n_points` as SAMPLED_DEFAULT_POINTS; before
# that it hashed as None (KNOWN_UNSET_NONE).
KNOWN = {
    ("net",): "41e959edab56",
    ("data", "net", "train"): "629c7b68d953",
    ("data", "net", "train", "meanfield"): "2acf66908e37",
}
KNOWN_UNSET_NONE = {**KNOWN, ("data", "net", "train", "meanfield"): "a53b8eae5d01"}
KNOWN_PRESET_LIKE = {("net",): "7b8e931ee716", ("data", "net", "train"): "55d8adddc35f"}


def _x() -> torch.Tensor:
    return torch.randn(P, D_IN, dtype=F64, generator=torch.Generator().manual_seed(7))


def _cfg(readout: str, B: int = 1, L: int = 2) -> NetConfig:
    return NetConfig(N=N, L=L, phi="tanh", B=B, seed=3, readout=readout)


def test_the_default_readout_is_N_and_unknown_values_are_rejected():
    assert NetConfig().readout == "N"
    with pytest.raises(ValueError, match="readout"):
        NetConfig(readout="D")


def test_existing_digests_are_unchanged_and_the_new_readout_has_its_own():
    plain = Config()
    for s in SECTIONS:
        assert plain.section_hash(*s) == KNOWN[s]
        assert Config(net=NetConfig(readout="N")).section_hash(*s) == KNOWN[s]
    like = Config(net=NetConfig(N=64, L=1, phi="id", B=8))
    for s, digest in KNOWN_PRESET_LIKE.items():
        assert like.section_hash(*s) == digest
    scaled = Config(net=NetConfig(readout="sqrt_D_over_N"))
    for s in SECTIONS:
        assert scaled.section_hash(*s) != KNOWN[s]
    assert scaled.section_hash("data", "train") == plain.section_hash("data", "train")


def test_the_meanfield_digest_moved_only_by_the_unset_points(unset_points_hashed_as_none):
    for s in SECTIONS:
        assert Config().section_hash(*s) == KNOWN_UNSET_NONE[s]


@pytest.mark.parametrize("L", [1, 2])
def test_mlp_output_is_sqrt_D_out_times_the_default_on_the_same_weights(L):
    base = make_net(_cfg("N", L=L), D_IN, D_OUT, CPU, F64)
    scaled = make_net(_cfg("sqrt_D_over_N", L=L), D_IN, D_OUT, CPU, F64)
    assert isinstance(scaled, MLP) and torch.equal(scaled.V, base.V)
    H0, Z0 = base(_x())
    H1, Z1 = scaled(_x())
    torch.testing.assert_close(Z1, math.sqrt(D_OUT) * Z0, rtol=1e-13, atol=0)
    assert torch.equal(H0, H1)  # the hidden layers do not read the readout


def test_ensemble_output_is_sqrt_D_out_times_the_default_and_each_members():
    base = make_net(_cfg("N", B=3), D_IN, D_OUT, CPU, F64)
    scaled = make_net(_cfg("sqrt_D_over_N", B=3), D_IN, D_OUT, CPU, F64)
    assert isinstance(scaled, EnsembleMLP)
    _, Z0 = base(_x())
    _, Z1 = scaled(_x())
    torch.testing.assert_close(Z1, math.sqrt(D_OUT) * Z0, rtol=1e-13, atol=0)
    for b in range(3):  # the member copy and the ensemble rebuilt from members keep the scale
        torch.testing.assert_close(scaled.member(b)(_x())[1], Z1[b], rtol=1e-12, atol=1e-13)
    rebuilt = EnsembleMLP([scaled.member(b) for b in range(3)])
    torch.testing.assert_close(rebuilt(_x())[1], Z1, rtol=1e-13, atol=0)


def test_a_batched_single_member_and_a_member_subset_keep_the_scale():
    full = make_net(_cfg("sqrt_D_over_N", B=3), D_IN, D_OUT, CPU, F64)
    part = make_net(_cfg("sqrt_D_over_N", B=3), D_IN, D_OUT, CPU, F64, members=range(1, 3))
    one = make_net(_cfg("sqrt_D_over_N", B=1), D_IN, D_OUT, CPU, F64, batched=True)
    torch.testing.assert_close(part(_x())[1], full(_x())[1][1:], rtol=1e-13, atol=0)
    assert one.readout_gain == math.sqrt(D_OUT)


def test_members_with_different_readout_scales_cannot_be_ensembled():
    a = make_net(_cfg("N"), D_IN, D_OUT, CPU, F64)
    b = make_net(_cfg("sqrt_D_over_N"), D_IN, D_OUT, CPU, F64)
    with pytest.raises(ValueError, match="readout_gain"):
        EnsembleMLP([a, b])


def test_from_weights_takes_the_gain_and_defaults_to_one():
    U, V = torch.randn(N, D_IN), torch.randn(N, D_OUT)
    plain = MLP.from_weights(U, [], V, 1.0, torch.tanh)
    assert plain.readout_gain == 1.0
    scaled = MLP.from_weights(U, [], V, 1.0, torch.tanh, gain=2.5)
    x = torch.randn(P, D_IN)
    torch.testing.assert_close(scaled(x)[1], 2.5 * plain(x)[1])


@pytest.mark.parametrize("name", ["large_data", "large_data_tiny"])
def test_the_large_data_presets_set_the_scaled_readout(name):
    exp = preset(name)
    assert exp.readout == "sqrt_D_over_N"
    assert all(setting_config(exp, s).net.readout == "sqrt_D_over_N" for s in expand(exp))


def test_an_experiment_states_the_readout_only_when_it_is_not_the_default():
    assert '"readout"' not in exp_text(preset("tiny"))
    assert '"readout": "sqrt_D_over_N"' in exp_text(preset("large_data_tiny"))


def test_a_trained_scaled_readout_survives_reloading_and_the_view(large_data_three_widths_root):
    """The run behind the fixture trained `large_data_tiny` (sqrt_D_over_N); reloading its samples
    through `sample_net` and reading them through `large_data_view` keeps the gain."""
    from fct import large_data_view as lv
    from fct.train import load_samples, sample_net

    root = large_data_three_widths_root
    setting = lv.large_data_settings(root)[1]
    cfg = setting.cfg
    assert cfg.net.readout == "sqrt_D_over_N"
    sample = load_samples(setting.directory, cfg)[-1]
    net = sample_net(cfg, sample, device=CPU, dtype=F64)
    plain_cfg = cfg.model_copy(update={"net": cfg.net.model_copy(update={"readout": "N"})})
    plain = sample_net(plain_cfg, sample, device=CPU, dtype=F64)
    D = setting.D
    assert net.readout_gain == math.sqrt(D) and plain.readout_gain == 1.0
    data = lv.setting_data(root, setting.index, n_test=8)
    with torch.no_grad():
        z, z_plain = net(data.train.x)[1], plain(data.train.x)[1]
    torch.testing.assert_close(z, math.sqrt(D) * z_plain, rtol=1e-12, atol=0)
    predictions = lv.sample_predictions(root, setting.index, n_test=8)
    torch.testing.assert_close(torch.as_tensor(predictions.f_train), z, rtol=1e-12, atol=0)
