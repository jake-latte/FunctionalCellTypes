"""The `.gitignore` that keeps an experiment ROOT's results local and tracks only its exp.json."""

import os
import subprocess
from pathlib import Path

import pytest

from fct.exp import ExpError, init_root, preset
from fct.spec_ignore import (
    SPEC_IGNORE_TEXT,
    ignore_conflict,
    is_under_tmp,
    tracks_only_the_spec,
    write_spec_ignore,
)

EXPECTED = (
    "# Experiment results stay local; only the spec is tracked (see docs/design.md).\n"
    "*\n!.gitignore\n!exp.json\n"
)


def test_the_ignore_text_is_exactly_the_policy():
    assert SPEC_IGNORE_TEXT == EXPECTED


def fake_repo(base: Path) -> Path:
    repo = base / "clone"
    (repo / ".git").mkdir(parents=True)
    return repo


@pytest.mark.parametrize(
    ("rel", "under_tmp"),
    [
        ("tmp/run", True),
        ("tmp", True),
        ("exp/tmp/a/b", True),
        ("linear_finite-exp", False),
        ("tmpfoo/run", False),
        ("mytmp", False),
    ],
)
def test_a_root_is_under_tmp_only_if_a_directory_below_the_repo_is_named_tmp(
    tmp_path, rel, under_tmp
):
    assert is_under_tmp(fake_repo(tmp_path) / rel) is under_tmp


def test_a_tmp_above_the_repo_does_not_count(tmp_path):
    repo = fake_repo(tmp_path / "tmp" / "home")
    assert not is_under_tmp(repo / "exp")
    assert tracks_only_the_spec(repo / "exp")
    assert is_under_tmp(repo / "tmp" / "exp")
    assert not tracks_only_the_spec(repo / "tmp" / "exp")


def test_outside_any_repository_there_is_nothing_to_track(tmp_path):
    assert not tracks_only_the_spec(tmp_path / "exp")


def test_the_repo_top_level_is_never_given_the_ignore(tmp_path):
    repo = fake_repo(tmp_path)
    assert not tracks_only_the_spec(repo)
    with pytest.raises(ValueError, match="top level"):
        write_spec_ignore(repo)
    assert not (repo / ".gitignore").exists()


def test_write_creates_the_exact_file(tmp_path):
    assert write_spec_ignore(tmp_path) is True
    assert (tmp_path / ".gitignore").read_text() == EXPECTED


def test_write_is_idempotent_and_reports_no_change(tmp_path):
    write_spec_ignore(tmp_path)
    assert write_spec_ignore(tmp_path) is False


def test_write_refuses_a_different_existing_gitignore(tmp_path):
    (tmp_path / ".gitignore").write_text("*.pt\n")
    with pytest.raises(ValueError, match="differs"):
        write_spec_ignore(tmp_path)
    assert (tmp_path / ".gitignore").read_text() == "*.pt\n"


def test_ignore_conflict_is_none_when_absent_or_equal(tmp_path):
    assert ignore_conflict(tmp_path) is None
    write_spec_ignore(tmp_path)
    assert ignore_conflict(tmp_path) is None


def test_init_root_inside_tmp_writes_no_gitignore(tmp_path):
    root = fake_repo(tmp_path) / "tmp" / "root"
    init_root(preset("modularity"), root)
    assert sorted(p.name for p in root.iterdir()) == ["exp.json"]


def test_init_root_outside_tmp_writes_the_gitignore(tmp_path):
    root = fake_repo(tmp_path) / "root"
    init_root(preset("modularity"), root)
    assert (root / ".gitignore").read_text() == EXPECTED


def test_init_root_with_force_also_writes_it(tmp_path):
    root = fake_repo(tmp_path) / "root"
    init_root(preset("modularity"), root, force=True)
    assert (root / ".gitignore").read_text() == EXPECTED


def test_init_root_refuses_a_conflicting_gitignore_before_writing_the_spec(tmp_path):
    root = fake_repo(tmp_path) / "root"
    root.mkdir()
    (root / ".gitignore").write_text("other\n")
    with pytest.raises(ExpError, match="differs"):
        init_root(preset("modularity"), root)
    assert not (root / "exp.json").exists()


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    # the host's global excludes must not decide what is ignored
    env = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null"}
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=False, env=env
    )


def test_git_tracks_only_the_spec(tmp_path):
    repo = tmp_path / "repo"
    root = repo / "exp-a"
    (root / "setting-0").mkdir(parents=True)
    _git(repo, "init", "-q")
    write_spec_ignore(root)
    for name in ["exp.json", ".gitignore"]:
        (root / name).write_text("{}\n" if name == "exp.json" else EXPECTED)
    (root / "setting-0" / "final.pt").write_bytes(b"x")
    (root / "final.pt").write_bytes(b"x")
    (root / "data.npz").write_bytes(b"x")
    ignored = lambda name: _git(repo, "check-ignore", "-q", f"exp-a/{name}").returncode == 0
    assert not ignored("exp.json")
    assert not ignored(".gitignore")
    assert ignored("final.pt")
    assert ignored("setting-0/final.pt")
    assert ignored("setting-0")
    assert ignored("data.npz")


def test_a_fork_regenerates_an_experiment_from_its_exp_json_alone(tmp_path, capsys):
    """A fork inside a repository outside tmp/ (so init writes the spec-only .gitignore) that holds
    only a copy of exp.json lists the same setting directories as the original, and trains and
    reports setting 0 done through the real CLI."""
    from fct.cli import main
    from fct.exp import exp_hash, load_exp

    repo = fake_repo(tmp_path)
    original, fork = repo / "orig", repo / "fork"
    assert main(["exp", "init", str(original), "--preset", "tiny", "--set", "n_epochs=2"]) == 0
    assert (original / ".gitignore").read_text() == EXPECTED
    fork.mkdir()
    (fork / "exp.json").write_text((original / "exp.json").read_text())
    capsys.readouterr()
    assert main(["exp", "list", str(original)]) == 0
    original_list = capsys.readouterr().out
    assert main(["exp", "list", str(fork)]) == 0
    assert capsys.readouterr().out == original_list
    assert exp_hash(load_exp(fork)) == exp_hash(load_exp(original))
    assert main(["exp", "status", str(fork)]) == 0
    assert "0 done" in capsys.readouterr().out
    assert main(["exp", "run", str(fork), "--index", "0"]) == 0
    assert main(["exp", "status", str(fork)]) == 0
    assert "1 done" in capsys.readouterr().out.splitlines()[-1]
