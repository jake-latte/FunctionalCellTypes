"""The `.gitignore` that keeps an experiment ROOT's results local and tracks only its exp.json."""

import subprocess
from pathlib import Path

import pytest

from fct.exp import ExpError, init_root, preset
from fct.spec_ignore import (
    SPEC_IGNORE_TEXT,
    ignore_conflict,
    is_under_tmp,
    write_spec_ignore,
)

EXPECTED = (
    "# Experiment results stay local; only the spec is tracked (see docs/design.md).\n"
    "*\n!.gitignore\n!exp.json\n"
)


def test_the_ignore_text_is_exactly_the_policy():
    assert SPEC_IGNORE_TEXT == EXPECTED


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/repo/tmp/run", True),
        ("/repo/tmp", True),
        ("/repo/exp/tmp/a/b", True),
        ("/repo/linear_finite-exp", False),
        ("/repo/tmpfoo/run", False),
        ("/repo/mytmp", False),
    ],
)
def test_a_root_is_under_tmp_only_if_a_directory_is_named_tmp(path, expected):
    assert is_under_tmp(Path(path)) is expected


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
    # pytest's tmp_path sits under a directory named tmp (or the worktree's tmp/ basetemp)
    root = tmp_path / "root"
    if not is_under_tmp(root):
        pytest.skip("this pytest basetemp is not under a tmp/ directory")
    init_root(preset("modularity"), root)
    assert sorted(p.name for p in root.iterdir()) == ["exp.json"]


def test_init_root_outside_tmp_writes_the_gitignore(tmp_path, monkeypatch):
    monkeypatch.setattr("fct.exp.is_under_tmp", lambda root: False)
    root = tmp_path / "root"
    init_root(preset("modularity"), root)
    assert (root / ".gitignore").read_text() == EXPECTED


def test_init_root_refuses_a_conflicting_gitignore_before_writing_the_spec(tmp_path, monkeypatch):
    monkeypatch.setattr("fct.exp.is_under_tmp", lambda root: False)
    root = tmp_path / "root"
    root.mkdir()
    (root / ".gitignore").write_text("other\n")
    with pytest.raises(ExpError, match="differs"):
        init_root(preset("modularity"), root)
    assert not (root / "exp.json").exists()


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=False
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
    from fct.cli import main

    original, fork = tmp_path / "orig", tmp_path / "fork"
    assert main(["exp", "init", str(original), "--preset", "tiny", "--set", "n_epochs=2"]) == 0
    fork.mkdir()
    (fork / "exp.json").write_text((original / "exp.json").read_text())
    assert main(["exp", "list", str(fork)]) == 0
    assert main(["exp", "status", str(fork)]) == 0
    assert "0 done" in capsys.readouterr().out
    assert main(["exp", "run", str(fork), "--index", "0"]) == 0
    assert main(["exp", "status", str(fork)]) == 0
    assert "1 done" in capsys.readouterr().out.splitlines()[-1]
