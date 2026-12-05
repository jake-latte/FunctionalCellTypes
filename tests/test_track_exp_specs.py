"""scripts/track_exp_specs.py on a synthetic repository tree."""

import importlib.util
from pathlib import Path

import pytest

from fct.spec_ignore import SPEC_IGNORE_TEXT

SCRIPT = Path(__file__).parents[1] / "scripts" / "track_exp_specs.py"
spec = importlib.util.spec_from_file_location("track_exp_specs", SCRIPT)
tes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tes)

ROOTS_WITH_SPEC = [
    "exp-a",
    "nested/exp-b",
    "exp-has-ignore",
    "exp-conflict",
    "tmp/scratch",
    "a/tmp/deep/exp-c",
    ".claude/worktrees/w",
    ".venv/lib",
    ".git/x",
]


def make_tree(base: Path) -> Path:
    repo = base / "repo"
    (repo / "no-spec").mkdir(parents=True)
    (repo / ".git").mkdir()
    for rel in ROOTS_WITH_SPEC:
        (repo / rel).mkdir(parents=True)
        (repo / rel / "exp.json").write_text("{}")
    (repo / "exp-has-ignore" / ".gitignore").write_text(SPEC_IGNORE_TEXT)
    (repo / "exp-conflict" / ".gitignore").write_text("mine\n")
    return repo


def rel(repo, paths):
    return sorted(str(p.relative_to(repo)) for p in paths)


def test_find_roots_skips_tmp_claude_venv_and_git(tmp_path):
    repo = make_tree(tmp_path)
    assert rel(repo, tes.find_roots(repo)) == [
        "exp-a",
        "exp-conflict",
        "exp-has-ignore",
        "nested/exp-b",
    ]


def test_plan_separates_missing_current_and_conflicting(tmp_path):
    repo = make_tree(tmp_path)
    plan = tes.plan(tes.find_roots(repo))
    assert rel(repo, plan.to_write) == ["exp-a", "nested/exp-b"]
    assert rel(repo, plan.current) == ["exp-has-ignore"]
    assert rel(repo, plan.conflicts) == ["exp-conflict"]


def test_a_tmp_above_the_repo_does_not_make_roots_scratch(tmp_path):
    repo = make_tree(tmp_path / "tmp" / "clone")
    assert rel(repo, tes.plan(tes.find_roots(repo)).to_write) == ["exp-a", "nested/exp-b"]


def test_the_repo_top_level_is_skipped(tmp_path):
    repo = make_tree(tmp_path)
    (repo / "exp.json").write_text("{}")
    plan = tes.plan(tes.find_roots(repo))
    assert repo in plan.skipped
    tes.main([str(repo), "--write"])
    assert not (repo / ".gitignore").exists()


def test_dry_run_changes_nothing(tmp_path):
    repo = make_tree(tmp_path)
    assert tes.main([str(repo)]) == 1  # a conflict is a non-zero exit
    assert not (repo / "exp-a" / ".gitignore").exists()


def test_write_adds_the_file_where_missing_and_leaves_conflicts(tmp_path):
    repo = make_tree(tmp_path)
    assert tes.main([str(repo), "--write"]) == 1
    assert (repo / "exp-a" / ".gitignore").read_text() == SPEC_IGNORE_TEXT
    assert (repo / "nested/exp-b" / ".gitignore").read_text() == SPEC_IGNORE_TEXT
    assert (repo / "exp-conflict" / ".gitignore").read_text() == "mine\n"
    assert not (repo / "tmp/scratch" / ".gitignore").exists()


def test_exit_zero_without_conflicts(tmp_path):
    repo = make_tree(tmp_path)
    (repo / "exp-conflict" / ".gitignore").unlink()
    assert tes.main([str(repo), "--write"]) == 0


def test_dry_run_and_write_are_exclusive(tmp_path):
    with pytest.raises(SystemExit):
        tes.main([str(tmp_path), "--dry-run", "--write"])


def test_a_missing_repo_root_fails_loudly(tmp_path):
    with pytest.raises(SystemExit):
        tes.main([str(tmp_path / "absent")])


def test_conflicts_are_printed_before_the_writes(tmp_path, capsys):
    repo = make_tree(tmp_path)
    tes.main([str(repo)])
    lines = capsys.readouterr().out.splitlines()
    first_write = next(i for i, ln in enumerate(lines) if ln.startswith("would write"))
    assert first_write >= 1
    assert all(ln.startswith("CONFLICT") for ln in lines[:first_write])


def test_tracked_results_are_warned_about_with_the_untracking_command(tmp_path, capsys):
    import os
    import subprocess

    repo = tmp_path / "real"
    root = repo / "exp-a"
    root.mkdir(parents=True)
    env = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null"}
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True, env=env)
    (root / "exp.json").write_text("{}")
    (root / "final.pt").write_bytes(b"x")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, env=env)
    assert tes.tracked_results(root) == ["final.pt"]
    tes.main([str(repo)])
    assert "rm -r --cached" in capsys.readouterr().out
