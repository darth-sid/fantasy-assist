import subprocess

import pytest

from evals.core.models import RunMeta
from evals.core.provenance import git_state
from evals.core.run_store import RunStore

META = RunMeta(samples="s.jsonl", configs={"a": {}, "b": {}})


def _git(repo, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(repo), *args], check=True,
                   capture_output=True)


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init")
    (tmp_path / "f").write_text("x")
    _git(tmp_path, "add", "f")
    _git(tmp_path, "commit", "-m", "m")
    return tmp_path


def test_git_state_reports_commit_and_cleanliness(repo):
    commit, dirty = git_state(repo)

    assert len(commit) == 40 and dirty is False
    (repo / "f").write_text("changed")
    assert git_state(repo) == (commit, True)


def test_untracked_files_count_as_uncommitted(repo):
    (repo / "new.yaml").write_text("x")

    assert git_state(repo)[1] is True


def test_outside_a_repo_the_state_is_unknown(tmp_path):
    assert git_state(tmp_path) == (None, None)


def test_a_resumed_run_keeps_its_first_commit(tmp_path):
    first = META.model_copy(update={"commit": "a" * 40, "dirty": False})
    RunStore.create(tmp_path / "run", first)

    resumed = RunStore.create(tmp_path / "run", META.model_copy(update={"commit": "b" * 40, "dirty": True}))

    assert resumed.meta == first
    assert RunStore.open(tmp_path / "run").meta.commit == "a" * 40


def test_an_older_meta_without_the_fields_loads(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "meta.json").write_text('{"samples": "s.jsonl", "configs": {"a": {}, "b": {}}}')

    meta = RunStore.open(run).meta

    assert (meta.commit, meta.dirty) == (None, None)
