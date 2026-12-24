"""Tests of ``lpcstudy/rq5/guard.py``, the refusal of the seeds of RQ5.

RQ5 is the fifth research question of the study. Its code reads
development seeds only. Reference: the refusal rules of the master plan,
applied by hand. See AM-1 (seed use) in docs/agent/notes/rq5/plan-master.md.
The guard refuses CONF ids, any argument that names the sealed path, and
DEV-5 to DEV-9. It refuses the held-out seeds DEV-10 to DEV-14 until the
*freeze* holds: the fixed state of the RQ5 code and specification before
any held-out run. See AM-2 (joint freeze) in
docs/agent/notes/rq5/plan-master.md. Registered development ids resolve to
the value in ``seeds/development_seeds.json``, read here with
``json.load``. The refusal text must not hold a seed value. Tolerance: none
(exceptions and exact ints).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from lpcstudy.rq5 import guard
from lpcstudy.rq5.guard import RQ5Refusal, resolve_seed
from lpcstudy.seeds import REGISTRY_PATH, SeedRefusal

FLAG = "--" + "confirm" + "atory"


def registry_values() -> dict[str, int]:
    """Read the registry file directly."""
    entries = json.loads(REGISTRY_PATH.read_text())["seeds"]
    return {e["id"]: e["value"] for e in entries}


@pytest.mark.parametrize("seed_id", ["DEV-1", "DEV-2"])
def test_eligible_ids_resolve_to_registry_value(seed_id: str) -> None:
    """Make sure that an eligible id returns its registered master seed."""
    assert resolve_seed(seed_id) == registry_values()[seed_id]


@pytest.mark.parametrize("n", [10, 11, 12, 13, 14])
def test_held_out_ids_need_the_freeze(n: int, monkeypatch) -> None:
    """Make sure that DEV-10 to DEV-14 resolve only when the freeze holds.

    Reference: the registry file read with ``json.load``. The test sets the
    freeze state by a patch of ``freeze_problem``. The tests below check the
    logic of that function on a real git repository. No tolerance: exact
    ints and exceptions.
    """
    seed_id = f"DEV-{n}"
    monkeypatch.setattr(guard, "freeze_exists", lambda repo=None: False)
    monkeypatch.setattr(guard, "freeze_problem", lambda repo=None: "tree differs")
    with pytest.raises(RQ5Refusal, match="tree differs"):
        resolve_seed(seed_id)
    monkeypatch.setattr(guard, "freeze_exists", lambda repo=None: True)
    assert resolve_seed(seed_id) == registry_values()[seed_id]


def _git(repo: Path, *args: str) -> str:
    """Run a git command in the repository and return its stripped output."""
    out = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo, capture_output=True, text=True, check=True,
    )
    return out.stdout.strip()


@pytest.fixture
def frozen_repo(tmp_path: Path) -> Path:
    """Build a repository with code, a frozen file and the tag.

    The frozen file names its code commit.
    """
    _git(tmp_path, "init", "-q")
    (tmp_path / "lpcstudy").mkdir()
    (tmp_path / "lpcstudy" / "a.py").write_text("x = 1\n")
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "rq5_x.py").write_text("y = 1\n")
    frozen = tmp_path / guard.FROZEN_RELATIVE
    frozen.parent.mkdir(parents=True)
    (tmp_path / guard.DRAFT_RELATIVE).write_text("{}")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "code")
    code = _git(tmp_path, "rev-parse", "HEAD")
    frozen.write_text(json.dumps({"code_commit": code}))
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "spec")
    _git(tmp_path, "tag", guard.FREEZE_TAG)
    return tmp_path


def test_freeze_holds_for_the_tagged_tree(frozen_repo: Path) -> None:
    """Make sure that a clean tree at the tag passes.

    Reference: the state of the fixture, as git gives it.
    """
    assert guard.freeze_problem(frozen_repo) == ""
    assert guard.freeze_exists(frozen_repo)


def test_freeze_p2_sees_every_changed_or_new_path(frozen_repo: Path) -> None:
    """Make sure that each change of a frozen path makes the freeze fail.

    The changes are an edited code file, a new rq5 tool, and an edited
    frozen file or structure draft. Reference: plain file writes change the
    fixture, and the verdict must name the change. An unrelated tool file
    does not count.
    """
    (frozen_repo / "tools" / "other.py").write_text("z = 1\n")
    assert guard.freeze_problem(frozen_repo) == ""
    (frozen_repo / "lpcstudy" / "a.py").write_text("x = 2\n")
    assert "lpcstudy/a.py" in guard.freeze_problem(frozen_repo)
    _git(frozen_repo, "checkout", "lpcstudy/a.py")
    (frozen_repo / "tools" / "rq5_new.py").write_text("z = 1\n")
    assert "rq5_new.py" in guard.freeze_problem(frozen_repo)
    (frozen_repo / "tools" / "rq5_new.py").unlink()
    (frozen_repo / guard.DRAFT_RELATIVE).write_text('{"a": 1}')
    assert guard.DRAFT_RELATIVE in guard.freeze_problem(frozen_repo)


def test_freeze_needs_tag_file_and_code_commit(tmp_path: Path, frozen_repo: Path) -> None:
    """Make sure that the freeze fails without the tag, file or code commit.

    The cases are no tag, no frozen file in the tag, and an empty or
    unrelated ``code_commit``.
    """
    empty = tmp_path / "empty"
    empty.mkdir()
    assert "missing" in guard.freeze_problem(empty)
    _git(frozen_repo, "tag", "-d", guard.FREEZE_TAG)
    assert "tag does not exist" in guard.freeze_problem(frozen_repo)
    frozen = frozen_repo / guard.FROZEN_RELATIVE
    frozen.write_text(json.dumps({"code_commit": ""}))
    _git(frozen_repo, "commit", "-qam", "empty commit field")
    _git(frozen_repo, "tag", guard.FREEZE_TAG)
    assert "empty" in guard.freeze_problem(frozen_repo)
    _git(frozen_repo, "tag", "-d", guard.FREEZE_TAG)
    frozen.write_text(json.dumps({"code_commit": "0" * 40}))
    _git(frozen_repo, "commit", "-qam", "bad commit")
    _git(frozen_repo, "tag", guard.FREEZE_TAG)
    assert "ancestor" in guard.freeze_problem(frozen_repo)


def test_freeze_refuses_code_changed_after_code_commit(frozen_repo: Path) -> None:
    """Make sure that code in the tag newer than ``code_commit`` fails."""
    (frozen_repo / "lpcstudy" / "a.py").write_text("x = 3\n")
    _git(frozen_repo, "commit", "-qam", "later code")
    _git(frozen_repo, "tag", "-f", guard.FREEZE_TAG)
    assert "after code_commit" in guard.freeze_problem(frozen_repo)


@pytest.mark.parametrize("seed_id", ["CONF-1", "CONF-2", "CONF-17"])
def test_sealed_ids_are_refused(seed_id: str) -> None:
    """Make sure that each CONF-n id is refused before the registry is read."""
    with pytest.raises(RQ5Refusal):
        resolve_seed(seed_id, registry={})


@pytest.mark.parametrize("n", [5, 6, 7, 8, 9])
def test_phase_j_seeds_are_refused(n: int) -> None:
    """Make sure that DEV-5 to DEV-9 are refused, though they are registered."""
    assert f"DEV-{n}" in registry_values()
    with pytest.raises(RQ5Refusal):
        resolve_seed(f"DEV-{n}")


@pytest.mark.parametrize(
    "arguments",
    [[FLAG], ["--seed-id", "DEV-1", FLAG.upper()], ["x" + FLAG[2:]]],
)
def test_sealed_path_argument_is_refused(arguments: list[str]) -> None:
    """Make sure that an argument with the sealed path is refused for any id."""
    with pytest.raises(RQ5Refusal):
        resolve_seed("DEV-1", arguments)


@pytest.mark.parametrize("seed_id", ["DEV-99", "dev-1", "DEV-01", "12345", ""])
def test_unregistered_or_malformed_ids_are_refused(seed_id: str) -> None:
    """Make sure that unregistered or malformed ids raise a seed refusal."""
    with pytest.raises(SeedRefusal):
        resolve_seed(seed_id)


def test_refusal_never_shows_a_seed_value() -> None:
    """Make sure that the message does not repeat a raw integer id."""
    value = str(registry_values()["DEV-1"])
    with pytest.raises(SeedRefusal) as caught:
        resolve_seed(value)
    assert value not in str(caught.value)
